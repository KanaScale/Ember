"""CPU-only configuration, lifecycle and committed archive protocol for TP."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import json


@dataclass(frozen=True)
class TPConfig:
    model: str
    world_size: int = 2
    attention_tp_size: int = 0  # 0 means world_size; 1 with a MoE model selects pure EP.
    mode: str = "native"
    archive: str | None = None
    max_batch: int = 4
    max_context: int = 256
    block_size: int = 16
    num_blocks: int = 128
    auto_kv_capacity: bool = False  # Reinvest proven workspace savings before capture.
    elastic_kv: bool = False  # Fixed virtual addresses with reference-driven physical backing.
    device_memory_budget_mib: int = 0  # Prepared device footprint + elastic physical KV.
    load_device_memory_budget_mib: int = 0  # Rebind physical capacity within the saved virtual layout.
    activation_arena: bool = False  # Cumulative activation + step resource layout; pending GPU qualification.
    operator_resources: bool = False  # Extend the same arena to caller-owned norm/attention outputs.
    weight_packing: bool = False  # Schema-planned contiguous immutable parameter storage.
    shared_blas_workspace: bool = False  # Same-capacity GEMM/attention scratch on the worker stream.
    prefill_decode_overlap: bool = False  # Concurrent prefill with private execution storage.
    overlap_weight_loading: bool = False  # CPU packing and H2D overlap on the non-fused loader.
    ep_fused_moe: bool = False  # Store local experts in SM90 interleaved layout.
    ep_attention_dp: bool = False  # Decode attention is request-local; MoE gathers EP rows.
    ep_decode_relay: bool = False  # Runtime-only device token relay for EP attention DP.
    worker_prepare_overlap: bool = False  # Prepare host inputs and an inactive prefill plan ahead.
    prefill_tail_graphs: bool = False  # Extend whole-prefill graphs to short FA2 page tails.
    prefill_qkv_fusion: bool = False  # One launch before paged prefill attention.
    prefill_kv_only: bool = False  # Non-sampling batches stop after the final KV write.
    prefill_graphs: bool = False  # Whole non-sampling prefill, persisted with decode.
    coalesce_prefill: bool = False  # Coalesce admitted chunks using SAVE-planned request capacity.
    coalesce_requests: int = 4  # SAVE-planned cross-request capacity; qualified default remains four.
    mixed_prefill_tokens: int = 0  # Runtime-only prefill budget with ready decode; 0 preserves policy.
    batch_token_budget: int = 0  # Runtime-only packed token budget; 0 keeps fixed per-request chunks.
    mixed_forward: bool = False  # Runtime-only unified mixed forward; C16 qualified, experimental default off.
    prefill_token_relay: bool = False  # Runtime-only first-token futures, using the decode relay.
    attention: str = "flashinfer"
    dtype: str = "bfloat16"
    base_addr: int = 0x400000000000
    region_size: str = "64GB"
    timeout: float = 300.0
    prefill_chunk_size: int = 128
    optimized: bool = True
    decode_fastpath: bool = False  # Candidate group; requires a fresh SAVE and GPU qualification.
    decode_fusion: bool = False  # Short-context native decode; fresh SAVE required.
    borrow_reduce_output: bool = False  # TP4 row outputs live only until the next collective.
    decode_reduce_norm: bool = False  # NVLink reduction + residual norm; new SAVE required.
    admission_window_ms: float = 0.0  # Runtime-only bounded coalescing when the engine is idle.
    worker_cpu_affinity: bool = True  # Bind serial workers after preparation; runtime-only placement.

    def __post_init__(self):
        if not math.isfinite(self.admission_window_ms) or self.admission_window_ms < 0:
            raise ValueError('admission_window_ms must be finite and nonnegative')
        if self.world_size not in (1, 2, 4):
            raise ValueError("native worker engine supports one, two or four GPUs")
        if self.attention_tp_size not in (0, 1, self.world_size):
            raise ValueError('attention TP size must be one or the worker group size')
        if self.mode not in ("eager", "native", "save", "load"):
            raise ValueError("unknown execution mode")
        if self.mode in ("save", "load") and not self.archive:
            raise ValueError("SAVE/LOAD requires an archive")
        if min(self.max_batch, self.max_context, self.block_size) <= 0 or self.num_blocks < 2:
            raise ValueError("invalid batch or KV geometry")
        if self.timeout <= 0 or self.attention not in ("torch", "flashinfer"):
            raise ValueError("invalid timeout or attention backend")
        if self.prefill_chunk_size < 0:
            raise ValueError("prefill_chunk_size must be nonnegative; 0 selects token-wise prefill")
        if self.decode_fastpath and not self.optimized:
            raise ValueError("decode_fastpath requires packed model execution")
        if self.ep_attention_dp and (self.world_size != 4 or self.attention_tp_size != 1 or
                                     self.decode_fastpath or
                                     self.mode == 'eager'):
            raise ValueError('EP attention DP requires EP4 and native/SAVE/LOAD execution')
        if self.ep_decode_relay and not self.ep_attention_dp:
            raise ValueError('EP decode relay requires EP attention DP')
        if self.activation_arena and not self.optimized:
            raise ValueError('activation_arena requires packed model execution')
        if self.operator_resources and (not self.decode_fastpath or self.decode_fusion or
                                       self.dtype != 'bfloat16' or self.attention != 'flashinfer'):
            raise ValueError('operator_resources requires BF16 non-fused FlashInfer fastpath')
        if self.shared_blas_workspace and (not self.operator_resources or self.world_size!=4):
            raise ValueError('shared_blas_workspace requires TP4 operator_resources')
        if self.prefill_decode_overlap and (not self.operator_resources or self.world_size not in (1, 4) or
                                           self.prefill_chunk_size < 1):
            raise ValueError('prefill_decode_overlap requires TP1/TP4 operator_resources and chunked prefill')
        pure_ep = (self.world_size == 4 and self.attention_tp_size == 1 and not self.decode_fastpath)
        if self.overlap_weight_loading and (self.world_size not in (1, 4) or
                                            not (self.decode_fastpath or pure_ep) or
                                            self.decode_fusion or self.mode not in ('save', 'load')):
            raise ValueError('overlap_weight_loading requires non-fused fastpath or EP4 SAVE/LOAD')
        if self.worker_prepare_overlap and (self.world_size not in (1, 4) or not self.operator_resources or
                self.prefill_chunk_size < 1 or self.mode not in ('save','load')):
            raise ValueError('worker_prepare_overlap requires TP1/TP4 operator_resources and chunked SAVE/LOAD')
        if self.prefill_graphs and (not self.worker_prepare_overlap or not self.prefill_decode_overlap or
                self.prefill_chunk_size < 128 or self.max_batch > self.prefill_chunk_size):
            raise ValueError('prefill_graphs requires worker preparation, prefill overlap and chunk >= max(128,max_batch)')
        if self.prefill_tail_graphs and (not self.prefill_graphs or self.block_size>64):
            raise ValueError('prefill_tail_graphs requires prefill_graphs and page size <=64')
        if self.prefill_qkv_fusion and (not self.operator_resources or self.decode_fusion):
            raise ValueError('prefill_qkv_fusion requires non-fused-decode operator_resources')
        if self.prefill_kv_only and not self.prefill_qkv_fusion:
            raise ValueError('prefill_kv_only requires prefill_qkv_fusion')
        if self.coalesce_prefill and not self.prefill_graphs:
            raise ValueError('coalesce_prefill requires persistent prefill graphs and preparation overlap')
        if self.coalesce_requests not in (4, 8, 16, 32, 64) or (self.coalesce_requests != 4 and not self.coalesce_prefill):
            raise ValueError('coalesce_requests requires coalescing and a supported power-of-two request capacity')
        if self.mixed_prefill_tokens < 0 or self.mixed_prefill_tokens > self.prefill_capacity:
            raise ValueError('mixed_prefill_tokens must fit the prepared prefill capacity')
        if self.mixed_prefill_tokens and not self.prefill_decode_overlap:
            raise ValueError('mixed_prefill_tokens requires independent prefill/decode execution storage')
        if self.batch_token_budget < 0 or self.batch_token_budget > self.prefill_capacity:
            raise ValueError('batch_token_budget must fit the prepared prefill capacity')
        if self.batch_token_budget and (not self.coalesce_prefill or not self.mixed_forward or
                                       self.mixed_prefill_tokens or self.batch_token_budget < self.max_batch):
            raise ValueError('batch_token_budget requires coalescing, mixed forward, room for decode and no separate mixed budget')
        if self.mixed_forward and (not self.prefill_decode_overlap or not self.prefill_token_relay or
                                   self.mixed_prefill_tokens > self.prefill_capacity - self.max_batch):
            raise ValueError('mixed_forward requires overlap, token relay and capacity for decode plus prefill')
        if self.prefill_token_relay and (not self.decode_fastpath or self.prefill_chunk_size < 1):
            raise ValueError('prefill_token_relay requires greedy fastpath and chunked prefill')
        if self.elastic_kv and (self.attention != 'flashinfer' or not self.decode_fastpath or self.decode_fusion):
            raise ValueError('elastic_kv requires non-fused FlashInfer fastpath')
        if self.device_memory_budget_mib < 0 or (self.device_memory_budget_mib and not self.elastic_kv):
            raise ValueError('device memory budget requires elastic_kv and a positive MiB limit')
        if self.load_device_memory_budget_mib < 0 or (self.load_device_memory_budget_mib and
                (self.mode != 'load' or not self.device_memory_budget_mib)):
            raise ValueError('LOAD memory budget requires a budgeted elastic SAVE archive')
        if self.borrow_reduce_output and (not self.decode_fastpath or self.world_size != 4):
            raise ValueError("borrow_reduce_output requires the TP4 fastpath residual schedule")
        if self.decode_reduce_norm and (not self.decode_fastpath or self.world_size != 4 or
                                       self.dtype != 'bfloat16' or self.decode_fusion):
            raise ValueError('decode_reduce_norm requires BF16 non-fused TP4 fastpath')
        if self.decode_fusion and (self.world_size == 1 or not self.decode_fastpath or self.max_context > 256 or self.dtype != 'bfloat16'):
            raise ValueError("decode_fusion requires BF16 fastpath and max_context <= 256")
        if self.dtype not in ("bfloat16", "float32") or (self.dtype == "float32" and self.attention != "torch"):
            raise ValueError("FP32 diagnostic execution requires torch attention")

    @property
    def prefill_capacity(self):
        capacity = self.max_batch + self.prefill_chunk_size
        return max(capacity, min(self.coalesce_requests,self.max_batch)*self.prefill_chunk_size) if self.coalesce_prefill else capacity

    @property
    def ep_local_batch(self):
        if not self.ep_attention_dp:
            return 0
        rows = (self.max_batch + self.world_size - 1) // self.world_size
        return 1 << (rows - 1).bit_length()

    @property
    def uses_init_plan(self):
        from .execution_backend import initialization_contract
        return initialization_contract(self) is not None

    def compatibility(self):
        result = asdict(self)
        if not self.attention_tp_size:
            result.pop('attention_tp_size')
        result.pop('load_device_memory_budget_mib')  # Physical backing only; saved VA and graphs are unchanged.
        result.pop('admission_window_ms')
        result.pop('mixed_prefill_tokens')  # Scheduling only; captured shapes and resources stay unchanged.
        result.pop('batch_token_budget')
        result.pop('mixed_forward')  # Mixed sampling uses existing eager prefill resources, not captured graphs.
        if self.coalesce_requests == 4:
            result.pop('coalesce_requests')
        result.pop('prefill_token_relay')  # No captured address, execution shape or saved resource changes.
        result.pop('ep_decode_relay')  # Worker-local staging is outside the saved graph.
        if not self.coalesce_prefill:
            result.pop('coalesce_prefill')
        if not self.prefill_tail_graphs:
            result.pop('prefill_tail_graphs')
        if not self.prefill_qkv_fusion:
            result.pop('prefill_qkv_fusion')
        if not self.prefill_kv_only:
            result.pop('prefill_kv_only')
        result["execution_layout"] = "batched-prefill-v1"
        result["model_execution"] = "dense-decoder-v2-fp32-llama-residual"
        if self.decode_fastpath:
            result['model_execution'] = 'dense-decoder-v5-prepared-norm'
        result['resource_schema'] = 'execution-resources-v2'
        for key in ("mode", "archive", "timeout", "model", "worker_cpu_affinity"):
            result.pop(key)
        if not self.decode_fastpath:
            result.pop("decode_fastpath")  # Keep the already-qualified baseline archive identity.
        if not self.ep_attention_dp:
            result.pop('ep_attention_dp')
        if not self.decode_fusion:
            result.pop("decode_fusion")
        if not self.borrow_reduce_output:
            result.pop("borrow_reduce_output")
        if not self.decode_reduce_norm:
            result.pop('decode_reduce_norm')
        if not self.auto_kv_capacity:
            result.pop('auto_kv_capacity')
        if not self.elastic_kv:
            result.pop('elastic_kv')
        if not self.device_memory_budget_mib:
            result.pop('device_memory_budget_mib')
        if not self.activation_arena:
            result.pop('activation_arena')
        if not self.operator_resources:
            result.pop('operator_resources')
        if not self.weight_packing:
            result.pop('weight_packing')
        if not self.shared_blas_workspace:
            result.pop('shared_blas_workspace')
        if not self.prefill_decode_overlap:
            result.pop('prefill_decode_overlap')
        if not self.overlap_weight_loading:
            result.pop('overlap_weight_loading')
        if not self.ep_fused_moe:
            result.pop('ep_fused_moe')
        if not self.worker_prepare_overlap:
            result.pop('worker_prepare_overlap')
        if not self.prefill_graphs:
            result.pop('prefill_graphs')
        if self.uses_init_plan:
            result['restore_protocol'] = 'backend-init-plan-v3-batch-prefill'
        return result


class Lifecycle:
    transitions = {
        "declared": "resources_ready", "resources_ready": "communication_ready",
        "communication_ready": "graphs_ready", "graphs_ready": "ready",
        "ready": "drained", "drained": "closed",
    }

    def __init__(self):
        self.state = "declared"
        self.history = [self.state]

    def advance(self, target):
        if self.transitions.get(self.state) != target:
            raise RuntimeError(f"invalid TP lifecycle: {self.state} -> {target}")
        self.state = target
        self.history.append(target)

def model_identity(directory):
    # Dense Qwen3 graphs depend on configuration/layout, not checkpoint values.
    # Artifact integrity and build provenance belong to deployment/experiments.
    return json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))


def commit_archive(root, identity, ranks):
    """Publish only after every worker has finished writing its rank archive."""
    root = Path(root)
    world_size = identity["configuration"]["world_size"]
    if sorted(r["rank"] for r in ranks) != list(range(world_size)):
        raise ValueError("cannot commit an incomplete rank set")
    for rank in range(world_size):
        directory = root / f"rank_{rank}"
        if not (directory / "ember.json").is_file():
            raise ValueError("rank archive has not completed")
    record = {"format": "ember-tp-v2", "identity": identity, "ranks": ranks}
    temporary = root / "complete.json.tmp"
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(root / "complete.json")


def validate_archive(root, identity):
    root = Path(root)
    record = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    if record.get("format") != "ember-tp-v2" or record.get("identity") != identity:
        raise ValueError("TP archive format or model/execution configuration differs; create a new SAVE")
    size = identity["configuration"]["world_size"]
    if sorted(r["rank"] for r in record["ranks"]) != list(range(size)):
        raise ValueError("TP archive rank set is incomplete")
    return record
