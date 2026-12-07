"""CPU-only configuration, lifecycle and committed archive protocol for TP."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class TPConfig:
    model: str
    world_size: int = 2
    mode: str = "native"
    archive: str | None = None
    max_batch: int = 4
    max_context: int = 256
    block_size: int = 16
    num_blocks: int = 128
    auto_kv_capacity: bool = False  # Reinvest proven workspace savings before capture.
    elastic_kv: bool = False  # Fixed virtual addresses with reference-driven physical backing.
    device_memory_budget_mib: int = 0  # Prepared device footprint + elastic physical KV.
    activation_arena: bool = False  # Cumulative activation + step resource layout; pending GPU qualification.
    operator_resources: bool = False  # Extend the same arena to caller-owned norm/attention outputs.
    weight_packing: bool = False  # Schema-planned contiguous immutable parameter storage.
    shared_blas_workspace: bool = False  # Same-capacity GEMM/attention scratch on the worker stream.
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
    worker_cpu_affinity: bool = True  # Bind serial workers after preparation; runtime-only placement.

    def __post_init__(self):
        if self.world_size not in (2, 4):
            raise ValueError("initial native TP engine supports TP2 and TP4")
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
        if self.activation_arena and not self.optimized:
            raise ValueError('activation_arena requires packed model execution')
        if self.operator_resources and (not self.decode_fastpath or self.decode_fusion or
                                       self.dtype != 'bfloat16' or self.attention != 'flashinfer'):
            raise ValueError('operator_resources requires BF16 non-fused FlashInfer fastpath')
        if self.shared_blas_workspace and (not self.operator_resources or self.world_size!=4):
            raise ValueError('shared_blas_workspace requires TP4 operator_resources')
        if self.elastic_kv and (self.attention != 'flashinfer' or not self.decode_fastpath or self.decode_fusion):
            raise ValueError('elastic_kv requires non-fused FlashInfer fastpath')
        if self.device_memory_budget_mib < 0 or (self.device_memory_budget_mib and not self.elastic_kv):
            raise ValueError('device memory budget requires elastic_kv and a positive MiB limit')
        if self.borrow_reduce_output and (not self.decode_fastpath or self.world_size != 4):
            raise ValueError("borrow_reduce_output requires the TP4 fastpath residual schedule")
        if self.decode_fusion and (not self.decode_fastpath or self.max_context > 256 or self.dtype != 'bfloat16'):
            raise ValueError("decode_fusion requires BF16 fastpath and max_context <= 256")
        if self.dtype not in ("bfloat16", "float32") or (self.dtype == "float32" and self.attention != "torch"):
            raise ValueError("FP32 diagnostic execution requires torch attention")

    @property
    def uses_init_plan(self):
        from .execution_backend import initialization_contract
        return initialization_contract(self) is not None

    def compatibility(self):
        result = asdict(self)
        result["execution_layout"] = "batched-prefill-v1"
        result["model_execution"] = "dense-decoder-v2-fp32-llama-residual"
        if self.decode_fastpath:
            result['model_execution'] = 'dense-decoder-v5-prepared-norm'
        result['resource_schema'] = 'execution-resources-v2'
        for key in ("mode", "archive", "timeout", "model", "worker_cpu_affinity"):
            result.pop(key)
        if not self.decode_fastpath:
            result.pop("decode_fastpath")  # Keep the already-qualified baseline archive identity.
        if not self.decode_fusion:
            result.pop("decode_fusion")
        if not self.borrow_reduce_output:
            result.pop("borrow_reduce_output")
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
