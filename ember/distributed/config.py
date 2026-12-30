"""CPU-only configuration, lifecycle and committed archive protocol for distributed worker groups."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Literal
import json

from ember.execution.capabilities import ExecutionCapabilities
from ember.execution.decode_buckets import DecodeBuckets, power_of_two_buckets
from ember.execution.policy import owner_prefill, resolve_schedule


MODEL_REGISTRY = {}


@dataclass(frozen=True)
class ParallelConfig:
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
    ep_one_shot: bool = False  # Capture the EP4 small-row multimem path at SAVE.
    ep_prefill_dp: bool = False  # Request-local attention for complete balanced batches.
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
    mixed_backbone: str = ''  # Persisted mixed backbone profile, sharing the prefill pool.
    fa3_fence: str = ''  # Optional private SM90 AOT module. Archive identity uses the binary.
    graph_schedule: str = ''  # Runtime policies share the same graph archive.
    prefill_token_relay: bool = False  # Runtime-only first-token futures, using the decode relay.
    attention: str = "flashinfer"
    dtype: str = "bfloat16"
    base_addr: int = 0x400000000000
    region_size: str = "64GB"
    timeout: float = 300.0
    prefill_chunk_size: int | None = None
    optimized: bool = True
    decode_fastpath: bool = False  # Candidate group; requires a fresh SAVE and GPU qualification.
    decode_fusion: bool = False  # Short-context native decode; fresh SAVE required.
    borrow_reduce_output: bool = False  # TP4 row outputs live only until the next collective.
    decode_reduce_norm: bool = False  # NVLink reduction + residual norm; new SAVE required.
    decode_reduce_pdl: bool | None = None
    admission_window_ms: float = 0.0  # Runtime-only bounded coalescing when the engine is idle.
    worker_cpu_affinity: bool = True  # Bind serial workers after preparation; runtime-only placement.
    pack_tp_buffers: bool = False  # One symmetric allocation per stream for reductions and candidate gather.
    optimize_turnover: bool = True  # Runtime-only packing, TP mixed attention and KV reclamation.
    streaming_prefill_tokens: int | None = None  # Auto on eligible mixed batches, 0 disables.
    streaming_ttft_ms: int | None = None  # Auto with the default limit, 0 keeps a fixed limit.
    streaming_step_ms: int = 100  # Estimated time for one capped mixed step.
    recover_backlog: bool = False  # Space out mixed steps when recovering from upstream queueing.
    # Matched memory controls. Only layout changes require new graph archives.
    memory_isolation: str = ''
    load_kv_groups: int = 0
    kv_budget_mib: int = 0  # Optional physical KV cap, outside archive identity.
    lifetime_admission: bool = False  # Runtime-only, budgeted decode-first scheduling.
    guard_decode_cost: bool = False
    decode_buckets: tuple[int, ...] | Literal['step4'] = ()  # Resolved local sizes define archive identity.

    adapter_spec: dict | None = None
    max_inflight_requests: int = 0
    max_inflight_tokens: int = 0
    lora_graph: dict | None = None
    score_graph: bool | None = None
    w8a8: bool | None = None
    mla_fusion: bool | None = None
    kv_dtype: str | None = None
    attention_windows: tuple[int,...] | None = None
    reclaim_windows: bool | None = None
    verification_shapes: tuple = ()  # SAVE pairs of (verification rows, sequences).
    mixed_lookahead: bool = False  # Opportunistic greedy verification in vacated decode lanes.
    mixed_speculation: bool = False  # Runtime row policy, same target graph archive.
    operator_backend: str | None = None
    mixed_fa2_policy: Literal['rows', 'tokens', 'auto', 'split'] = 'rows'  # Eager mixed plans only.
    fa3_decode_splits: int | None = None  # Graph split bound, inherited at LOAD.
    fa3_decode_schedule: Literal['layer', 'step'] | None = None
    fa3_query_view: bool | None = None

    @property
    def uses_turnover(self):
        return self.schedule.mixed_fa2

    @property
    def ep_prefill(self):
        return owner_prefill(self)

    @property
    def uses_ep_turnover(self):
        return self.ep_attention_dp and self.schedule.graph_policy == 'pack'

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.max_inflight_requests,self.max_inflight_tokens)):
            raise ValueError('inflight limits must be nonnegative integers')
        if self.memory_isolation not in ('', 'attention', 'blas', 'activations', 'graphs', 'kv'):
            raise ValueError('unknown memory isolation control')
        if self.memory_isolation in ('attention', 'blas') and not self.shared_blas_workspace:
            raise ValueError('workspace isolation requires the bound BLAS backend')
        if self.memory_isolation == 'activations' and not self.operator_resources:
            raise ValueError('activation isolation requires operator outputs')
        if not 0 <= self.load_kv_groups <= (self.load_device_memory_budget_mib or self.device_memory_budget_mib) // 32 or (self.load_kv_groups and
                (self.mode != 'load' or not self.device_memory_budget_mib)):
            raise ValueError('fixed KV groups require a budgeted LOAD')
        if (type(self.kv_budget_mib) is not int or self.kv_budget_mib<0 or
                self.kv_budget_mib and (not self.device_memory_budget_mib or self.load_kv_groups)):
            raise ValueError('KV cap requires a device budget and no fixed group override')
        if self.memory_isolation == 'kv' and not self.load_kv_groups:
            raise ValueError('pre-mapping requires a fixed KV group count')
        if not math.isfinite(self.admission_window_ms) or self.admission_window_ms < 0:
            raise ValueError('admission_window_ms must be finite and nonnegative')
        if self.world_size not in (1, 2, 4):
            raise ValueError("native worker engine supports one, two or four GPUs")
        if self.attention_tp_size and (self.attention_tp_size < 1 or self.world_size % self.attention_tp_size):
            raise ValueError('attention TP must divide the worker group')
        if 1 < self.attention_tp_size < self.world_size and (self.decode_fastpath or self.ep_fused_moe):
            raise ValueError('nested attention requires replicated vocabulary and non-interleaved experts')
        if self.mode not in ("eager", "native", "save", "load"):
            raise ValueError("unknown execution mode")
        if self.mode in ("save", "load") and not self.archive:
            raise ValueError("SAVE/LOAD requires an archive")
        if min(self.max_batch, self.max_context, self.block_size) <= 0 or self.num_blocks < 2:
            raise ValueError("invalid batch or KV geometry")
        if MODEL_REGISTRY and self.adapter_spec is None:
            name = json.loads((Path(self.model)/'config.json').read_bytes())['model_type']
            if name in MODEL_REGISTRY:
                object.__setattr__(self,'adapter_spec',dict(MODEL_REGISTRY[name]))
        if self.attention == 'auto':
            from ember.execution.planning import select_attention
            backend = select_attention(self.model,self.dtype,self.attention_tp_size or self.world_size,
                                       self.mode,self.archive)
            object.__setattr__(self,'attention',backend)
        rows = self.ep_local_batch or self.max_batch
        sizes = self.decode_buckets
        if self.mode == 'load' and (self.operator_backend is None
                or (self.decode_reduce_norm and self.decode_reduce_pdl is None)
                or (self.operator_backend == 'vllm' and
                    (self.fa3_decode_splits is None or self.fa3_decode_schedule is None or self.fa3_query_view is None))
                or self.reclaim_windows is None or self.attention_windows is None or self.kv_dtype is None
                or self.w8a8 is None or self.mla_fusion is None or self.score_graph is None
                or self.lora_graph is None or (rows==64 and not sizes)):
            # Resolve once before sending the expanded layout to workers.
            manifest = Path(self.archive) / 'complete.json'
            if manifest.is_file():
                saved = json.loads(manifest.read_bytes())['identity']['configuration']
                if self.operator_backend is None:
                    object.__setattr__(self, 'operator_backend', saved.get('operator_backend', 'ember'))
                if self.fa3_decode_splits is None:
                    object.__setattr__(self, 'fa3_decode_splits', saved.get('fa3_decode_splits', 1))
                if self.fa3_decode_schedule is None and 'fa3_decode_schedule' in saved:
                    object.__setattr__(self, 'fa3_decode_schedule', saved['fa3_decode_schedule'])
                if self.fa3_query_view is None:
                    object.__setattr__(self, 'fa3_query_view', saved.get('fa3_query_view', False))
                if self.decode_reduce_pdl is None:
                    object.__setattr__(self, 'decode_reduce_pdl', saved.get('decode_reduce_pdl', False))
                if rows==64 and not sizes:
                    sizes = saved.get('decode_buckets', power_of_two_buckets(rows))
                if self.lora_graph is None:
                    object.__setattr__(self,'lora_graph',saved.get('lora_graph',{}))
                if self.reclaim_windows is None:
                    object.__setattr__(self,'reclaim_windows',saved.get('reclaim_windows',False))
                if self.attention_windows is None:
                    object.__setattr__(self,'attention_windows',tuple(saved.get('attention_windows',())))
                if self.kv_dtype is None:
                    object.__setattr__(self,'kv_dtype',saved.get('kv_dtype','auto'))
                if self.mla_fusion is None:
                    object.__setattr__(self,'mla_fusion',saved.get('mla_fusion',False))
                if self.w8a8 is None:
                    object.__setattr__(self,'w8a8',saved.get('w8a8',False))
                if self.score_graph is None:
                    object.__setattr__(self,'score_graph',saved.get('score_graph',False))
        if self.operator_backend is None:
            object.__setattr__(self, 'operator_backend', 'ember')
        if self.operator_backend not in ('ember', 'vllm'):
            raise ValueError('unknown dense operator backend')
        if self.fa3_decode_splits is None:
            object.__setattr__(self, 'fa3_decode_splits', 1)
        if type(self.fa3_decode_splits) is not int or not 1 <= self.fa3_decode_splits <= 32:
            raise ValueError('fa3_decode_splits must be an integer from 1 to 32')
        if self.fa3_decode_schedule is None:
            object.__setattr__(self, 'fa3_decode_schedule', 'step' if self.fa3_decode_splits > 1 else 'layer')
        if self.fa3_decode_schedule not in ('layer', 'step'):
            raise ValueError('fa3_decode_schedule must be layer or step')
        if self.fa3_query_view is None:
            object.__setattr__(self, 'fa3_query_view', False)
        if type(self.fa3_query_view) is not bool or (self.fa3_query_view and self.operator_backend != 'vllm'):
            raise ValueError('fa3_query_view requires a boolean and the vLLM operator backend when enabled')
        if (self.fa3_decode_splits > 1 or self.fa3_decode_schedule == 'step') and self.operator_backend != 'vllm':
            raise ValueError('FA3 decode scheduling requires vLLM operators')
        if self.mixed_fa2_policy not in ('rows', 'tokens', 'auto', 'split'):
            raise ValueError('unknown mixed FA2 policy')
        if self.operator_backend == 'vllm' and not (
                self.mode in ('save', 'load') and self.block_size == 16 and self.dtype == 'bfloat16'
                and self.kv_dtype in (None, 'auto') and self.optimized
                and self.decode_fastpath and self.prefill_qkv_fusion and self.operator_resources
                and self.overlap_weight_loading and self.attention == 'flashinfer'
                and not (self.ep_fused_moe or self.mixed_backbone or self.attention_windows
                         or self.mla_fusion or self.w8a8 or self.lora_graph or self.fa3_fence)):
            raise ValueError('vLLM operators require dense BF16 TP SAVE/LOAD with 16-token pages, '
                             'operator resources, QKV fusion and overlapped weights')
        if self.reclaim_windows and (not self.elastic_kv or not self.device_memory_budget_mib or
                                    self.memory_isolation=='kv' or self.ep_attention_dp):
            raise ValueError('window reclamation requires budgeted elastic KV with shared pages')
        if self.kv_dtype not in (None,'auto','fp8'):
            raise ValueError('unsupported KV dtype')
        if self.kv_dtype=='fp8' and not (self.attention=='flashinfer' and self.dtype=='bfloat16'
                and self.decode_fastpath and not self.decode_fusion):
            raise ValueError('FP8 KV requires BF16 packed paged FlashInfer execution')
        if self.kv_dtype=='fp8' and (self.fa3_fence or self.mixed_backbone=='buckets-v1'):
            raise ValueError('FP8 KV cannot bind FA3-only prefill slots')
        if self.score_graph and not (self.mode in ('save','load') and self.operator_resources
                                     and not self.ep_attention_dp and self.attention_tp_size in (0,self.world_size)):
            raise ValueError('score graph requires shared attention and BF16 operator resources')
        if self.lora_graph:
            if not (self.operator_resources and self.optimized and self.mode in ('save','load')
                    and not self.ep_attention_dp and self.attention_tp_size in (0,self.world_size)):
                raise ValueError('LoRA graph requires packed BF16 operator resources with shared TP attention')
        plan = DecodeBuckets.resolve(rows, sizes)
        object.__setattr__(self, 'decode_plan', plan)
        object.__setattr__(self, 'decode_buckets', plan.sizes if sizes else ())
        if self.timeout <= 0 or self.attention not in ("torch", "flashinfer"):
            raise ValueError("invalid timeout or attention backend")
        object.__setattr__(self, 'capabilities', ExecutionCapabilities.resolve(self))
        if self.prefill_chunk_size is None:
            size = 128
            if self.ep_prefill:
                if self.mode == 'load':
                    # Chunk capacity is part of the saved collective layout.
                    record = json.loads((Path(self.archive) / 'complete.json').read_text(encoding='utf-8'))
                    size = record['identity']['configuration']['prefill_chunk_size']
                elif self.optimize_turnover and self.max_context >= 2048:
                    size = 2048
            object.__setattr__(self, 'prefill_chunk_size', size)
        if self.prefill_chunk_size < 0:
            raise ValueError("prefill_chunk_size must be nonnegative; 0 selects token-wise prefill")
        if self.decode_fastpath and not self.optimized:
            raise ValueError("decode_fastpath requires packed model execution")
        if self.ep_attention_dp and (self.world_size != 4 or not 0 < self.attention_tp_size < self.world_size or
                                     self.decode_fastpath or
                                     self.mode == 'eager'):
            raise ValueError('EP attention DP requires EP4 and native/SAVE/LOAD execution')
        if self.ep_one_shot and not self.ep_prefill:
            raise ValueError('EP one-shot requires FlashInfer fused EP attention DP')
        if self.ep_decode_relay and not self.ep_attention_dp:
            raise ValueError('EP decode relay requires EP attention DP')
        if self.activation_arena and not self.optimized:
            raise ValueError('activation_arena requires packed model execution')
        if self.operator_resources and (not self.decode_fastpath or self.decode_fusion or
                                       self.dtype != 'bfloat16' or self.attention != 'flashinfer'):
            raise ValueError('operator_resources requires BF16 non-fused FlashInfer fastpath')
        if self.shared_blas_workspace and not self.operator_resources:
            raise ValueError('shared_blas_workspace requires operator_resources')
        if self.pack_tp_buffers and (self.capabilities.reduction != 'multimem' or not self.decode_fastpath or
                                     self.dtype != 'bfloat16' or self.decode_fusion or self.ep_attention_dp):
            raise ValueError('pack_tp_buffers requires non-fused BF16 TP4 fastpath')
        if self.prefill_decode_overlap and (not self.operator_resources or self.prefill_chunk_size < 1):
            raise ValueError('prefill_decode_overlap requires operator_resources and chunked prefill')
        pure_ep = (self.world_size == 4 and 0 < self.attention_tp_size < self.world_size and not self.decode_fastpath)
        if self.overlap_weight_loading and (not (self.decode_fastpath or pure_ep) or
                                            self.decode_fusion or self.mode not in ('save', 'load')):
            raise ValueError('overlap_weight_loading requires non-fused fastpath or EP4 SAVE/LOAD')
        if self.worker_prepare_overlap and (not self.operator_resources or
                self.prefill_chunk_size < 1 or self.mode not in ('save','load')):
            raise ValueError('worker_prepare_overlap requires operator_resources and chunked SAVE/LOAD')
        if self.prefill_graphs and (not self.worker_prepare_overlap or not self.prefill_decode_overlap or
                self.prefill_chunk_size < 128 or self.max_batch > self.prefill_chunk_size):
            raise ValueError('prefill_graphs requires worker preparation, prefill overlap and chunk >= max(128,max_batch)')
        if self.mixed_lookahead and not (self.mixed_speculation and self.prefill_decode_overlap and self.mode!='eager'):
            raise ValueError('mixed_lookahead needs mixed speculation and overlapping decode graphs')
        if self.verification_shapes:
            if not self.prefill_graphs:
                raise ValueError('verification_shapes requires persisted prefill graphs')
            shapes = tuple(tuple(pair) for pair in self.verification_shapes)
            if any(type(n) is not int or type(b) is not int or not 1<=b<n<=self.max_batch or
                   n>b*self.block_size or n>64 for n,b in shapes):
                raise ValueError('verification shape must fit decode, page and FA2 limits')
            object.__setattr__(self,'verification_shapes',tuple(sorted(set(shapes))))
        if self.prefill_tail_graphs and (not self.prefill_graphs or self.block_size>64):
            raise ValueError('prefill_tail_graphs requires prefill_graphs and page size <=64')
        if self.prefill_qkv_fusion and (not self.operator_resources or self.decode_fusion):
            raise ValueError('prefill_qkv_fusion requires non-fused-decode operator_resources')
        if self.prefill_kv_only and not self.prefill_qkv_fusion:
            raise ValueError('prefill_kv_only requires prefill_qkv_fusion')
        if self.coalesce_prefill and not (self.prefill_graphs or (self.ep_prefill and self.prefill_chunk_size)):
            raise ValueError('coalesce_prefill requires persistent prefill graphs or chunked FlashInfer fused EP attention DP')
        # One chunk plus decode rows needs independent prepared storage.
        compact = self.capabilities.staged_rows and self.prefill_graphs and self.coalesce_requests == 1
        if ((not compact and self.coalesce_requests not in (4, 8, 16, 32, 64))
                or (self.coalesce_requests != 4 and not self.coalesce_prefill)):
            raise ValueError('coalesce_requests requires coalescing and a supported power-of-two request capacity')
        if self.mixed_prefill_tokens < 0 or self.mixed_prefill_tokens > self.prefill_capacity:
            raise ValueError('mixed_prefill_tokens must fit the prepared prefill capacity')
        if self.mixed_prefill_tokens and not self.prefill_decode_overlap:
            raise ValueError('mixed_prefill_tokens requires independent prefill/decode execution storage')
        if self.batch_token_budget < 0 or self.batch_token_budget > self.prefill_capacity:
            raise ValueError('batch_token_budget must fit the prepared prefill capacity')
        if self.batch_token_budget and (not self.coalesce_prefill or not (self.mixed_forward or self.ep_prefill) or
                                       self.mixed_prefill_tokens or self.batch_token_budget < self.max_batch):
            raise ValueError('batch_token_budget requires coalescing, mixed forward or EP, room for decode and no separate mixed budget')
        if self.streaming_prefill_tokens is not None and not 0 <= self.streaming_prefill_tokens <= self.batch_token_budget:
            raise ValueError('streaming_prefill_tokens must fit batch_token_budget')
        if (self.streaming_ttft_ms is not None and self.streaming_ttft_ms < 0) or self.streaming_step_ms <= 0:
            raise ValueError('streaming_ttft_ms must be nonnegative and streaming_step_ms positive')
        # Derived policy is deliberately outside dataclass fields. Runtime
        # overrides never enter asdict(), the worker packet or archive identity.
        object.__setattr__(self, 'schedule', resolve_schedule(self))
        if self.mixed_fa2_policy in ('tokens', 'split') and not self.schedule.mixed_fa2:
            raise ValueError('explicit FA2 selection requires prepared native mixed attention')
        if self.guard_decode_cost and not (self.lifetime_admission and self.mode=='load'):
            raise ValueError('guard_decode_cost requires lifetime admission at LOAD')
        if self.lifetime_admission and not (
                self.device_memory_budget_mib and self.schedule.graph_policy=='pack'
                and self.schedule.batch_token_budget>=self.max_batch and self.schedule.decode_relay
                and self.schedule.prefill_relay and self.schedule.mixed_forward
                and self.schedule.overlap and not self.schedule.owner_relay):
            raise ValueError('lifetime admission requires budgeted packed decode-first mixed token relay')
        if self.fa3_fence and (self.attention!='flashinfer' or not self.prefill_graphs):
            raise ValueError('the FA3 store fence requires FlashInfer prefill graphs')
        if self.graph_schedule and (self.graph_schedule not in ('pack','align','cohort')
                                    or not self.batch_token_budget or self.mixed_backbone!='buckets-v2'):
            raise ValueError('graph scheduling requires a packed buckets-v2 batch')
        if self.graph_schedule=='cohort' and self.batch_token_budget!=self.prefill_chunk_size*min(self.max_batch,self.coalesce_requests):
            raise ValueError('cohort scheduling needs a full-budget prefill graph')
        if self.mixed_backbone:
            if (self.mixed_backbone not in ('62x32:fa2','buckets-v1','buckets-v2') or self.max_batch < 32 or self.max_context < 257
                    or self.world_size != 4 or not self.mixed_forward or not self.prefill_graphs):
                raise ValueError('mixed_backbone requires a supported TP4 mixed prefill profile')
            if self.mixed_backbone in ('buckets-v1','buckets-v2') and (not self.prefill_qkv_fusion or self.block_size!=16
                    or self.prefill_capacity<2048 or self.max_context<2048 or not self.optimized):
                raise ValueError('mixed buckets require fused QKV, page 16 and 2048-row prefill storage')
        if self.prefill_token_relay and (not self.decode_fastpath or self.prefill_chunk_size < 1):
            raise ValueError('prefill_token_relay requires greedy fastpath and chunked prefill')
        if self.elastic_kv and (self.attention != 'flashinfer' or not self.decode_fastpath or self.decode_fusion):
            raise ValueError('elastic_kv requires non-fused FlashInfer fastpath')
        if self.device_memory_budget_mib < 0 or (self.device_memory_budget_mib and not self.elastic_kv):
            raise ValueError('device memory budget requires elastic_kv and a positive MiB limit')
        if self.load_device_memory_budget_mib < 0 or (self.load_device_memory_budget_mib and
                (self.mode != 'load' or not self.device_memory_budget_mib)):
            raise ValueError('LOAD memory budget requires a budgeted elastic SAVE archive')
        if self.borrow_reduce_output and (not self.decode_fastpath or self.capabilities.reduction != 'multimem'):
            raise ValueError("borrow_reduce_output requires the TP4 fastpath residual schedule")
        if self.decode_reduce_pdl is None:
            object.__setattr__(self, 'decode_reduce_pdl', False)
        if type(self.decode_reduce_pdl) is not bool or (self.decode_reduce_pdl and not self.decode_reduce_norm):
            raise ValueError('decode_reduce_pdl requires a boolean and decode_reduce_norm when enabled')
        if self.decode_reduce_norm and (not self.decode_fastpath or self.capabilities.reduction != 'multimem' or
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
        owners = self.world_size // (self.attention_tp_size or self.world_size)
        rows = (self.max_batch + owners - 1) // owners
        return 1 << (rows - 1).bit_length()

    @property
    def uses_init_plan(self):
        from ember.execution.execution_backend import initialization_contract
        return initialization_contract(self) is not None

    def compatibility(self):
        result = asdict(self)
        if self.operator_backend == 'ember':
            result.pop('operator_backend')
        if not self.fa3_query_view:
            result.pop('fa3_query_view')
        if self.fa3_decode_splits == 1:
            result.pop('fa3_decode_splits')
            if self.fa3_decode_schedule == 'layer':
                result.pop('fa3_decode_schedule')
        if self.adapter_spec is None:
            result.pop('adapter_spec')
        if self.decode_plan.sizes != power_of_two_buckets(self.ep_local_batch or self.max_batch):
            result['decode_buckets'] = list(self.decode_plan.sizes)
        else:
            result.pop('decode_buckets')
        result.pop('mixed_speculation')
        result.pop('mixed_lookahead')
        if self.verification_shapes:
            result['verification_shapes'] = list(map(list,self.verification_shapes))
        else:
            result.pop('verification_shapes')
        result.pop('fa3_fence')
        if self.fa3_fence:
            from hashlib import sha256
            result['fa3_fence_sha256']=sha256(Path(self.fa3_fence).read_bytes()).hexdigest()
        if not self.attention_tp_size:
            result.pop('attention_tp_size')
        result.pop('load_device_memory_budget_mib')  # Physical backing only; saved VA and graphs are unchanged.
        result.pop('load_kv_groups')
        result.pop('kv_budget_mib')
        result.pop('lifetime_admission')
        result.pop('guard_decode_cost')
        if self.memory_isolation in ('', 'kv'):
            result.pop('memory_isolation')
        result.pop('admission_window_ms')
        result.pop('max_inflight_requests')
        result.pop('max_inflight_tokens')
        if not self.lora_graph:
            result.pop('lora_graph')
        if not self.score_graph:
            result.pop('score_graph')
        if not self.reclaim_windows:
            result.pop('reclaim_windows')
        if not self.attention_windows:
            result.pop('attention_windows')
        else:
            result['attention_windows'] = list(self.attention_windows)
        if self.kv_dtype in (None,'auto'):
            result.pop('kv_dtype')
        if not self.w8a8:
            result.pop('w8a8')
        if not self.mla_fusion:
            result.pop('mla_fusion')
        result.pop('mixed_prefill_tokens')  # Scheduling only; captured shapes and resources stay unchanged.
        result.pop('batch_token_budget')
        result.pop('streaming_prefill_tokens')
        result.pop('streaming_ttft_ms')
        result.pop('streaming_step_ms')
        result.pop('recover_backlog')
        result.pop('optimize_turnover')
        result.pop('mixed_fa2_policy')
        result.pop('graph_schedule')
        result.pop('mixed_forward')
        if not self.mixed_backbone:
            result.pop('mixed_backbone')
        if self.coalesce_requests == 4:
            result.pop('coalesce_requests')
        result.pop('prefill_token_relay')  # No captured address, execution shape or saved resource changes.
        if not self.ep_one_shot:
            result.pop('ep_one_shot')
        result.pop('ep_prefill_dp')  # Reuse the prefill collective buffer, outside decode graphs.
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
        if not self.decode_reduce_pdl:
            result.pop('decode_reduce_pdl')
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
        if not self.pack_tp_buffers:
            result.pop('pack_tp_buffers')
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
        "ready": "drained", "drained": "closed", "prepared": "closed",
    }

    def __init__(self):
        self.state = "declared"
        self.history = [self.state]

    def prepare_image(self):
        if self.state != 'graphs_ready':
            raise RuntimeError('graph binding incomplete')
        self.state = 'prepared'
        self.history.append(self.state)

    def reactivate(self):
        if self.state not in ('drained', 'prepared'):
            raise RuntimeError('only a drained or prepared worker can be reactivated')
        first = self.state == 'prepared'
        self.state = 'graphs_ready'
        self.history = ['prepared', 'activated', self.state] if first else ['parked', 'reloaded', self.state]

    def advance(self, target):
        if self.transitions.get(self.state) != target:
            raise RuntimeError(f"invalid worker lifecycle: {self.state} -> {target}")
        self.state = target
        self.history.append(target)

def model_identity(directory):
    # Dense Qwen3 graphs depend on configuration/layout, not checkpoint values.
    # Artifact integrity and build provenance belong to deployment/experiments.
    identity = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
    if identity.get('quantization_config'):
        identity['ember_quantized_execution'] = (
            'fp8-split-k-v1' if identity['quantization_config'].get('format') == 'fp8'
            else 'grouped-split-k-v2')
    return identity


def commit_archive(root, identity, ranks, execution_plan=None, *, config=None):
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
    if config is not None:
        # Relocatable defaults, outside the graph ABI. Never persist library paths or process environment.
        record['launch'] = dict(model=os.path.abspath(config.model),
                                fixed_weights=os.getenv('EMBER_RESIDENT_WEIGHTS') == '1',
                                admission_window_ms=config.admission_window_ms,
                                prefill_token_relay=config.prefill_token_relay,
                                mixed_forward=config.mixed_forward, batch_token_budget=config.batch_token_budget,
                                ep_prefill_dp=config.ep_prefill_dp, ep_decode_relay=config.ep_decode_relay)
    if execution_plan is not None:
        record["execution_plan"] = execution_plan
    temporary = root / "complete.json.tmp"
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(root / "complete.json")


def validate_archive(root, identity):
    root = Path(root)
    record = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    if record.get("format") != "ember-tp-v2" or record.get("identity") != identity:
        raise ValueError("Worker archive format or model/execution configuration differs; create a new SAVE")
    size = identity["configuration"]["world_size"]
    if sorted(r["rank"] for r in record["ranks"]) != list(range(size)):
        raise ValueError("Worker archive rank set is incomplete")
    return record
