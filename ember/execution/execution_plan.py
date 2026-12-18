"""Stable execution resources shared by eager, capture and restored graphs.

This layer selects kernels, owns input/attention storage and prepares step data.
It does not import Foundry, read archives, or control capture/restore lifetimes.
"""
from dataclasses import dataclass
import json
import time
import torch
from ember.scheduling.scheduler import StepPlan, host_token

def pack_step_inputs(array, batch, max_context, plan, *, dense_context):
    """Fill persistent host storage, resetting inactive rows on bucket reuse."""
    count = batch * (4 + max_context) if dense_context else batch * 4
    array[:count] = 0
    array[3 * batch:4 * batch] = 1
    for row, task in enumerate(plan.tasks):
        array[row] = host_token(task.token_id)
        array[batch + row] = task.position
        array[2 * batch + row] = task.write_slot
        array[3 * batch + row] = task.context_length
        if dense_context:
            start = 4 * batch + row * max_context
            array[start:start + task.context_length] = task.context_slots
    return count


@dataclass
class GraphEntry:
    batch: int
    token_ids: torch.Tensor
    positions: torch.Tensor
    write_slots: torch.Tensor
    context_slots: torch.Tensor
    context_lengths: torch.Tensor
    input_host: torch.Tensor | None = None
    input_device: torch.Tensor | None = None
    input_array: object | None = None
    input_ready: object | None = None
    input_in_flight: bool = False
    page_indptr: torch.Tensor | None = None
    page_indices: torch.Tensor | None = None
    last_page_len: torch.Tensor | None = None
    last_page_host: torch.Tensor | None = None
    last_page_array: object | None = None
    attention_metadata_key: object | None = None
    qo_indptr: torch.Tensor | None = None
    float_workspace: torch.Tensor | None = None
    decode_attention: object | None = None
    graph: object | None = None
    output: torch.Tensor | None = None

    def pointers(self) -> dict[str, int]:
        pointers = {
            name: getattr(self, name).data_ptr()
            for name in ("token_ids", "positions", "write_slots", "context_slots", "context_lengths")
        }
        for name in ("page_indptr", "page_indices", "last_page_len", "qo_indptr", "float_workspace"):
            tensor = getattr(self, name)
            if tensor is not None:
                pointers[name] = tensor.data_ptr()
        if self.decode_attention is not None:
            pointers["int_workspace"] = self.decode_attention._int_workspace_buffer.data_ptr()
        return pointers


class DecodeExecutionPlan:
    def __init__(self, model, cache, *, max_context, attention_backend="torch",
                 input_staging=False, native_decode=False, profile=False, resource_providers=(),
                 workspace_prefill=False, workspace_config=None, workspace_plan=None, activation_arena=None,
                 step_resources=None, reuse_attention_plan=False, attention_policy=None):
        self.model, self.cache = model, cache
        self.greedy_output = getattr(model, 'greedy_output', False)
        self.max_context, self.attention_backend = max_context, attention_backend
        self.input_staging, self.native_decode = input_staging, native_decode
        self.reuse_attention_plan = reuse_attention_plan
        self.plan_reuses = 0
        if reuse_attention_plan:
            from ember.resources.workspace_plan import qualified_backend_files
            if not (input_staging and attention_backend == 'flashinfer' and not native_decode
                    and step_resources is None and qualified_backend_files()):
                raise ValueError('plan reuse requires audited SIMT decode and pinned inputs')
        self.profile = profile
        self.resource_providers = tuple(resource_providers)
        self.workspace_prefill = workspace_prefill
        self.workspace_config = workspace_config
        self.attention_policy = attention_policy
        self.workspace_resources = None
        self.workspace_plan = workspace_plan
        self.resources = None
        self.weight_layout = getattr(model, 'weight_layout', None)
        self.activation_arena = activation_arena
        self.step_resources = step_resources
        self.blas_workspace = None
        self.compact_decode_workspace = False
        self.tensor_core_decode = False
        self.live_kv = {}
        self.plan_calls = 0
        self.plan_seconds = 0.0

    def prepare_resources(self, buckets):
        from ember.resources.workspace_plan import attention_policy
        from ember.resources.resource_runtime import BoundResourceSet, TensorSlotProvider, workspace_scope
        decode = buckets if self.attention_backend == 'flashinfer' and not self.native_decode else ()
        policy = self.attention_policy
        if policy is None:
            signature = None
            config = self.workspace_config
            if decode and config is not None:
                signature = (config.world_size, config.max_batch, self.max_context, config.block_size,
                    config.prefill_chunk_size, self.model.config.num_attention_heads,
                    self.cache.geometry.kv_heads, self.cache.geometry.head_dim, str(self.cache.key.dtype),
                    self.input_staging, torch.cuda.get_device_capability(), torch.__version__)
            policy = attention_policy(decode, signature)
        self.compact_decode_workspace = policy.compact_decode
        self.tensor_core_decode = policy.tensor_core
        if self.tensor_core_decode and getattr(self.model, 'prefill_prepare_contract', None) is not None:
            if not getattr(self.model, 'from_image', False):
                for layer in self.model.model.layers:
                    layer.self_attn.decode_qkv_prepare = layer.self_attn.prefill_qkv_prepare
            self.model.decode_prepare_contract = {
                **self.model.prefill_prepare_contract, 'phase': 'paged-decode',
                'operations': ['qk-rmsnorm', 'rope', 'kv-write'],
            }
            self.model.decode_prepare_contract.pop('non_sampling_exit', None)
        if self.workspace_plan is None:
            self.workspace_plan = policy.workspace(decode,
                prefill=self.workspace_prefill and self.attention_backend == 'flashinfer')
        if self.workspace_plan.resources:
            scratch = getattr(self.activation_arena, 'scratch', None)
            provider = scratch.provider('workspace') if scratch else TensorSlotProvider()
            self.workspace_resources = BoundResourceSet(self.workspace_plan, workspace_scope(), provider)

    def workspace(self, name):
        if self.workspace_resources is None:
            raise RuntimeError('workspace plan has not been prepared')
        tensor, offset = self.workspace_resources.bind(name)
        spec = next(r.storage for r in self.workspace_plan.resources if r.id == name)
        return tensor[offset:offset + spec.nbytes]

    def pin_graph_resources(self, bucket):
        self.resources.pin_graph(bucket)
        if self.weight_layout is not None:
            self.weight_layout.pin_graph(bucket)
        if self.activation_arena is not None:
            self.activation_arena.pin_graph(bucket)
        if self.step_resources is not None:
            self.step_resources.pin_graph(bucket)
        name = f'decode.{bucket}.float'
        if self.workspace_resources is not None and name in self.workspace_resources.addresses():
            names = (name,'blas.float') if self.blas_workspace is not None else (name,)
            self.workspace_resources.pin_graph(str(bucket), names)

    def unpin_graph_resources(self, bucket):
        self.resources.unpin_graph(bucket)
        if self.weight_layout is not None:
            self.weight_layout.unpin_graph(bucket)
        if self.activation_arena is not None:
            self.activation_arena.unpin_graph(bucket)
        if self.step_resources is not None:
            self.step_resources.unpin_graph(bucket)
        if self.workspace_resources is not None and self.workspace_resources.graph_is_pinned(str(bucket)):
            self.workspace_resources.unpin_graph(str(bucket))

    def bind_execution_resources(self, entries, *, saved_plan=None):
        from ember.resources.execution_resources import ExecutionResources
        from ember.resources.resource_runtime import workspace_scope
        resources = ExecutionResources(workspace_scope())
        if self.tensor_core_decode:
            resources.contract('decode_attention', {
                'version': 1, 'backend': 'flashinfer-fa2', 'use_tensor_cores': True,
                'disable_split_kv': False, 'query_tokens_per_request': 1,
                'max_context': self.max_context,
            })
        if self.weight_layout is not None:
            resources.contract('weight_layout', self.weight_layout.description())
        if self.greedy_output:
            resources.contract('model_output', self.model.output_contract())
        if getattr(self.model, 'ep_execution_contract', None) is not None:
            resources.contract('ep_execution', self.model.ep_execution_contract)
        image = getattr(self.model, 'from_image', False)
        ep_tactics = {} if image else {name: module.decode_tactic for name, module in self.model.named_modules()
                      if getattr(module, 'decode_tactic', None) is not None}
        if ep_tactics:
            small_experts = any(getattr(module, 'small_decode', False)
                                for module in self.model.modules())
            resources.contract('ep_decode_moe', {
                'version': 5 if small_experts else 4,
                'backend': 'ember-triton-small-bf16' if small_experts else 'flashinfer-cute-sm90-bf16',
                'routing': 'logits-softmax-top8-exact-torch32-warp1-v3',
                'tokens': 4, 'use_fused_finalize': False,
                'layer_tactics': ({name: {'up': [16, 32, 64], 'down': [16, 64, 64],
                                          'combine': 'fp32-slot-order-fma'} for name in ep_tactics}
                                  if small_experts else json.loads(json.dumps(ep_tactics))),
            })
        prepared_norm = getattr(self.model, 'prepared_norm', None)
        prefill_prepare = getattr(self.model, 'prefill_prepare_contract', None)
        if prefill_prepare is not None:
            resources.contract('prefill_qkv_prepare',prefill_prepare)
        decode_prepare = getattr(self.model, 'decode_prepare_contract', None)
        if decode_prepare is not None:
            resources.contract('decode_qkv_prepare', decode_prepare)
        if prepared_norm is not None:
            resources.contract('norm_dispatch', prepared_norm.contract)
        weights = self.model.weights.items() if image else self.model.named_parameters(remove_duplicate=False)
        for name, tensor in weights:
            resources.tensor(f'weight:{name}', tensor, owner='model', content='reload')
        if not image or hasattr(self.model,'named_buffers'):
            for name, tensor in self.model.named_buffers(remove_duplicate=False):
                resources.tensor(f'buffer:{name}', tensor, owner='model', content='external')
        if not hasattr(self.cache,'latent') and not hasattr(self.cache,'bands'):
            for name in ('key', 'value'):
                resources.tensor(f'kv:{name}', getattr(self.cache, name), owner='kv-cache',
                                 content='discard' if self.cache.virtual is not None else 'zero')
        self.cache.register_resources(resources)
        for provider in self.resource_providers:
            provider.register_resources(resources)
        if self.activation_arena is not None:
            self.activation_arena.register_resources(resources)
        if self.step_resources is not None:
            self.step_resources.register_resources(resources)
        for bucket, entry in entries.items():
            for name in ('token_ids', 'positions', 'write_slots', 'context_slots', 'context_lengths',
                         'input_host', 'input_device', 'page_indptr', 'page_indices', 'last_page_len', 'qo_indptr'):
                tensor = getattr(entry, name)
                if tensor is not None:
                    resources.tensor(f'decode.{bucket}.{name}', tensor, owner='decode-input', bucket=bucket)
            if entry.decode_attention is not None:
                resources.tensor(f'decode.{bucket}.int_workspace',
                    entry.decode_attention._int_workspace_buffer, owner='attention', bucket=bucket)
                if self.cache.groups:
                    for j, w in enumerate(entry.decode_attention.planners[1:],1):
                        name = f'decode.{bucket}.group{j}.'
                        resources.tensor(name+'int_workspace',w._int_workspace_buffer,owner='attention',bucket=bucket)
                        if self.tensor_core_decode:
                            resources.tensor(name+'qo_indptr',w._qo_indptr_buf,owner='decode-input',bucket=bucket)
        if self.activation_arena is not None and self.activation_arena.operator_resources:
            contract = resources.contracts['operator_resources']
            contract['workspace_plan_digest'] = self.workspace_plan.digest
            contract['workspace_bindings'] = {
                r.id:{'argument':'workspace' if r.id=='blas.float' else 'float_workspace_buffer',
                      'owner':'workspace-plan'}
                for r in self.workspace_plan.resources}
            contract['decode_metadata_bindings'] = {
                f'decode.{bucket}.{name}':argument for bucket in entries
                for name,argument in (('page_indptr','paged_kv_indptr_buffer'),
                    ('page_indices','paged_kv_indices_buffer'),('last_page_len','paged_kv_last_page_len_buffer'),
                    ('qo_indptr','qo_indptr'))
                if entries[bucket].decode_attention is not None and getattr(entries[bucket],name) is not None}
            if self.step_resources is not None:
                contract['prefill_metadata_bindings'] = {
                    argument:{'resource':'step.metadata.host','field':field}
                    for field,argument in (('qo','qo_indptr'),('kv','paged_kv_indptr'),
                        ('indices','paged_kv_indices'),('last','paged_kv_last_page_len'))}
        resources.seal(saved_plan)
        self.resources = resources

    def close_resources(self):
        if self.resources is not None:
            self.resources.close()
        if self.weight_layout is not None:
            self.weight_layout.close()
        if self.blas_workspace is not None:
            self.blas_workspace.close()
        if self.workspace_resources is not None:
            self.workspace_resources.close()
        if self.activation_arena is not None:
            self.activation_arena.close()
        if self.step_resources is not None:
            self.step_resources.close()

    def memory_report(self):
        # An initialization/diagnostic snapshot, never part of graph replay.
        report = self.resources.memory_report()
        workspace = self.workspace_plan.storage_bytes
        device = sum(group['storage_bytes'] for group in report['groups'] if group['memory'] == 'device')
        return {'execution': report, 'attention_workspace_planned_bytes': workspace,
                'declared_device_bytes': device + workspace,
                'torch_allocated_bytes': torch.cuda.memory_allocated(),
                'torch_reserved_bytes': torch.cuda.memory_reserved()}

    def _allocate(self, batch: int, *, decode_bucket: bool = True) -> GraphEntry:
        if self.step_resources is not None:
            entry = GraphEntry(batch=batch, **self.step_resources.decode_views(batch))
        else:
            entry = GraphEntry(
                batch=batch,
                token_ids=torch.zeros(batch, device="cuda", dtype=torch.long),
                positions=torch.zeros(batch, device="cuda", dtype=torch.long),
                write_slots=torch.zeros(batch, device="cuda", dtype=torch.long),
                context_slots=torch.zeros((batch, self.max_context), device="cuda", dtype=torch.long),
                context_lengths=torch.ones(batch, device="cuda", dtype=torch.long),
            )
        if self.input_staging and self.step_resources is None:
            entry.input_host = torch.empty(batch * (4 + self.max_context), dtype=torch.long, pin_memory=True)
            entry.input_array = entry.input_host.numpy()
            entry.input_device = torch.zeros_like(entry.input_host, device='cuda')
            entry.token_ids = entry.input_device[:batch]
            entry.positions = entry.input_device[batch:2 * batch]
            entry.write_slots = entry.input_device[2 * batch:3 * batch]
            entry.context_lengths = entry.input_device[3 * batch:4 * batch]
            entry.context_lengths.fill_(1)
            entry.context_slots = entry.input_device[4 * batch:].view(batch, self.max_context)
            entry.input_ready = torch.cuda.Event()
        if self.attention_backend == "flashinfer" and decode_bucket and not self.native_decode:
            from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

            max_pages = batch * ((self.max_context + self.cache.geometry.block_size - 1)
                                 // self.cache.geometry.block_size)
            entry.page_indptr = torch.zeros(batch + 1, device="cuda", dtype=torch.int32)
            entry.page_indices = torch.zeros(max_pages, device="cuda", dtype=torch.int32)
            entry.last_page_len = torch.ones(batch, device="cuda", dtype=torch.int32)
            entry.float_workspace = self.workspace(f'decode.{batch}.float')
            if hasattr(self.cache,'decode_plan'):
                entry.decode_attention = self.cache.decode_plan(entry)
                self._plan_attention(entry,list(range(batch+1)),[0]*batch,[1]*batch)
                return entry
            def planner():
                return BatchDecodeWithPagedKVCacheWrapper(
                    entry.float_workspace, kv_layout="NHD", use_cuda_graph=True,
                    use_tensor_cores=self.tensor_core_decode,
                    backend='fa2' if self.tensor_core_decode else 'auto',
                    paged_kv_indptr_buffer=entry.page_indptr,
                    paged_kv_indices_buffer=entry.page_indices,
                    paged_kv_last_page_len_buffer=entry.last_page_len,
                )
            if self.cache.groups:
                from ember.cache.layer_attention import LayerAttention
                entry.decode_attention = LayerAttention(planner,self.cache.groups)
            else:
                entry.decode_attention = planner()
            if self.reuse_attention_plan:
                if self.tensor_core_decode:
                    raise ValueError('plan reuse is qualified for SIMT decode only')
                entry.last_page_host = torch.empty(batch, dtype=torch.int32, pin_memory=True)
                entry.last_page_array = entry.last_page_host.numpy()
            if self.tensor_core_decode:
                entry.qo_indptr = entry.decode_attention._qo_indptr_buf
            if self.compact_decode_workspace:
                from ember.resources.workspace_plan import bind_decode_int_workspace
                geometry = self.cache.geometry
                plans = entry.decode_attention.planners if self.cache.groups else [entry.decode_attention]
                for span, wrapper in zip(self.cache.groups or (0,),plans):
                    bind_decode_int_workspace(wrapper, batch=batch, max_context=self.max_context,
                        num_qo_heads=self.model.config.num_attention_heads, num_kv_heads=geometry.kv_heads,
                        head_dim=geometry.head_dim, page_size=geometry.block_size, window_left=span-1,
                        dtype=self.cache.compute_dtype, kv_dtype=self.cache.key.dtype,
                        disable_split_kv=not self.tensor_core_decode)
            self._plan_attention(entry, [0] + list(range(1, batch + 1)), [0] * batch, [1] * batch)
        return entry

    def _plan_attention(self, entry: GraphEntry, indptr: list[int], indices: list[int], lengths: list[int],
                        *, metadata=None, live=None) -> None:
        assert entry.decode_attention is not None
        geometry = self.cache.geometry
        config = self.model.config
        # The audited SIMT planner consumes indptr, not last-page lengths.
        # Reuse only the same physical page table; changing requests/pages replans.
        key = (tuple(indptr), tuple(indices)) if entry.last_page_host is not None else None
        if key is not None and key == entry.attention_metadata_key:
            entry.last_page_array[:] = lengths
            entry.last_page_len.copy_(entry.last_page_host, non_blocking=True)
            self.plan_reuses += 1
            return
        started = time.perf_counter() if self.profile else 0.0
        if metadata is None:
            if self.step_resources is not None:
                metadata = self.step_resources.attention_metadata(kv=indptr, indices=indices, last=lengths)
            else:
                metadata = tuple(torch.tensor(values,dtype=torch.int32) for values in (indptr,indices,lengths))
        if live and live < entry.batch and entry.batch in self.live_kv:
            self.live_kv[entry.batch].upload(entry, live, *metadata)
            if self.profile:
                self.plan_calls += 1
                self.plan_seconds += time.perf_counter() - started
            return
        entry.decode_attention.plan(
            *metadata,
            num_qo_heads=config.num_attention_heads,
            num_kv_heads=geometry.kv_heads,
            head_dim=geometry.head_dim,
            page_size=geometry.block_size,
            q_data_type=self.cache.compute_dtype,
            kv_data_type=self.cache.key.dtype,
            disable_split_kv=not self.tensor_core_decode,
            non_blocking=False,
        )
        entry.attention_metadata_key = key
        if self.profile:
            self.plan_calls += 1
            self.plan_seconds += time.perf_counter() - started

    def _forward(self, entry: GraphEntry, *, use_flashinfer: bool = True,
                 logits_required: bool = False) -> torch.Tensor:
        return self.model(
            entry.token_ids, entry.positions, entry.write_slots,
            entry.context_slots, entry.context_lengths, self.cache,
            entry.decode_attention if use_flashinfer else None,
            greedy=self.greedy_output and not logits_required,
        )

    def _resource_pointers(self) -> dict[str, int]:
        return self.resources.addresses()

    def prepare(self, entry, plan):
        self.step_resources.prepare_decode(entry.batch,plan,dense_context=entry.decode_attention is None)
        if entry.decode_attention is None:
            return ()
        indptr,indices,last = self._attention_metadata(entry,plan)
        return self.step_resources.attention_metadata(kv=indptr,indices=indices,last=last)

    def _fill(self, entry: GraphEntry, plan: StepPlan, *, track_copy: bool = True, prepared=None) -> None:
        if self.step_resources is not None:
            self.step_resources.fill_decode(entry.batch,plan,dense_context=entry.decode_attention is None,
                                             track_copy=track_copy or prepared is not None,
                                             prepared=prepared is not None)
            if prepared is not None and entry.decode_attention is not None:
                self._plan_attention(entry,(),(),(),metadata=prepared,live=len(plan.tasks))
            elif prepared is None:
                self._fill_attention(entry,plan)
            return
        if entry.input_host is not None:
            # Diagnostics can enqueue several steps without a sampling sync.
            # Wait only for the previous H2D before mutating its pinned source.
            if entry.input_in_flight:
                entry.input_ready.synchronize()
            count = pack_step_inputs(entry.input_array, entry.batch, self.max_context, plan,
                                     dense_context=entry.decode_attention is None)
            entry.input_device[:count].copy_(entry.input_host[:count], non_blocking=True)
            self._fill_attention(entry, plan)
            # Cover both the input packet and an asynchronous last-page update.
            if track_copy:
                entry.input_ready.record()
            entry.input_in_flight = track_copy
            return
        size = entry.batch
        token_ids = [0] * size
        positions = [0] * size
        write_slots = [0] * size
        lengths = [1] * size
        contexts = [[0] * self.max_context for _ in range(size)]
        for row, task in enumerate(plan.tasks):
            token_ids[row] = host_token(task.token_id)
            positions[row] = task.position
            write_slots[row] = task.write_slot
            lengths[row] = task.context_length
            contexts[row][:len(task.context_slots)] = task.context_slots
        for tensor, values in (
            (entry.token_ids, token_ids), (entry.positions, positions),
            (entry.write_slots, write_slots), (entry.context_lengths, lengths),
            (entry.context_slots, contexts),
        ):
            tensor.copy_(torch.tensor(values, device="cuda", dtype=torch.long))
        self._fill_attention(entry, plan)

    def _fill_attention(self, entry, plan):
        if entry.decode_attention is not None:
            self._plan_attention(entry,*self._attention_metadata(entry,plan),live=len(plan.tasks))

    def _attention_metadata(self, entry, plan):
        indptr,indices,last_page_len = [0],[],[]
        block_size = self.cache.geometry.block_size
        for task in plan.tasks:
            indices.extend(task.context_blocks if task.context_blocks is not None else
                           (slot // block_size for slot in task.context_slots[::block_size]))
            indptr.append(len(indices))
            last_page_len.append((task.context_length - 1) % block_size + 1)
        for _ in range(entry.batch - len(plan.tasks)):
            indices.append(0)
            indptr.append(len(indices))
            last_page_len.append(1)
        return indptr,indices,last_page_len



class PrefillExecutionPlan:
    """Eager chunks use the same model and physical KV as persistent decode.

    Create only after graph storage is frozen: its workspace is not part of the
    decode archive. A recovered history chunk never samples committed tokens.
    """
    def __init__(self, model, cache, stream, config, rank, *, workspace=None, step_resources=None,
                 collective=None):
        from contextlib import nullcontext
        self.model, self.cache, self.stream = model, cache, stream
        self.config, self.rank = config, rank
        self.distributed_output = config.decode_fastpath or getattr(model, 'ep_vocab_shard', False)
        self.greedy_output = getattr(model, 'greedy_output', False)
        self.attention = None
        self.graphs = None
        self.step_resources = step_resources
        self.output_scope = collective.prefill_scope if collective is not None else nullcontext
        if config.prefill_chunk_size and config.attention == "flashinfer":
            if hasattr(cache,'prefill_plan'):
                self.attention = cache.prefill_plan(workspace)
                return
            from .prefill_attention import PagedChunkAttention
            self.attention = PagedChunkAttention(workspace=workspace, step_resources=step_resources,
                                                 turnover=config.schedule.mixed_fa2,groups=cache.groups)

    def __call__(self, chunk, blocks, *, logits_required=False):
        config, model = self.config, self.model
        with torch.cuda.stream(self.stream), torch.inference_mode(), self.output_scope():
            if self.graphs is not None and self.step_resources is None:
                entry = self.graphs.select((chunk,))
                if entry is not None:
                    hidden = self.graphs.execute(entry,(chunk,),(blocks,))
                    if hidden is not None:
                        return model._project(hidden[-1],self.greedy_output and not logits_required) if chunk.sample else None
            if self.attention is not None:
                self.attention.plan(past_slots=chunk.past_slots, write_slots=chunk.write_slots,
                    blocks=blocks, page_size=config.block_size,
                    num_qo_heads=model.config.num_attention_heads,
                    num_kv_heads=model.config.num_key_value_heads,
                    head_dim=model.config.head_dim, dtype=self.cache.key.dtype)
            sample = chunk.sample and (self.distributed_output or self.rank == 0 or logits_required)
            if self.step_resources is not None:
                tokens,positions,slots,rows,past = self.step_resources.prefill_inputs(
                    (chunk,),sample=sample,single=True)
                return model.prefill_chunk(tokens,slots,past,self.cache,sample=sample,
                    prefill_attention=self.attention,positions=positions,
                    greedy=self.greedy_output and not logits_required)
            return model.prefill_chunk(
                torch.tensor(chunk.token_ids, device="cuda", dtype=torch.long),
                torch.tensor(chunk.write_slots, device="cuda", dtype=torch.long),
                torch.tensor(chunk.past_slots, device="cuda", dtype=torch.long), self.cache,
                sample=sample,
                prefill_attention=self.attention, greedy=self.greedy_output and not logits_required)


    def batch(self, chunks, block_tables, *, logits_required=False, prepared=None,
              token_relay=None, mixed_decode=None, ep_local=False, project=None, verification=None):
        config, model = self.config, self.model
        with torch.cuda.stream(self.stream), torch.inference_mode(), self.output_scope():
            if self.graphs is not None and self.step_resources is None:
                entry = self.graphs.select(chunks)
                if entry is not None:
                    hidden = self.graphs.execute(entry,chunks,block_tables)
                    if hidden is not None:
                        if not any(c.sample for c in chunks):
                            return None
                        from itertools import accumulate
                        offsets = accumulate(len(c.token_ids) for c in chunks)
                        rows = torch.tensor([end-1 for c,end in zip(chunks,offsets) if c.sample],
                                            dtype=torch.long,device=hidden.device)
                        if project is not None:
                            return project(model,hidden,rows)
                        return model._project(hidden.index_select(0,rows),self.greedy_output and not logits_required)
            if prepared is not None:
                attention,packet,ready = prepared
                self.stream.wait_event(ready)
            elif self.attention is not None:
                attention = verification or self.attention
                attention.plan_batch(chunks, block_tables, page_size=config.block_size,
                    num_qo_heads=model.config.num_attention_heads,
                    num_kv_heads=model.config.num_key_value_heads,
                    head_dim=model.config.head_dim, dtype=self.cache.key.dtype)
            else:
                from .prefill_attention import TorchBatchPrefill
                attention = TorchBatchPrefill(chunks, self.cache.key.device)
            if self.step_resources is not None:
                tokens,positions,slots,rows,_ = self.step_resources.prefill_inputs(chunks,
                    sample=self.distributed_output or self.rank == 0 or logits_required,
                    prepared=packet if prepared is not None else None)
                if mixed_decode is not None:
                    token_relay.resolve_token_ids(tokens, mixed_decode)
                if self.graphs is not None and prepared is not None and getattr(attention,'graph_entry',None) is not None:
                    hidden=self.graphs.replay(attention)
                    if mixed_decode is not None:
                        return model._project(hidden.index_select(0,rows),self.greedy_output and not logits_required,
                                              bucket_candidates=True)
                    return None
                if project is not None and rows.numel():
                    hidden = (self.graphs.replay(attention) if verification is not None else
                              model.model.prefill_chunk(tokens,slots,slots[:0],self.cache,attention,positions=positions))
                    return project(model,hidden,rows)
                return model.prefill_batch(tokens,positions,slots,self.cache,attention,rows,
                                          greedy=self.greedy_output and not logits_required,
                                          bucket_candidates=mixed_decode is not None)
            tokens, positions, slots, rows = [], [], [], []
            for chunk in chunks:
                tokens.extend(chunk.token_ids)
                positions.extend(range(chunk.start, chunk.start + len(chunk.token_ids)))
                slots.extend(chunk.write_slots)
                if chunk.sample and (self.distributed_output or self.rank == 0 or logits_required):
                    rows.append(len(tokens) - 1)
            tensors = [torch.tensor(values, device=self.cache.key.device, dtype=torch.long)
                       for values in (tokens, positions, slots, rows)]
            if project is not None and rows:
                hidden = model.model.prefill_chunk(tensors[0], tensors[2], tensors[2][:0],
                                                   self.cache,attention,positions=tensors[1])
                return project(model,hidden,tensors[3])
            if ep_local:
                return model.prefill_local(*tensors[:3], self.cache, attention, tensors[3])
            return model.prefill_batch(*tensors[:3], self.cache, attention, tensors[3],
                                      greedy=self.greedy_output and not logits_required)
