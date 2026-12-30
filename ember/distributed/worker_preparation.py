"""Prepare a successor without changing the current GPU execution's state."""
import time
import torch

from ember.execution.prefill_attention import PagedChunkAttention
from ember.resources.workspace_plan import qualified_backend_files


class WorkerPreparation:
    def __init__(self, prefill, graphs):
        # Audited H20 FA2/FA3 planners only compute float-scratch offsets; their
        # H2D writes target private integer plans and metadata. Execution still
        # uses the existing serial float workspace for either backend.
        if (not qualified_backend_files() or torch.cuda.get_device_capability() != (9, 0)
                or prefill.attention.wrapper._backend not in ('fa2', 'fa3', 'vllm-fa3')):
            raise ValueError('worker preparation requires the audited H20 FlashInfer backend')
        self.prefill, self.graphs = prefill, graphs
        self.stream = torch.cuda.Stream()
        self.ready = torch.cuda.Event()
        pair = prefill.graphs.mixed_pair if prefill.graphs is not None else ()
        self.attentions = [e.attention for e in pair] if pair else [
            prefill.attention, PagedChunkAttention(workspace=prefill.attention.workspace,
                fa3_config=prefill.attention.fa3_config,
                step_resources=prefill.step_resources, mixed_fa2_policy=prefill.attention.mixed_fa2_policy,
                groups=prefill.cache.groups)]
        # Bind only after graph restore. Each slot owns two integer plans
        # whose kernels use the same float scratch serially.
        for attention in self.attentions:
            if attention.mixed_fa2_policy == 'split':
                attention.decode_wrapper = attention.make_plan(backend='fa2')
        self.slot = 1
        self.stats = dict(commands=0, pending_commands=0, decode_packets=0, prefill_plans=0,
                          prepare_seconds=0.0, sampled_pending=0, sampled_gpu_busy=0)

    def prepare(self, command, pipeline):
        op = command['op']
        if op not in ('execute', 'prefill_batch'):
            return None, None
        began = time.perf_counter()
        self.stats['commands'] += 1
        self.stats['pending_commands'] += int(pipeline.pending)
        if pipeline.pending and self.stats['sampled_pending'] < 16:
            self.stats['sampled_pending'] += 1
            self.stats['sampled_gpu_busy'] += int(not pipeline.event.query())
        decode = command['plan'] if op == 'execute' else command.get('decode_plan')
        decode_packet = self.graphs.prepare(decode) if decode is not None else None
        self.stats['decode_packets'] += int(decode is not None)
        prefill_packet = None
        if op == 'prefill_batch':
            p = self.prefill
            packet = p.step_resources.prepare_prefill(command['chunks'],sample=True)
            slot = self.slot
            attention = self.attentions[slot]
            self.slot = 1-self.slot
            decode = command.get('mixed_decode')
            mixed = len(decode.tasks) if decode is not None else 0
            if p.graphs is not None and not mixed:
                attention = p.graphs.select(command['chunks']) or attention
            elif p.graphs is not None and p.graphs.large_pair:
                attention = p.graphs.select_large(command['chunks'],packet[0]) or attention
            with torch.cuda.stream(self.stream):
                attention.plan_batch(command['chunks'],command['block_tables'],
                    page_size=p.config.block_size, num_qo_heads=p.model.config.num_attention_heads,
                    num_kv_heads=p.model.config.num_key_value_heads, head_dim=p.model.config.head_dim,
                    dtype=p.cache.key.dtype, mixed_rows=mixed)
                if p.graphs is not None and p.graphs.mixed_pair and attention is self.attentions[slot]:
                    attention.graph_entry = p.graphs.bind_mixed(slot,packet[0],len(command['chunks'])) if mixed else None
                if mixed and getattr(attention,'graph_entry',None) is not None:
                    attention.live_shape = (packet[0],len(command['chunks']))
                self.ready.record(self.stream)
            prefill_packet = attention,packet,self.ready
            self.stats['prefill_plans'] += 1
        self.stats['prepare_seconds'] += time.perf_counter()-began
        return decode_packet,prefill_packet

    def report(self):
        overrides = sum(getattr(a.wrapper, 'fa2_overrides', 0) for a in self.attentions)
        return dict(self.stats, mixed_fa2_policy=self.attentions[0].mixed_fa2_policy,
                    mixed_fa2_overrides=overrides)

    def close(self):
        self.stream.synchronize()
        self.attentions.clear()
        self.prefill = self.graphs = None
