"""Prefill execution over shared cache and attention resources."""
import torch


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
                                                 fa3_config=config if hasattr(model, 'dense_ops') else None,
                                                 mixed_fa2_policy=(config.mixed_fa2_policy
                                                     if config.schedule.mixed_fa2 else 'auto'), groups=cache.groups)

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
