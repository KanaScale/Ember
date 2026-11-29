"""Observe pre-sample logits and actual batch shape in the pinned SGLang fork.

This synchronizes GPU work and perturbs scheduling. Never use these timings as
performance evidence. It neither requests API logprobs nor modifies logits.
"""
import json
import logging
import os


def record_batch(batch, forward_batch, logits_output, can_run_graph, rank):
    if os.environ.get("EMBER_BATCH_DIAGNOSTIC") != "1" or rank != 0:
        return
    if batch is None or logits_output is None:
        raise RuntimeError("batch diagnostic requires a normal generation batch")
    logits = logits_output.next_token_logits
    reqs = batch.reqs
    lengths = forward_batch.seq_lens_cpu.tolist()
    if logits.ndim != 2 or logits.shape[0] != len(reqs) or len(lengths) != len(reqs):
        raise RuntimeError("batch diagnostic row alignment failed")
    values, indices = logits.topk(5, dim=-1)
    values, indices = values.tolist(), indices.tolist()
    argmax = logits.argmax(dim=-1).tolist()
    rows = [dict(request_id=req.rid, seq_len=length, batch_row=row_index,
                 output_position=length - len(req.origin_input_ids),
                 argmax=chosen, top_ids=ids, top_logits=scores)
            for row_index, (req, length, chosen, ids, scores) in enumerate(zip(
                reqs, lengths, argmax, indices, values))]
    logging.getLogger(__name__).warning("[Ember batch diagnostic] %s", json.dumps({
        "batch_size": len(reqs), "forward_mode": forward_batch.forward_mode.name,
        "can_run_graph": bool(can_run_graph), "logits_dtype": str(logits.dtype),
        "rows": rows,
    }))
