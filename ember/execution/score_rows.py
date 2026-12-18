"""Request-time projection rows, from either persisted decode or live execution."""
import torch
from torch.nn.functional import linear


def pack_scores(values, greedy, start, vocab, selection=None, *, draws=(), collective=None):
    """One contiguous reply per rank. Keep the projection's original batch shape."""
    if not greedy and not draws:
        return values.float().cpu().numpy().tobytes()
    if selection is None:
        from . import greedy_output as selection

    def rows(indices):
        if indices[-1] - indices[0] + 1 == len(indices):
            return values[indices[0]:indices[-1]+1]
        return torch.stack([values[i] for i in indices])

    pieces = []
    excluded = set(greedy)
    if draws:
        from ember.sampling.device import sample
        tokens = sample(values, draws, vocab, collective)
        if tokens is not None:
            pieces.append(tokens.float())
        excluded.update(i for i,_ in draws)
    full = tuple(i for i in range(len(values)) if i not in excluded)
    if full:
        pieces.append(rows(full).float().flatten())
    if greedy:
        candidates = selection.local_candidate(rows(greedy), start, vocab)
        pieces.append(candidates[:, :2].reshape(-1))
    if not pieces:
        torch.cuda.current_stream().synchronize()
        return b''
    packed = torch.cat(pieces) if len(pieces)>1 else pieces[0]
    return packed.cpu().numpy().tobytes()


def score(command, rank, cache, graphs, prefill, token_relay):
    plan = command.get('plan')
    model = graphs.execution.model
    distributed = getattr(model, 'greedy_output', False)

    def project(model, hidden, rows):
        if (positions := command.get('verify_rows')) is not None:
            indices = torch.as_tensor(positions,device=hidden.device,dtype=torch.long)
            hidden = hidden.index_select(0,indices)
        if command.get('verify'):
            return model._project(hidden,True,bucket_candidates=True).reshape(-1)
        if rank and not distributed:
            return None
        if command.get('verify_logits'):
            hidden = hidden[:sum(len(c.token_ids) for c in command['chunks'])]
        else:
            hidden = hidden.index_select(0,rows)
        return linear(hidden, model.lm_head.weight, getattr(model.lm_head,'bias',None))

    with torch.inference_mode():
        if plan is None:
            stream = torch.cuda.current_stream()
            if not command.get('ordinary'):
                cache.copy_pages(command['copies'])
                if prefill.stream!=stream:
                    prefill.stream.wait_stream(stream)
            verification = None
            if (command.get('ordinary') and command.get('verify') and command.get('verify_rows') is None
                    and prefill.config.verification_shapes):
                chunks = command['chunks']
                verification = prefill.graphs.verification.get((sum(len(c.token_ids) for c in chunks),len(chunks)))
            values = prefill.batch(command['chunks'],command['block_tables'],project=project,verification=verification)
            if prefill.stream!=stream:
                stream.wait_stream(prefill.stream)
        else:
            cache.copy_pages(plan.copies)
            entry = (graphs.entries[graphs.bucket_rows[len(plan.tasks)]] if graphs.entries else
                     graphs._allocate(len(plan.tasks),decode_bucket=False))
            graphs._fill(entry,plan)
            if token_relay is not None:
                token_relay.resolve_inputs(entry,plan)
            if command.get('verify'):
                values = graphs.replay(entry,plan)[:len(plan.tasks)]
            elif command.get('replay_scores'):
                graphs.replay(entry,plan)
                graphs.score_replays += 1
                values = graphs.score_buffer.local[:len(plan.tasks)]
            else:
                hidden = model.model(entry.token_ids,entry.positions,entry.write_slots,entry.context_slots,
                                     entry.context_lengths,cache,entry.decode_attention)
                rows = [i for i,t in enumerate(plan.tasks) if t.sample]
                values = project(model,hidden,torch.tensor(rows,device=hidden.device)) if rows else None
        if command.get('verify'):
            return values.cpu().tolist()
        if values is None:
            torch.cuda.current_stream().synchronize()
            return b''
        return pack_scores(values, command.get('greedy_rows', ()), rank * values.shape[-1],
                           model.config.vocab_size, getattr(model.lm_head, 'selection', None),
                           draws=command.get('draws', ()),
                           collective=model.lm_head.collective if distributed else None)
