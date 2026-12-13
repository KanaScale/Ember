"""Vocabulary-parallel greedy output: exact scores and token IDs, no full gather."""


def output_contract(vocab_size, partition_width, world_size):
    # Candidate IDs are transmitted as FP32 integers; BF16 scores convert exactly.
    if vocab_size > 1 << 24:
        raise ValueError('greedy candidate IDs require vocabulary <= 2**24')
    return {'version': 2, 'result': 'token_ids', 'dtype': 'int64',
            'vocab_size': vocab_size, 'partition_width': partition_width,
            'world_size': world_size, 'candidate_dtype': 'float32',
            'candidate_columns': 4, 'tie_break': 'lowest-global-token-id',
            'padding': 'excluded', 'completion_domain': 'serial-worker',
            'content_lifetime': 'until-next-worker-execution',
            'full_logits': 'diagnostic-only', 'cuda_reduction': 'fused-candidate-and-select-v1'}


def local_candidate(logits, start, vocab_size):
    if logits.is_cuda:
        from .greedy_kernels import local_candidate as fused_candidate
        return fused_candidate(logits, start, vocab_size)
    import torch
    rows = logits.reshape(-1, logits.shape[-1])
    valid = min(rows.shape[-1], max(0, vocab_size - start))
    # Four FP32 values provide the collective's 16-byte row alignment.
    candidate = torch.zeros((rows.shape[0], 4), dtype=torch.float32, device=rows.device)
    if valid:
        scores, indices = rows[:, :valid].max(dim=-1)
        candidate[:, 0] = scores
        candidate[:, 1] = indices + start
    else:
        candidate[:, 0] = float('-inf')
        candidate[:, 1] = vocab_size
    return candidate


def select_candidates(candidates):
    if candidates.is_cuda:
        from .greedy_kernels import select_candidates as fused_select
        return fused_select(candidates)
    # Rank-major partitions and torch.argmax's first-index rule preserve ties,
    # including the first NaN. Empty trailing shards cannot win an all--inf tie.
    import torch
    winner = candidates[:, :, 0].argmax(dim=0)
    ids = candidates[:, :, 1].gather(0, winner.unsqueeze(0)).squeeze(0)
    return ids.to(torch.int64)
