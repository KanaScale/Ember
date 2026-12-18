"""Process-local eager kernels used outside the restored decode graph."""


def prime_prefill(model, cache, stream, workspace):
    """Bind the eager entry points with private storage while graph builds run.

    Weights can still be in flight. Match the worker's dtypes, KV strides and
    vocabulary partition without reading parameters or touching live KV pages.
    """
    import torch
    from .greedy_output import local_candidate, select_candidates

    if getattr(model, 'from_image', False):
        prepare, c = model.model.prepare, model.config
        h, k, dim, eps, theta = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps, c.rope_theta
    else:
        attn = model.model.layers[0].self_attn
        prepare = attn.prefill_qkv_prepare
        h, k, dim, eps, theta = attn.num_heads, attn.num_kv_heads, attn.head_dim, attn.q_norm.eps, attn.rope_theta
    head = model.lm_head
    with torch.inference_mode(), torch.cuda.stream(stream):
        def zeros(*shape):
            return torch.zeros(shape, device=cache.key.device, dtype=cache.compute_dtype)

        # Embedding, row selection and the process-local cuBLAS handle.
        ids = torch.zeros(1, dtype=torch.long, device=cache.key.device)
        # Scratch is idle until graph execution. Keep the
        # GEMM operand out of the allocator while Foundry replays SAVE offsets.
        scratch = workspace.view(cache.compute_dtype)
        table = scratch[:128 * model.config.hidden_size].view(128, -1).zero_()
        local = ids - model.model.embed_tokens.start
        valid = (local >= 0) & (local < table.size(0))
        x = torch.nn.functional.embedding(local.clamp(0, table.size(0) - 1), table) * valid.unsqueeze(-1)
        torch.mm(table, table.t())
        torch.nn.functional.linear(x, table)
        x.index_select(0, ids)

        # Process-local cuBLAS and embedding are now ready. The image kernels
        # already have device functions and need no synthetic invocation.
        if getattr(model, 'operators', None) is not None:
            return

        # Only slot zero is accessed, in two one-slot private views.
        def slot(tensor):
            return torch.empty_strided((1, k, dim), tensor[0].stride(), device=tensor.device, dtype=tensor.dtype)

        scale = zeros(dim)
        prepare(zeros(1, (h + 2 * k) * dim), scale, scale, ids, ids,
                slot(cache.key), slot(cache.value), h, k, dim, eps, theta)
        logits = scratch[:head.out_features].view(1, -1).zero_()
        candidate = local_candidate(logits, head.collective.rank * head.out_features, head.vocab_size)
        select_candidates(candidate.repeat(head.collective.world_size, 1, 1))
