"""CPU-only shape rules shared by SAVE preparation, LOAD dispatch and diagnostics."""
def serial_shapes(config):
    """Two-page prompts and whole chunks up to the scheduler's token budget."""
    chunk,page,width = config.prefill_chunk_size,config.block_size,config.max_batch
    candidates = [(chunk,1)] if width==1 else [(2*page,2)]
    if width>1:
        candidates.extend((n,width) for n in (chunk,chunk+width//2,config.prefill_capacity))
    return tuple((rows,n) for rows,n in dict.fromkeys(candidates)
                 if n<=rows<=min(config.prefill_capacity,config.max_context*n)
                 and n*((rows+n*page-1)//(n*page))<config.num_blocks)


def graph_shapes(config):
    chunk,capacity = config.prefill_chunk_size,config.prefill_chunk_size+config.max_batch
    shapes=((chunk,1),(capacity,2))
    if config.coalesce_prefill:
        limit=min(config.coalesce_requests,config.max_batch)
        batches=list(range(2,min(4,limit)+1))
        batches+= [n for n in (8,16,32,64) if n<=limit]
        if limit>4 and limit not in batches:batches.append(limit)
        shapes+=tuple((chunk*batch,batch) for batch in batches
                      if (chunk*batch,batch) not in shapes)
    if config.prefill_tail_graphs:
        shapes+=tuple((config.block_size*batch,batch) for batch in (1,2,4,5)
                      if batch<=config.max_batch and config.block_size*batch<=capacity)
    return shapes


def graph_key(chunks, shapes):
    if any(c.sample for c in chunks):
        return None
    key = sum(len(c.token_ids) for c in chunks),len(chunks)
    if key not in shapes:
        return None
    # Auto selects FA2 when every query is <=64 rows. A graph must retain
    # the backend selected for its seed, even for a different ragged split.
    fa2=max(len(c.token_ids) for c in chunks)<=64
    return key if fa2==((key[0]+key[1]-1)//key[1]<=64) else None


