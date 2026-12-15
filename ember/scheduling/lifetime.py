"""Page demand through delayed completion under a decode-first schedule."""


def decode_boundaries(lookup, rank_slots):
    """Bind graph changes and potential FA2 split losses once at LOAD."""
    result = {}
    for n in range(1,len(lookup)-1):
        bucket = lookup[n]
        if lookup[n+1]!=bucket:
            result[n] = ()  # Another row would change the replay graph.
            continue
        # Splits per row can drop on any rank. Keep each distinct constraint.
        slots = {rank[bucket] for rank in rank_slots if bucket in rank}
        drops = [(k,k//n) for k in sorted(slots) if k//n>k//(n+1)]
        if drops:
            result[n] = tuple(drops)
    return result


def crosses_boundary(boundary,active,candidate,block):
    if not boundary:
        return True
    # live_kv.split_pages uses a minimum chunk of 128 tokens in whole pages.
    chunk = max(128//block,1)*block
    for slots,level in boundary:
        def demand(r):
            return min(level,(r.capacity_tokens+chunk-1)//chunk)
        if sum(map(demand,active))+demand(candidate)>slots:
            return True
    return False


def lifetime_fits(active, candidate, block, capacity):
    """Decode-first iterations and one outstanding reply. Count shared pages as private."""
    if candidate.generated:
        return False
    copies = 1  # Candidate may attach a partial prefix.
    decoders = []
    prompts = [(len(candidate.prompt_tokens)-1, candidate.capacity_tokens)]
    for r in active:
        if not r.generated:
            copies += 1
            prompts.append((len(r.prompt_tokens)-1,r.capacity_tokens))
        elif r.processed == len(r.prompt_tokens)+len(r.generated)-1:
            # Include the successor's allocations before the worker returns the
            # final sample. No release credit for a prompt still being filled.
            copies += len(r.generated)==1 and r.processed%block!=0
            decoders.append((r.capacity_tokens-r.processed+1,r.processed,r.capacity_tokens))
        else:
            return False  # Rebuilding a retracted sequence.
    def pages(tokens):
        return (tokens+block-1)//block

    # Charge a temporary source page for every unfinished prompt and
    # potentially shared first decode tail. Padding was removed by the pool.
    if copies+sum(pages(cap) for _,cap in prompts)>capacity:
        return False
    # Growth is monotone between retirement boundaries.
    for t in sorted({end for end,_,_ in decoders}):
        need = copies+sum(pages(min(start+t,cap)) for start,cap in prompts)
        need += sum(pages(min(start+t,cap)) for end,start,cap in decoders if end>=t)
        if need>capacity:
            return False
    return True
