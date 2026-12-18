"""Batch prompt lookup on the proposing worker. No model or draft KV allocation."""
import torch


def lookup_batch(histories, widths, device, window=8):
    """For each suffix, prefer longest match then latest previous end position."""
    lengths = [len(h) for h in histories]
    size = max(lengths)
    span = min(window,size)
    # Window endpoints stop before the final token. Left padding cannot
    # match a real token, even for a one-token request in a longer batch.
    tokens = torch.tensor([(-1,)*(span-1)+tuple(h)+(-1,)*(size-len(h)) for h in histories],
                          dtype=torch.int32,device=device)
    limits = torch.tensor(lengths,device=device)
    rows = torch.arange(len(histories),device=device)
    ends = torch.arange(size,device=device)
    windows = tokens.unfold(1,span,1)
    tail = windows[rows,limits-1]
    same = (windows==tail[:,None,:]).flip(2)
    length = same.cumprod(2,dtype=torch.int32).sum(2)
    length.masked_fill_(ends[None,:]>=limits[:,None]-1,0)
    score,pos = (length*size+ends).max(1)
    offsets = pos[:,None]+1+torch.arange(max(widths),device=device)
    available = (score[:,None]>=size)&(offsets<limits[:,None])
    drafts = tokens[:,span-1:].gather(1,offsets.clamp_max(size-1))
    result = drafts.masked_fill_(~available,-1).tolist()
    return [tuple(t for t in ids[:n] if t>=0) for ids,n in zip(result,widths,strict=True)]
