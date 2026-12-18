"""Steady-state token throughput and effective concurrency."""


def window(records, requests, length):
    """Use actual published tokens, including tokens that emit no SSE text."""
    assert len(records) == len(requests) > 0
    times = []
    seen = set()
    for r in records:
        key = r['prompt_sha256']
        assert key not in seen and key in requests
        seen.add(key)
        q = requests[key]
        assert q['text_sha256'] == r['text_sha256']
        ts = r['perf_ns']
        assert len(ts) == len(r['token_ids']) == length and ts == sorted(ts)
        assert q['start'] <= ts[0] <= ts[-1] <= q['end']
        times.extend(ts)
    times.sort()
    n = len(times)
    assert n % 4 == 0
    start, end = times[n//4-1], times[3*n//4-1]
    seconds = (end-start)/1e9
    assert seconds > 0
    active = sum(max(0, min(q['end'], end)-max(q['start'], start)) for q in requests.values())
    return dict(tokens=n, steady_tokens=n//2, steady_seconds=seconds, steady_tps=(n//2)/seconds,
                steady_start_ns=start, steady_end_ns=end, mean_concurrency=active/(end-start),
                completions_in_window=sum(start < q['end'] <= end for q in requests.values()))
