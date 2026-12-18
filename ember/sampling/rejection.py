"""Exact rejection sampling on the coordinator. Lookup proposals are point masses."""
import numpy as np


def distribution(row, sampler):
    scores = np.array(row, dtype=np.float64)
    if scores.shape != (sampler.vocab,) or not np.isfinite(scores.max()):
        raise ValueError('invalid speculative logits')
    if not sampler.temp:
        token = scores.argmax()
        scores.fill(0)
        scores[token] = 1
        return scores
    with np.errstate(over='ignore'):
        scores -= scores.max()
        scores /= sampler.temp
    probs = np.exp(scores)
    if sampler.k or sampler.p < 1:
        order = np.argsort(-scores, kind='stable')[:sampler.k or None]
        if sampler.p < 1:
            cumulative = probs[order].cumsum()
            order = order[:np.searchsorted(cumulative, sampler.p*cumulative[-1])+1]
        selected = probs[order]
        probs.fill(0)
        probs[order] = selected
    return probs/probs.sum()


def draw(p, rng):
    return int(rng.choice(len(p), p=p))


def correct(draft, target, proposals, sampler):
    """Return accepted prefix plus either a correction or the final bonus."""
    result = []
    for i, token in enumerate(draft):
        p = distribution(target[i], sampler)
        q = proposals[i] if proposals else None
        mass = q[token] if q is not None else 1.
        if mass <= 0:
            raise ValueError('impossible proposal')
        if sampler.rng.random()*mass >= p[token]:
            if q is None:
                p[token] = 0
            else:
                p = np.maximum(p-q, 0)
            result.append(draw(p/p.sum(), sampler.rng))
            return result
        result.append(token)
    result.append(draw(distribution(target[-1], sampler), sampler.rng))
    return result


def scores(replies, n, vocab):
    parts = [np.frombuffer(r['scores'], dtype=np.float32).reshape(n,-1)
             for r in replies if r['scores']]
    rows = np.concatenate(parts, axis=1)[:, :vocab]
    if rows.shape != (n,vocab) or not np.isfinite(rows.max(axis=1)).all():
        raise ValueError('incomplete verification')
    return rows
