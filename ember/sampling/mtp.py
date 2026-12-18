"""One-step categorical correction. Keep the complete vocabulary on device."""
import torch


def probabilities(logits, sampler):
    scores = logits.double()
    scores = (scores-scores.amax(-1,keepdim=True))/sampler.temp
    if not sampler.k and sampler.p==1:
        return scores.softmax(-1)
    values, ids = scores.sort(descending=True,stable=True)
    if sampler.k:
        values, ids = values[...,:sampler.k], ids[...,:sampler.k]
    mass = values.exp()
    if sampler.p<1:
        cdf = mass.cumsum(-1)
        mask = cdf[...,:-1]>=sampler.p*cdf[...,-1:]
        mass[...,1:].masked_fill_(mask,0)
    return torch.zeros_like(scores).scatter_(-1,ids,mass/mass.sum(-1,keepdim=True))


def sample(p, uniform):
    cdf = p.cumsum(-1)
    value = torch.searchsorted(cdf,(uniform*cdf[-1]).reshape(1),right=True)
    return torch.where(cdf[-1]>0,value,-1)


def draw(p, rng):
    token = int(sample(p,rng.random()))
    if token<0 or token>=p.numel():
        raise ValueError('invalid draft distribution')
    return token


def correct(z, logits, q, sampler):
    p,bonus = probabilities(logits,sampler).unbind()
    accepted = sampler.rng.random()*q[z]<p[z]
    mass = torch.where(accepted,bonus,(p-q).clamp_min_(0))
    token = sample(mass,sampler.rng.random())
    keep,t = torch.cat((accepted.long().view(1),token)).tolist()
    if t<0 or t>=q.numel():
        raise ValueError('invalid target distribution')
    return [z,t] if keep else [t]
