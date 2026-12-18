import numpy as np
import torch
from ember.scheduling import mtp_sampling as device, rejection as host
from ember.scheduling.sampling import Sampler


def test_device_correct():
    for k,p in ((0,1.),(3,.9),(0,.75),(1,1.)):
        def make():
            return Sampler(None,5,[],[],temperature=.75,seed=7,top_k=k,top_p=p)
        a,b = make(),make()
        rng = np.random.default_rng(71)
        for _ in range(32):
            x,y,z = rng.integers(-2,3,(3,5)).astype('float32')
            q = host.distribution(x,a)
            d = device.probabilities(torch.tensor(x),b)
            np.testing.assert_allclose(q,d.numpy(),atol=1e-12)
            first = host.draw(q,a.rng)
            assert device.draw(d,b.rng)==first
            assert host.correct([first],[y,z],[q],a)==device.correct(
                first,torch.tensor(np.stack((y,z))),d,b)
