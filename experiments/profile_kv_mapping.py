"""One mapping lifecycle, server-local per-driver-call attribution."""
import json
import sys
import time
from pathlib import Path
import torch
from ember.kv_cache import CacheGeometry,PagedKVStore


class TimedDriver:
    def __init__(self,driver):self.driver,self.calls=driver,{}
    def __getattr__(self,name):
        function=getattr(self.driver,name)
        def call(*args):
            started=time.monotonic()
            result=function(*args)
            elapsed=time.monotonic()-started
            record=self.calls.setdefault(name,{'count':0,'seconds':0.0})
            record['count']+=1;record['seconds']+=elapsed
            return result
        return call


def main():
    torch.cuda.set_device(0)
    cache=PagedKVStore(CacheGeometry(64,4993,16,2,128),device='cuda',dtype=torch.bfloat16,elastic=True)
    vmm=cache.virtual
    torch.cuda.synchronize()
    timer=TimedDriver(vmm.cuda);vmm.cuda=timer
    groups=list(range(2,2+768*1024**2//vmm.plan.group_bytes))
    phases={}
    for name,delta in [('commit',{'commit':groups,'release':[]}),
                       ('release',{'commit':[],'release':groups})]:
        timer.calls={}
        started=time.monotonic();vmm.update(delta);torch.cuda.synchronize()
        phases[name]={'completed_seconds':time.monotonic()-started,'calls':{k:dict(v) for k,v in timer.calls.items()},
                      'changed_bytes':len(groups)*vmm.plan.group_bytes,
                      'residency':vmm.report()}
    cache.close()
    Path(sys.argv[1]).write_text(json.dumps(phases,indent=2));print(json.dumps(phases))


if __name__=='__main__':main()
