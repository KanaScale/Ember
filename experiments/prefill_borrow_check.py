"""TP4 borrowed row correctness, including rank skew and in-place add-norm."""
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from ember.distributed.collective import Collective
from ember.models.prepared_norm import PreparedNorm


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    collective = Collective(dist.group.WORLD,192*5120,fastpath=True,
                              prefill_borrow_reduce_output=True)
    collective.prepare()
    norm = PreparedNorm(f'cuda:{rank}')
    checks = []
    try:
        with torch.cuda.stream(collective.stream),torch.inference_mode():
            torch.manual_seed(42+rank)
            weight = torch.randn(5120,64,device='cuda',dtype=torch.bfloat16)/8
            nw = torch.ones(5120,device='cuda',dtype=torch.bfloat16)
            for rows in (1,80,192):
                source = torch.randn(rows,64,device='cuda',dtype=torch.bfloat16)
                outputs = []
                for borrowed in (False,True):
                    collective.prefill_borrow_reduce_output = borrowed
                    residual = collective.all_reduce(torch.ones(rows,5120,device='cuda',dtype=torch.bfloat16))
                    value = source
                    with collective.prefill_scope():
                        for iteration in range(8):
                            torch.cuda._sleep((rank+iteration%4)*100000)
                            value = collective.linear_reduce(value,weight)
                            if rows>1:
                                assert (value.data_ptr()==collective.buffer.data_ptr())==borrowed
                            norm.add(value,residual,nw,1e-6)
                            # A column projection must consume the result before reuse.
                            value = (value.float() @ weight.float()/5120).to(torch.bfloat16)
                        outputs.append((value.clone(),residual.clone()))
                    collective.stream.synchronize();dist.barrier()
                assert all(torch.equal(a,b) for a,b in zip(*outputs))
                collective.buffer.fill_(float('nan'))
                assert not collective.borrow_reduce_output
                collective.stream.synchronize()
                checks.append({'rows':rows,'iterations':8,'outputs_and_residual_exact':True})
        if rank==0:Path(os.environ['PREFILL_BORROW_RESULT']).write_text(json.dumps({'passed':True,'checks':checks},indent=2))
    finally:
        collective.close();dist.destroy_process_group()


if __name__=='__main__':main()
