"""Small real TP4 smoke test before full-model qualification."""
import os
import torch
import torch.distributed as dist
from ember.distributed.collective import Collective


def main():
    rank = int(os.environ['RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    c = Collective(dist.group.WORLD,64*5120,fastpath=True,push_reduce=True)
    c.prepare()
    with torch.cuda.stream(c.stream):
        x = torch.full((1,5120),rank+1,device='cuda',dtype=torch.bfloat16)
        y = c.all_reduce(x)
        c.stream.synchronize()
        torch.testing.assert_close(y,torch.full_like(y,10),rtol=0,atol=0)
        generator=torch.Generator(device='cuda');generator.manual_seed(832)
        operands=torch.randn(4,32768,device='cuda',dtype=torch.bfloat16,generator=generator)
        operands[:,::7]=0
        operands[1,1::7]=-operands[0,1::7]
        expected=operands.double().sum(0).bfloat16()
        torch.testing.assert_close(c.all_reduce(operands[rank]),expected,rtol=0,atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=c.stream):
            output = c.all_reduce(x)
        for step in range(12):
            x.fill_(rank+step)
            graph.replay()
            c.stream.synchronize()
            torch.testing.assert_close(output,torch.full_like(output,6+4*step),rtol=0,atol=0)
        graph.reset()
    c.close()
    dist.destroy_process_group()
    print('push eager/replay passed',rank,flush=True)


if __name__=='__main__':
    main()
