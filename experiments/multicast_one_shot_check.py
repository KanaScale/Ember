"""TP4 candidate using the installed native multicast one-shot primitive."""
import os,json
from pathlib import Path
import torch
import torch.distributed as dist
from flashinfer.norm import fused_add_rmsnorm
from ember.distributed.collective import Collective


def main():
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    dist.init_process_group('gloo')
    c=Collective(dist.group.WORLD,192*5120)
    c.prepare()
    checks=[]
    try:
        with torch.cuda.stream(c.stream),torch.inference_mode():
            for rows in (8,16,32,64):
                torch.manual_seed(73+rank)
                value=torch.randn(rows,5120,device='cuda',dtype=torch.bfloat16)/8
                stage=c.buffer[:value.numel()].view_as(value)
                stage.copy_(value)
                expected=c._finish_reduce(stage,value.shape)
                stage.copy_(value)
                actual=torch.ops.symm_mem.multimem_one_shot_all_reduce(stage,'sum',c.group.group_name)
                c.stream.synchronize()
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                stage.zero_()
                c.stream.synchronize()
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                checks.append({'rows':rows,'exact':True,'independent_output':True})
            rows=16
            value=torch.full((rows,5120),(rank+1)/64,device='cuda',dtype=torch.bfloat16)
            residual=torch.zeros_like(value);weight=torch.ones(5120,device='cuda',dtype=torch.bfloat16)
            stage=c.buffer[:value.numel()].view_as(value)
            fused_add_rmsnorm(value.clone(),residual.clone(),weight,1e-6)
            c.stream.synchronize()
            graphs={}
            for name in ['original','one_shot']:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=c.stream):
                    residual.zero_()
                    for _ in range(8):
                        stage.copy_(value)
                        output=(c._finish_reduce(stage,value.shape) if name=='original' else
                            torch.ops.symm_mem.multimem_one_shot_all_reduce(stage,'sum',c.group.group_name))
                        fused_add_rmsnorm(output,residual,weight,1e-6)
                graph.replay();c.stream.synchronize()
                torch.testing.assert_close(output,torch.ones_like(output),rtol=0,atol=0)
                graphs[name]=graph
            times={}
            for name,graph in graphs.items():
                dist.barrier()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record();graph.replay();end.record();end.synchronize()
                times[name]=start.elapsed_time(end)
            timing=[None]*4;dist.all_gather_object(timing,times)
            for graph in graphs.values():graph.reset()
        if rank==0:Path(os.environ['EMBER_CHECK_RESULT']).write_text(json.dumps(
            {'passed':True,'checks':checks,'eight_operations_gpu_ms':timing},indent=2))
    finally:c.close();dist.destroy_process_group()


if __name__=='__main__':main()
