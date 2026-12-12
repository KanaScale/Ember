"""Prepare a fixed real layer input on CPU, or compare one local MoE backend.

GPU mode requires an active scheduler allocation; no model/graph archive edits.
Four expert partitions run sequentially on one allocated GPU, not distributed EP.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime

ROOT = Path('/home/kanascale/Ember')
MODEL = Path('/home/kanascale/models/Qwen3-30B-A3B')
OUT = ROOT / 'experiments/runs/ep-stable-decode-diagnosis-20261211'


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def prepare():
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    torch.set_num_threads(4)
    source = ROOT / 'experiments/runs/ep-layer0-boundary-20261211/ember.pt'
    x = torch.load(source, map_location='cpu', weights_only=True)['mlp_input'][-4:].contiguous()
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    name = 'model.layers.0.mlp.gate.weight'
    with safe_open(MODEL/index[name], framework='pt', device='cpu') as f:
        gate = f.get_tensor(name)
    # Freeze a shared routing fixture. CPU FP32 routing is not claimed to match GPU BF16 routing.
    probs = F.softmax(F.linear(x.float(), gate.float()), -1)
    scores, ids = probs.topk(8, dim=-1)
    scores = scores/scores.sum(-1, keepdim=True)
    fixture = dict(x=x, ids=ids.int(), scores=scores)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(fixture, OUT/'fixture.pt')
    info = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                layer=0, shape=list(x.shape), token_selection='last four rows of saved 24-token real Ember prefill',
                routing='fixed CPU FP32 gate/top8/renormalize; isolates expert kernels',
                tensor_hashes={k:tensor_hash(v) for k,v in fixture.items()},
                model_config_sha256=hashlib.sha256((MODEL/'config.json').read_bytes()).hexdigest(),
                model_manifest_sha256=hashlib.sha256((MODEL/'model.sha256').read_bytes()).hexdigest(),
                route_counts=[int(((ids>=32*r)&(ids<32*(r+1))).sum()) for r in range(4)],
                active_experts=[len(set(ids[(ids>=32*r)&(ids<32*(r+1))].tolist())) for r in range(4)])
    (OUT/'fixture.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))


def run(args):
    state = json.loads(subprocess.check_output(['scheduler','status','--gpus',str(args.gpu)]))
    now = datetime.fromisoformat(state['now'])
    lease = next(a for a in state['my_allocations'] if a['id']==args.allocation)
    assert str(args.gpu) in lease['active_gpu_ids'] and lease['state']=='active'
    assert datetime.fromisoformat(lease['start']) <= now < datetime.fromisoformat(lease['end'])
    assert state['monitor']['fresh'] and not state['monitor']['error']
    assert not state['monitor']['processes'][str(args.gpu)]
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    torch.set_num_threads(1)
    fixture = torch.load(OUT/'fixture.pt',map_location='cpu',weights_only=True)
    x, ids, scores = [fixture[k].cuda() for k in ('x','ids','scores')]
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    tactic = None
    if args.vllm_t4:
        tactic = (64, ((64, 64), 1), ((64, 64), (1, 1), False))
    if args.backend == 'triton':
        from sglang.srt.server_args import ServerArgs
        from sglang.srt.runtime_context import publish, get_parallel
        publish(ServerArgs(model_path=str(MODEL)), role='scheduler')
        # Local expert probe has no TP group or symmetric allocation.
        get_parallel().override_permanently(tp_group=None)
    rows, outputs = [], []
    for rank in range(4):
        parts = {k:[] for k in ('gate','up','down')}
        for expert in range(rank*32,(rank+1)*32):
            for kind in parts:
                name=f'model.layers.0.mlp.experts.{expert}.{kind}_proj.weight'
                with safe_open(MODEL/index[name],framework='pt',device='cpu') as f:
                    parts[kind].append(f.get_tensor(name))
        w1=torch.cat((torch.stack(parts['gate']),torch.stack(parts['up'])),dim=1).cuda()
        w2=torch.stack(parts['down']).cuda()
        del parts
        if args.backend == 'cute':
            from flashinfer import cute_dsl_fused_moe_bf16
            from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import interleave_up_gate_sm90
            packed=interleave_up_gate_sm90(w1)
            def forward():
                return cute_dsl_fused_moe_bf16(x,ids,scores,packed,w2,
                    num_experts=128,top_k=8,num_local_experts=32,
                    local_expert_offset=rank*32,use_fused_finalize=False,tactic=tactic)
        else:
            from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
            from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
            from sglang.srt.layers.moe.topk import StandardTopKOutput
            local=ids-rank*32
            local=torch.where((local>=0)&(local<32),local,-1)
            top=StandardTopKOutput(scores,local,None)
            config=MoeRunnerConfig(num_experts=128,num_local_experts=32,
                hidden_size=2048,intermediate_size_per_partition=768,top_k=8,
                inplace=False,gate_up_interleaved=False)
            def forward():
                return fused_experts(x,w1,w2,top,config)
        with torch.inference_mode():
            for _ in range(3):forward()
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):actual=forward()
            for _ in range(3):graph.replay()
            torch.cuda.synchronize()
            # One measurement group; repetitions only amortize event/replay resolution.
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):graph.replay()
            end.record();end.synchronize()
            ms=start.elapsed_time(end)/100
            expected=torch.zeros_like(x,dtype=torch.float32)
            for e in range(32):
                ti,ki=torch.where(ids==rank*32+e)
                if not ti.numel():continue
                gate,up=F.linear(x[ti].float(),w1[e].float()).chunk(2,-1)
                y=F.linear(F.silu(gate)*up,w2[e].float())
                expected.index_add_(0,ti,y*scores[ti,ki,None])
            delta=actual.float()-expected
            rows.append(dict(rank=rank,graph_ms=ms,
                relative_rmse=float(delta.square().mean().sqrt()/expected.square().mean().sqrt()),
                max_abs=float(delta.abs().max())))
            outputs.append(actual.cpu())
        del graph,actual,expected,w1,w2
    import importlib.metadata as metadata
    result=dict(backend=args.backend,label=args.label,gpu=args.gpu,allocation=args.allocation,
                tactic=tactic,torch=torch.__version__,flashinfer=metadata.version('flashinfer-python'),
                fixture_sha256=hashlib.sha256((OUT/'fixture.pt').read_bytes()).hexdigest(),rows=rows,
                scope='expert computation only, identical frozen x/topk/scores/weights; no router or communication; not model throughput')
    torch.save(outputs,OUT/f'{args.label}-outputs.pt')
    (OUT/f'{args.label}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--backend',choices=['cute','triton'])
    p.add_argument('--label')
    p.add_argument('--gpu',type=int,choices=[4,5,6,7])
    p.add_argument('--allocation')
    p.add_argument('--vllm-t4',action='store_true',help='Use observed vLLM T4 cache tactic')
    a=p.parse_args()
    if a.prepare:prepare()
    else:
        assert a.backend and a.label and a.gpu is not None and a.allocation
        run(a)
