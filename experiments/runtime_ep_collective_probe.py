"""One-shot H20 EP route/reduce and CUDA graph correctness probe."""
import os

import torch
import torch.distributed as dist
from torch.nn import functional as F

from ember.models.expert_parallel import ExpertParallelMLP
from ember.models.qwen3_moe import Qwen3MoeConfig
from ember.distributed.collective import Collective


def main():
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    group = dist.new_group(ranks=list(range(world)), backend='gloo')
    collective = Collective(group, capacity=4096, dtype=torch.bfloat16)
    collective.prepare()
    config = Qwen3MoeConfig.from_dict(dict(
        model_type='qwen3_moe', vocab_size=32, hidden_size=64,
        intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=4, head_dim=16, num_experts=16,
        num_experts_per_tok=4, moe_intermediate_size=32, norm_topk_prob=True))
    module = ExpertParallelMLP(config, collective).to('cuda', dtype=torch.bfloat16).eval()
    torch.manual_seed(42)
    router = torch.randn(16, 64, dtype=torch.bfloat16, device='cuda') * .1
    gate_up = torch.randn(16, 64, 64, dtype=torch.bfloat16, device='cuda') * .1
    down = torch.randn(16, 64, 32, dtype=torch.bfloat16, device='cuda') * .1
    with torch.no_grad():
        module.gate.weight.copy_(router)
        module.experts.gate_up_proj.copy_(gate_up[rank * 4:(rank + 1) * 4])
        module.experts.down_proj.copy_(down[rank * 4:(rank + 1) * 4])
    x = torch.randn(5, 64, dtype=torch.bfloat16, device='cuda')
    actual = module(x)
    scores, ids = F.softmax(F.linear(x, router).float(), dim=-1).topk(4, dim=-1)
    scores /= scores.sum(-1, keepdim=True)
    reference = torch.zeros_like(x)
    for token in range(5):
        for slot in range(4):
            expert = int(ids[token, slot])
            a, b = F.linear(x[token], gate_up[expert]).chunk(2)
            part = F.linear(F.silu(a) * b, down[expert])
            reference[token] += (part * scores[token, slot].to(part.dtype)).to(reference.dtype)
    torch.cuda.synchronize()
    error = (actual - reference).abs().max().item()
    assert error < .15, error
    static_x = x[:1].clone()
    for _ in range(3):
        module(static_x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module(static_x)
    graph.replay()
    torch.cuda.synchronize()
    replay_error = (captured - module(static_x)).abs().max().item()
    assert replay_error == 0, replay_error
    if rank == 0:
        print(dict(ep_size=world, eager_max_abs=error,
                   replay_max_abs=replay_error, graph_nodes=len(graph.debug_dump) if False else 'captured'), flush=True)
    dist.barrier(group)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
