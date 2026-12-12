"""Local EP CuTe finalize path probe; no model or archive mutation."""
import json
import torch
from flashinfer import cute_dsl_fused_moe_bf16


def main():
    torch.cuda.set_device(0)
    torch.manual_seed(31)
    x = torch.randn(4, 2048, device='cuda', dtype=torch.bfloat16) * .01
    ids = torch.randint(0, 128, (4, 8), device='cuda', dtype=torch.int32)
    scales = torch.softmax(torch.randn(4, 8, device='cuda'), dim=-1)
    w1 = torch.randn(32, 1536, 2048, device='cuda', dtype=torch.bfloat16) * .01
    w2 = torch.randn(32, 2048, 768, device='cuda', dtype=torch.bfloat16) * .01

    def run(fused, tactic=None):
        return cute_dsl_fused_moe_bf16(x, ids, scales, w1, w2,
            num_experts=128, top_k=8, num_local_experts=32,
            local_expert_offset=0, use_fused_finalize=fused, tactic=tactic)

    results = {}
    for fused in (False, True):
        for _ in range(5):
            output = run(fused)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):
            output = run(fused)
        end.record(); end.synchronize()
        results[str(fused)] = dict(ms=start.elapsed_time(end) / 100,
                                   output=output.float().cpu())
    old, new = results['False']['output'], results['True']['output']
    print(json.dumps(dict(deterministic_ms=results['False']['ms'],
                          fused_ms=results['True']['ms'],
                          max_abs=(old - new).abs().max().item(),
                          mismatch=(old != new).sum().item())), flush=True)
    baseline = old
    tactics = [
        (128, ((128, 128), 1), ((128, 64), (1, 1), False)),
        (128, ((128, 192), 1), ((128, 64), (1, 1), False)),
        (128, ((128, 256), 1), ((128, 64), (1, 1), False)),
        (128, ((128, 64), 1), ((128, 128), (1, 1), False)),
        (128, ((128, 128), 1), ((128, 128), (1, 1), False)),
        (128, ((128, 64), 1), ((128, 128), (1, 2), False)),
    ]
    for tactic in tactics:
        try:
            for _ in range(3):
                output = run(False, tactic)
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(50):
                output = run(False, tactic)
            end.record(); end.synchronize()
            actual = output.float().cpu()
            print(json.dumps(dict(tactic=tactic, ms=start.elapsed_time(end) / 50,
                                  max_abs=(baseline - actual).abs().max().item(),
                                  mismatch=(baseline != actual).sum().item())), flush=True)
        except Exception as exc:
            print(json.dumps(dict(tactic=tactic, error=str(exc)[:300])), flush=True)
    for tactic in (None, tactics[1], tactics[3]):
        for _ in range(5):
            run(False, tactic)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(False, tactic)
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(200):
            graph.replay()
        end.record(); end.synchronize()
        print(json.dumps(dict(graph_tactic=tactic,
                              graph_ms=start.elapsed_time(end) / 200,
                              max_abs=(baseline - captured.float().cpu()).abs().max().item())), flush=True)


if __name__ == '__main__':
    main()
