"""Fixed, directly scored Qwen3 probes and independent low-bit GPU checks."""
from pathlib import Path
import random
import re

from experiments.startup_fairness import clock, read, write


def questions():
    rng = random.Random(1216)
    for op in ('+', '-', '*'):
        for _ in range(12):
            a, b = rng.randrange(120, 990), rng.randrange(11, 99)
            answer = {'+': a+b, '-': a-b, '*': a*b}[op]
            yield op, f'{a} {op} {b}', str(answer)
    for _ in range(12):
        nums = rng.sample(range(1000, 10000), 9)
        i = rng.randint(1, 9)
        yield 'lookup', f'In {nums}, what is item number {i}, counting from 1?', str(nums[i-1])


def leading_integer(text):
    """Allow thousands separators but never count a partial numeral or an ordinal."""
    match = re.match(r'(-?(?:\d{1,3}(?:,\d{3})+|\d+))(?!\w|[,.]\d)', text.strip())
    return match[1].replace(',', '') if match else None


def score(engine, folder):
    items = list(questions())
    prompts = ['<|im_start|>user\nReturn only the integer answer. '+q+
               '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' for _,q,_ in items]
    answers = engine.generate_many(prompts, 8)
    rows = []
    for (op, question, gold), reply in zip(items, answers, strict=True):
        t = reply['text'].strip()
        # Score the leading integer only. Greedy outputs continue past EOS in the throughput runs.
        rows.append(dict(op=op, question=question, gold=gold, text=t, tokens=reply['token_ids'],
                         correct=leading_integer(t) == gold))
    write(folder/'answers.json', rows)
    print('score',sum(x['correct'] for x in rows),len(rows),flush=True)


def kernel_checks(folder):
    import torch
    from ember.models.weight_only_kernel import linear, tiles
    device = 'cuda'
    torch.manual_seed(1216)
    results = []
    for k, m in [(256, 129), (5120, 1), (5120, 64)]:
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        n = 192
        scale = torch.rand(n, k//128, device=device, dtype=torch.bfloat16) * .008
        # Every valid E4M3FN code, including both signed zeros and subnormals.
        w = torch.arange(256, device=device, dtype=torch.uint8).repeat(n, k//256)
        w[(w & 127) == 127] = 0
        w = w.flatten()[torch.randperm(w.numel(),device=device)].view(n,k)
        expected = w.view(torch.float8_e4m3fn).float() * scale.float().repeat_interleave(128, 1)
        y = linear(x, w, scale, None, 128, True, fp8=True)
        ref = torch.nn.functional.linear(x,expected.bfloat16())
        diff = (y.float()-ref.float()).abs()
        rel = (diff.norm()/ref.float().norm()).item()
        assert rel < .001, rel
        results.append(dict(k=k, m=m, split=tiles(m,n,k,128)[3], maximum=diff.max().item(), relative=rel))
    write(folder/'fp8-device.json', results)


def probe(folder):
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    config = ParallelConfig(**read(folder/'config.json'))
    engine = DistributedEngine(config)
    try:
        write(folder/'marks.json',dict(ready=clock()))
        score(engine, folder)
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())
    if Path(config.model).name == 'fp8':
        kernel_checks(folder)


if __name__ == '__main__':
    import sys
    probe(Path(sys.argv[1]))
