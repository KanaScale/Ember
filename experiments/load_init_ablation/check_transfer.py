"""GPU correctness probe for strided TP shards, tail padding and slot reuse."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from run import identity, kv, read, write


def check(library):
    import torch
    from ember.weights.weight_pipeline import WeightPipeline
    torch.manual_seed(71)
    device = 'cuda:0'
    # Two different row pitches cross 64 KiB staging boundaries.
    base = torch.randn(317, 2048, dtype=torch.bfloat16)
    model = torch.nn.Linear(512, 643, bias=True, device=device, dtype=base.dtype)
    shards = [('weight', slice(0, 317), base[:, 512:1024], False),
              ('weight', slice(317, 640), base[:, :512].contiguous(), True),
              ('weight', slice(640, 643), base[:0, :512], True),
              ('bias', slice(None), base[0, :643], False)]
    expected = torch.cat([shards[0][2], shards[1][2], torch.zeros(9, 512, dtype=base.dtype)])
    torch.cuda.synchronize()
    pipeline = WeightPipeline(model, iter(shards), chunk_bytes=65536, native_library=str(library)).start()
    pipeline.start_transfer(0)
    pipeline.finish_transfer()
    assert pipeline.metrics['chunks'] == 11 and pipeline.metrics['host_staging_live_bytes'] == 0
    assert torch.equal(model.weight.cpu(), expected) and torch.equal(model.bias.cpu(), shards[-1][2])
    print('PASS: strided, contiguous, padded, empty and 1D weights, 11 chunks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('claim')
    parser.add_argument('library', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--child', action='store_true')
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '4,5,6,7'
    state = kv.verify_lease(args.claim, kv.GPUS)
    if args.child:
        check(args.library.resolve())
    else:
        assert not kv.gpu_processes(kv.GPUS)
        out = args.output
        out.mkdir()
        write(out/'allocation.json', state)
        cfg = read(kv.BASE/'load-config.json')
        stamp = identity(cfg, args.library.resolve())
        write(out/'start-identity.json', stamp)
        (out/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
        try:
            result = subprocess.check_output([sys.executable, '-B', *sys.argv, '--child'], text=True,
                                             timeout=90)
            (out/'probe.log').write_text(result)
            print(result)
        finally:
            after = identity(cfg, args.library.resolve())
            write(out/'end-identity.json', after)
            assert stamp == after and not kv.gpu_processes(kv.GPUS)
