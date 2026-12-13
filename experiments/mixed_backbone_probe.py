"""Cold C64, one baseline and one exact mixed-backbone shape. Run on h20."""
import argparse
import os
from pathlib import Path
import signal

from experiments import kv_fixed_ablation as kv
from benchmarks.core import read, write, digest


def distribution(folder):
    data = read(folder/'evidence/final.json')['execution']
    ranks = data['rank_final']
    first = ranks[0]
    for r in ranks:
        assert r['mixed_shapes'] == first['mixed_shapes']
        assert r['prefill_graphs'] == first['prefill_graphs']
        assert r['capture_calls'] == r['cuda_capture_calls'] == 0
    shapes = first['mixed_shapes']
    assert sum(v[0] for v in shapes.values()) == first['mixed_forward_batches']
    assert sum(v[1] for v in shapes.values()) == first['mixed_forward_decode_rows']
    order = sorted(shapes, key=lambda k: (-shapes[k][0], k))
    report = {k:first[k] for k in ('mixed_forward_batches','mixed_forward_decode_rows',
              'prefill_batch_calls','prefill_tokens','prefill_graphs','graph_replay_buckets')}
    report.update(top=order[0], fields=['calls','decode_rows','sample_rows'],
                  shapes={k:shapes[k] for k in order})
    write(folder/'shapes.json', report)
    print('MIXED',report['mixed_forward_batches'],list(report['shapes'].items())[:10],flush=True)
    print('GRAPHS', report['prefill_graphs'],flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['base','candidate'])
    parser.add_argument('--allocation-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    assert kv.ROOT == Path('/home/kanascale/Ember') and out.parent == kv.RUNS
    if args.stage == 'base':
        out.mkdir()
    def stop(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGALRM,signal.SIGHUP):
        signal.signal(sig,stop)
    os.environ.update(kv.FLAGS)
    cfg = read(kv.BASE/'load-config.json')
    if args.stage == 'candidate':
        kv.ARCHIVE = out/'archive-v2'
        cfg.update(archive=str(kv.ARCHIVE), mixed_backbone=read(out/'base/shapes.json')['top'])
    dest = out/args.stage
    before = kv.identity(Path(cfg['model']))
    driver = Path(__file__)
    write(out/f'{args.stage}-source.json', dict(status=before['status'],commit=before['commit'],
        driver=digest(driver), archive=digest(kv.ARCHIVE/'complete.json')))
    (out/f'{args.stage}.patch').write_text(kv.git('diff','HEAD','--binary'))
    (out/f'{args.stage}-driver.txt').write_bytes(driver.read_bytes())
    write(out/f'{args.stage}-identity.json',before)
    result = kv.unit(dest,args.allocation_id,193,cfg,before)
    assert not result['historical_mismatches']
    assert driver.read_bytes() == (out/f'{args.stage}-driver.txt').read_bytes()
    info = distribution(dest)
    if args.stage == 'candidate':
        assert read(out/'base/outputs.json') == read(dest/'outputs.json')
        assert info['prefill_graphs']['mixed_replays'] <= info['shapes'].get(cfg['mixed_backbone'],[0])[0]
        write(out/'comparison.json',{name:read(out/name/'result.json') for name in ('base','candidate')})


if __name__ == '__main__':
    main()
