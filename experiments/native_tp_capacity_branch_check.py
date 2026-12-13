"""Inspect only the first differing token under each actual KV capacity."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--variant', choices=('baseline', 'candidate'), required=True)
    args = parser.parse_args()
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    reference = json.loads((args.root/f'validation/{args.variant}-load/summary.json').read_text())
    output = args.root/'branch-full-audit'/args.variant
    output.mkdir(parents=True, exist_ok=False)
    options = {'auto_kv_capacity': True} if args.variant == 'candidate' else {}
    engine = DistributedEngine(ParallelConfig('/home/kanascale/models/Qwen3-32B', world_size=4,
        mode='load', archive=str(args.root/f'archive-{args.variant}'), max_batch=64,
        max_context=64, num_blocks=40, decode_fastpath=True, **options), log_dir=output/'workers')
    try:
        result = engine._diagnostic('prefill_numerics', tokens=[reference['prompt_tokens']]*16,
            forced={'targets': reference['tokens'], 'capture_step': 25},
            dump=str(output/'branch.pt'))
        (output/'summary.json').write_text(json.dumps(result, indent=2))
    finally:
        engine.close()


if __name__ == '__main__':
    main()
