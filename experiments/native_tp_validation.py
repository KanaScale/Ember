"""Run one engine mode; all measurements and results stay on the GPU host."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("eager", "native", "save", "load"), required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--archive")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--attention", default="flashinfer")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = ParallelConfig(args.model, world_size=args.tp, mode=args.mode, archive=args.archive,
                      max_batch=4, max_context=64, num_blocks=32, attention=args.attention)
    result = {"config": asdict(config), "passed": False}
    engine = None
    try:
        begin = time.perf_counter()
        engine = DistributedEngine(config, log_dir=args.output)
        result["startup_seconds"] = time.perf_counter() - begin
        result["identity"] = engine.identity
        if args.mode != "eager":
            result["logits_checks"] = engine.validate_graphs()
        cases = [["The capital of France is"], ["One plus one is", "The capital of France is"],
                 ["The capital of France is", "One plus one is", "Hello", "Write a short poem"],
                 ["Hello", "One plus one is", "The capital of France is"], ["The capital of France is"],
                 ["Read the following numbers carefully: one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen. The next number is"]]
        outputs = []
        begin = time.perf_counter()
        for prompts in cases:
            outputs.append([r["token_ids"] for r in engine.generate_many(prompts, 8)])
        result["generation_seconds"] = time.perf_counter() - begin
        result["outputs"] = outputs
        # Exercise genuine stop-on-EOS and subsequent page reuse with a controlled
        # EOS id chosen from the already verified first greedy token.
        original_eos = engine.tokenizer.eos_token_id
        engine.tokenizer.eos_token_id = outputs[0][0][0]
        stopped = engine.generate("The capital of France is", 8)["token_ids"]
        engine.tokenizer.eos_token_id = original_eos
        if stopped != outputs[0][0][:1]:
            raise AssertionError("EOS did not stop after the first generated token")
        result["eos_check"] = stopped
        if args.reference:
            expected = json.loads(args.reference.read_text())["outputs"]
            if outputs != expected:
                raise AssertionError("complete generated token sequences differ from reference")
        engine.close()
        result["profile"] = engine.profile_report()
        result["passed"] = True
    finally:
        if engine is not None:
            engine.close()
        (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
