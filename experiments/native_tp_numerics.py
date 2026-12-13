"""Teacher-forced independent numerical audit; preserves full logits evidence."""
import argparse
import json
from pathlib import Path
import torch

from ember.distributed.config import ParallelConfig
from ember.distributed.engine import DistributedEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reference = torch.load(args.reference, weights_only=True)
    actuals, rows = [], []
    engine = None
    try:
        if args.tp > 1:
            engine = DistributedEngine(ParallelConfig(args.model, world_size=args.tp, mode="native",
                max_batch=4, max_context=64, num_blocks=32, dtype=args.dtype,
                attention="torch" if args.dtype == "float32" else "flashinfer"), log_dir=args.output)
        else:
            from ember.models.qwen3 import load_qwen3
            from ember.cache.kv_cache import CacheGeometry, PagedKVStore
            model = load_qwen3(args.model)
            c = model.config
            kv = PagedKVStore(CacheGeometry(c.num_hidden_layers, 32, 16, c.num_key_value_heads, c.head_dim),
                              device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            for item in reference:
                if engine:
                    replies = engine.teacher_logits(item["tokens"])
                    actual = torch.tensor(replies[0]["logits"])
                    if any(r["logits"] != replies[0]["logits"] for r in replies):
                        raise AssertionError("rank logits differ")
                else:
                    kv.key.zero_(); kv.value.zero_()
                    for pos, token in enumerate(item["tokens"]):
                        actual = model(torch.tensor([token], device="cuda"), torch.tensor([pos], device="cuda"),
                            torch.tensor([16+pos], device="cuda"),
                            torch.arange(16,17+pos,device="cuda").unsqueeze(0),
                            torch.tensor([pos+1],device="cuda"),kv)[0]
                    actual = actual.float().cpu()
                expected = item["logits"]
                diff = actual - expected
                nrmse = float(diff.square().mean().sqrt() / expected.square().mean().sqrt().clamp_min(1e-6))
                maxabs = float(diff.abs().max())
                top = expected.topk(2)
                rows.append({"length": len(item["tokens"]), "normalized_rmse": nrmse,
                             "max_absolute_error": maxabs, "reference_argmax": int(expected.argmax()),
                             "actual_argmax": int(actual.argmax()), "reference_top2_margin": float(top.values[0]-top.values[1])})
                actuals.append(actual)
        torch.save(actuals, args.output / "actual-logits.pt")
        (args.output / "numerics.json").write_text(json.dumps(rows, indent=2))
        # Numerical gate fixed before the audit; strict SAVE/LOAD token equality
        # remains a separate mandatory gate, never replaced by this tolerance.
        relative, absolute = (0.0001, 0.002) if args.dtype == "float32" else (0.01, 0.5)
        if any(row["normalized_rmse"] > relative or row["max_absolute_error"] > absolute for row in rows):
            raise AssertionError("independent BF16 numerical budget exceeded")
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    main()
