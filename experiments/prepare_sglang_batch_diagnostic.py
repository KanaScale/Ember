"""Apply/remove a hash-checked diagnostic hook in the pinned experiment checkout."""
import argparse
import hashlib
from pathlib import Path


SOURCE_SHA256 = "1b10ff72b6f24d0abc3055e9ebd16cad5b605f472af274b57dc70bb84714e76b"
ANCHOR = "            capture_pre_sample_logits(batch, forward_batch, logits_output)"
INSERT = ("            from experiments.sglang_batch_diagnostic import record_batch\n"
          "            record_batch(batch, forward_batch, logits_output,\n"
          "                         can_run_cuda_graph, get_parallel().tp_rank)\n\n")


def patch(path, restore=False, *, source_sha256=SOURCE_SHA256):
    raw = path.read_bytes()
    backup = path.with_suffix(".py.ember-batch-original")
    original = backup.read_bytes() if restore else raw
    if hashlib.sha256(original).hexdigest() != source_sha256:
        raise ValueError("unexpected SGLang source; refusing to patch")
    source = original.decode()
    if source.count(ANCHOR) != 1:
        raise ValueError("diagnostic anchor is not unique")
    changed = source.replace(ANCHOR, INSERT + ANCHOR).encode()
    compile(changed, str(path), "exec")
    if restore:
        if raw != changed:
            raise ValueError("patched source has other changes; refusing restore")
        path.write_bytes(original)
        backup.unlink()
    else:
        if backup.exists():
            raise FileExistsError(backup)
        backup.write_bytes(raw)
        path.write_bytes(changed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--restore", action="store_true")
    args = p.parse_args()
    patch(args.worker, args.restore)
