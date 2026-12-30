"""Shared context policy for the paper traces and deployment preparation."""

import argparse
import hashlib
import json
from pathlib import Path

from datasets import CONFIG_PATH, ROOT

CONFIG = json.loads(CONFIG_PATH.read_bytes())
ENGINE = CONFIG["engine"]


def model_default(live=False):
    """Offline preparation uses the exact config file copied from the measured checkpoint."""
    path = Path(ENGINE["model_dir"]) / "config.json" if live else ROOT / ENGINE["model_config"]
    raw = path.read_bytes()
    if (
        ENGINE["context_policy"] != "model_default"
        or hashlib.sha256(raw).hexdigest() != ENGINE["model_config_sha256"]
    ):
        raise ValueError(f"Checkpoint identity changed, refreeze samples before use: {path}")
    model = json.loads(raw)
    return model["max_position_embeddings"]


def context_args(group, *, live=True):
    # Ember's parser uses a small test default. External engines infer the
    # length from the checkpoint. A LOAD must use the matching SAVE layout.
    if group not in CONFIG["candidates"]["deployment_ids_2_5"]:
        raise ValueError(group)
    length = model_default(live)
    return ["--max-context", str(length)] if group in ("A", "B") else []


def check_context(group, effective, *, live=True):
    expected = model_default(live)
    if group not in CONFIG["candidates"]["deployment_ids_2_5"] or effective != expected:
        raise ValueError(f"{group} context {effective} does not match checkpoint {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Check h20 checkpoint instead of frozen config")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "checkpoint_context": model_default(args.live),
                "context_args": {
                    group: context_args(group, live=args.live)
                    for group in CONFIG["candidates"]["deployment_ids_2_5"]
                },
            }
        )
    )
