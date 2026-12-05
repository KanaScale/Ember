"""Fresh processes for reference, native, SAVE and LOAD; no mixed identities."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", nargs="+", type=int, default=[2, 4])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, "-m", "experiments.native_tp_reference", "--model", args.model,
                    "--output", str(args.output / "reference.json")], check=True)
    records = []
    for world in args.worlds:
        archive = args.output / f"archive-tp{world}"
        for mode in ("native", "save", "load"):
            directory = args.output / f"tp{world}-{mode}"
            command = [sys.executable, "-m", "experiments.native_tp_validation", "--model", args.model,
                       "--mode", mode, "--tp", str(world), "--output", str(directory)]
            if mode != "native":
                command.extend(["--reference", str(args.output / f"tp{world}-native" / "summary.json")])
            if mode in ("save", "load"):
                command.extend(["--archive", str(archive)])
            started = time.perf_counter()
            subprocess.run(command, check=True, timeout=900)
            summary = json.loads((directory / "summary.json").read_text())
            hf_outputs = json.loads((args.output / "reference.json").read_text())["outputs"]
            records.append({"world_size": world, "mode": mode, "passed": summary["passed"],
                            "startup_seconds": summary["startup_seconds"],
                            "process_seconds": time.perf_counter() - started,
                            "generation_seconds": summary["generation_seconds"],
                            "outputs": summary["outputs"], "transformers_bitwise_equal": summary["outputs"] == hf_outputs,
                            "logits_checks": summary.get("logits_checks"),
                            "rank_final": summary["profile"]["execution"]["rank_final"]})
            (args.output / "suite.json").write_text(json.dumps(records, indent=2))
            print(f"TP{world} {mode} passed", flush=True)


if __name__ == "__main__":
    main()
