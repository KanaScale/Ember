"""Check native, Foundry SAVE and independent LOAD on reserved TP2/TP4 GPUs."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

from run_sglang_custom_ar_screen import (
    allocation,
    assert_port_free,
    stop_server,
    wait_gpus_empty,
    wait_ready,
)


MODES = ("native-custom", "native-symm", "save", "load")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    lease_args = parser.add_mutually_exclusive_group(required=True)
    lease_args.add_argument("--reservation-id")
    lease_args.add_argument("--claim-id")
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sglang-commit", required=True)
    parser.add_argument('--source-manifest', type=Path,
                        help='exact hashes for a CPU-prepared direct-template candidate build')
    parser.add_argument('--single-load-budget', type=int,
                        help='bounded LOAD-only arm; reserve this many seconds plus 120s cleanup')
    parser.add_argument('--single-save-budget', type=int,
                        help='bounded SAVE-only arm; reserve this many seconds plus 120s cleanup')
    parser.add_argument("--port", type=int, default=31883)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--batch-diagnostic", action="store_true",
                        help="record pre-sample logits; diagnostic timings are not benchmarks")
    parser.add_argument("--controlled-suite", choices=("core", "boundary", "tp4-boundary"), nargs="?", const="core",
                        help="batched multi-prompt correctness with CPU-only shape tracing")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--existing-config", type=Path,
                        help="reuse a completed SAVE archive for LOAD-only repeats")
    parser.add_argument("--logprob-probe", action="store_true",
                        help="collect separate concurrent top-logprob diagnostics")
    parser.add_argument("--experimental-custom-ar", action="store_true",
                        help="probe Foundry Custom AR in an isolated patched environment")
    parser.add_argument('--tp4-pull-observe', action='store_true',
                        help='SAVE-only registration observation using a separate TP4 overlay')
    parser.add_argument('--tp4-pull-restore', action='store_true',
                        help='independent LOAD with checked registration from an observed SAVE')
    parser.add_argument("--smoke", action="store_true", help="one 16-token request at concurrency 1")
    parser.add_argument('--startup-probe', action='store_true',
                        help='100 ms health polling and first request before client warmup; process restart, not cold storage')
    args = parser.parse_args()
    if args.single_load_budget is not None and (args.modes != ['load'] or args.single_load_budget < 180):
        parser.error('single-load budget requires one LOAD arm and at least 180 seconds')
    if args.single_save_budget is not None and (args.modes != ['save'] or args.single_save_budget < 180
                                               or args.single_load_budget is not None):
        parser.error('single-save budget requires one SAVE arm and at least 180 seconds')
    single_arm_budget = args.single_load_budget or args.single_save_budget
    if len(args.gpus) not in (2, 4) or len(set(args.gpus)) != len(args.gpus):
        parser.error("choose two or four distinct allocated GPUs")
    if args.experimental_custom_ar and len(args.gpus) != 2:
        parser.error("experimental push integration remains TP2 only")
    if args.tp4_pull_observe and (len(args.gpus) != 4 or args.experimental_custom_ar
                                 or 'load' in args.modes or 'save' not in args.modes):
        parser.error('TP4 observation requires four GPUs, SAVE, no LOAD, and no TP2 probe')
    if args.tp4_pull_restore and (len(args.gpus) != 4 or args.experimental_custom_ar
                                 or args.tp4_pull_observe or 'save' in args.modes
                                 or 'load' not in args.modes or not args.existing_config):
        parser.error('TP4 restoration needs four GPUs, an observed archive, LOAD and no SAVE/other probe')
    if args.controlled_suite == 'tp4-boundary' and len(args.gpus) != 4:
        parser.error('TP4 boundary suite requires four allocated GPUs')
    if args.controlled_suite and (args.batch_diagnostic or args.smoke or args.logprob_probe):
        parser.error("controlled suite cannot be combined with other diagnostic workloads")
    if args.startup_probe and (not args.smoke or args.batch_diagnostic or args.tp4_pull_observe):
        parser.error('startup probe requires smoke without batch diagnostic or SAVE observation')
    if sys.platform != "linux" or args.runs < 1 or any(n < 1 for n in args.concurrency):
        parser.error("run on h20 Linux with a positive run count")
    if not (args.model / "model.safetensors.index.json").is_file():
        parser.error("model directory lacks model.safetensors.index.json")
    if "load" in args.modes and "save" not in args.modes and not args.existing_config:
        parser.error("load needs a save in the same run")
    if args.existing_config and "save" in args.modes:
        parser.error("cannot save into an existing archive")
    if ("load" in args.modes and "save" in args.modes
            and args.modes.index("load") < args.modes.index("save")):
        parser.error("save must precede load")
    # Resolve packages with the server's `python -m` search path (cwd first),
    # before touching scheduler state or starting any CUDA process.
    import tempfile
    probe_kind = ('tp4-pull' if args.tp4_pull_observe or args.tp4_pull_restore else
                  'push' if args.experimental_custom_ar else None)
    with tempfile.TemporaryDirectory(prefix='ember-source-preflight-') as temp:
        provenance_path = Path(temp) / 'source.json'
        command = [sys.executable, '-m', 'experiments.sglang_source_preflight',
                   '--sglang-commit', args.sglang_commit, '--output', str(provenance_path)]
        if probe_kind:
            command += ['--probe-kind', probe_kind]
        if args.source_manifest:
            command += ['--source-manifest', str(args.source_manifest)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=120,
                       env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
        provenance = json.loads(provenance_path.read_text())
    lease_id = args.reservation_id or args.claim_id
    lease_kind = "reservation" if args.reservation_id else "claim"
    lease = allocation(lease_id, args.gpus, lease_kind)
    end = datetime.fromisoformat(lease["end"])
    minimum_lease = single_arm_budget + 120 if single_arm_budget else 900
    if (end - datetime.now(end.tzinfo)).total_seconds() < minimum_lease:
        parser.error(f'less than {minimum_lease} seconds remain in reservation')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'source-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    if args.existing_config:
        config = args.existing_config.resolve()
        if not config.is_file():
            parser.error("existing Foundry config does not exist")
        with config.open("rb") as stream:
            archive = Path(tomllib.load(stream)["workspace_root"])
        if not archive.is_absolute():
            archive = config.parent / archive
        if not archive.is_dir():
            parser.error("existing Foundry archive does not exist")
    else:
        archive = args.output / "archive"
        config = args.output / "foundry.toml"
        config.write_text(
            'base_addr = 0x600000000000\nregion_size = "256GB"\n'
            f'workspace_root = "{archive.resolve()}"\n', encoding="utf-8"
        )
    url = f"http://127.0.0.1:{args.port}"
    suite = Path(__file__).with_name("sglang_samehost_throughput.py")
    if args.controlled_suite:
        suite = Path(__file__).with_name("sglang_controlled_suite.py")
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(args.gpus),
        "PYTHONUNBUFFERED": "1",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
        "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE": "0",
        "TORCHDYNAMO_DISABLE": "1",
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        "NVSHMEM_DISABLE_NCCL": "1",
        "NCCL_IB_DISABLE": "1",
        "NVSHMEM_REMOTE_TRANSPORT": "none",
        "PYTORCH_CUDA_ALLOC_CONF":
            "pinned_use_cuda_host_register:True,pinned_num_register_threads:8",
    })
    env.pop("EMBER_FOUNDRY_CUSTOM_AR_PROBE", None)
    env.pop('EMBER_FOUNDRY_TP4_PULL_OBSERVE', None)
    env.pop('EMBER_FOUNDRY_TP4_PULL_RESTORE', None)
    if args.experimental_custom_ar or args.tp4_pull_observe or args.tp4_pull_restore:
        env["EMBER_FOUNDRY_CUSTOM_AR_PROBE"] = "1"
    if args.tp4_pull_observe:
        env['EMBER_FOUNDRY_TP4_PULL_OBSERVE'] = '1'
    if args.tp4_pull_restore:
        env['EMBER_FOUNDRY_TP4_PULL_RESTORE'] = '1'
    env.pop("EMBER_BATCH_DIAGNOSTIC", None)
    if args.batch_diagnostic:
        env["EMBER_BATCH_DIAGNOSTIC"] = "1"
    if args.controlled_suite:
        env["EMBER_BATCH_DIAGNOSTIC"] = "shape"
    max_batch = max(32 if args.controlled_suite else 1, max(args.concurrency))
    if args.controlled_suite == 'tp4-boundary':
        max_batch = max(64, max_batch)
    base = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", str(args.model), "--tp-size", str(len(args.gpus)),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--dtype", "bfloat16", "--context-length", "256",
        "--max-running-requests", str(max_batch), "--mem-fraction-static", "0.6",
        "--disable-radix-cache", "--attention-backend", "flashinfer",
        "--cuda-graph-backend-decode", "full",
        "--cuda-graph-backend-prefill", "disabled",
        "--disable-cuda-graph-padding",
        "--cuda-graph-max-bs-decode", str(max_batch),
        "--cuda-graph-bs-decode", *map(str, range(1, max_batch + 1)),
        "--enforce-disable-flashinfer-allreduce-fusion",
    ]
    if args.controlled_suite:
        base.append("--enable-tokenizer-batch-encode")
    summary = {
        "reservation_id": lease_id,
        "allocation_kind": lease_kind,
        "gpu_ids": args.gpus,
        "tp_size": len(args.gpus),
        "concurrency": args.concurrency,
        "reservation_start": lease["start"],
        "reservation_end": lease["end"],
        "model": str(args.model.resolve()),
        "sglang_commit": args.sglang_commit,
        "actual_sglang_commit": provenance['actual_sglang_commit'],
        "source_provenance": str((args.output / 'source-provenance.json').resolve()),
        "sglang_version": importlib.metadata.version("sglang"),
        "foundry_core_version": importlib.metadata.version("foundry-core"),
        "python": sys.executable,
        "hostname": socket.gethostname(),
        "url": url,
        "config": str(config.resolve()),
        "archive": str(archive.resolve()),
        "experimental_custom_ar": args.experimental_custom_ar,
        'tp4_pull_observe': args.tp4_pull_observe,
        'tp4_pull_restore': args.tp4_pull_restore,
        "batch_diagnostic": args.batch_diagnostic,
        "controlled_suite": args.controlled_suite,
        'startup_probe': args.startup_probe,
        'ready_poll_seconds': 0.1 if args.startup_probe else 1,
        "timings_valid_for_performance": not (args.batch_diagnostic or args.controlled_suite
                                               or args.tp4_pull_observe or args.smoke),
        "server_env": {key: env[key] for key in (
            "CUDA_VISIBLE_DEVICES", "SGLANG_ENABLE_PCIE_IPC_ALLREDUCE",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION",
            "TORCHDYNAMO_DISABLE", "SGLANG_JIT_DEEPGEMM_PRECOMPILE",
            "NVSHMEM_DISABLE_NCCL", "NCCL_IB_DISABLE",
            "NVSHMEM_REMOTE_TRANSPORT", "PYTORCH_CUDA_ALLOC_CONF")},
        "arms": [],
    }
    if args.experimental_custom_ar or args.tp4_pull_observe or args.tp4_pull_restore:
        summary["server_env"]["EMBER_FOUNDRY_CUSTOM_AR_PROBE"] = "1"
    if args.tp4_pull_observe:
        summary['server_env']['EMBER_FOUNDRY_TP4_PULL_OBSERVE'] = '1'
    if args.tp4_pull_restore:
        summary['server_env']['EMBER_FOUNDRY_TP4_PULL_RESTORE'] = '1'
    if env.get('PYTHONPATH'):
        summary['server_env']['PYTHONPATH'] = env['PYTHONPATH']
    if args.batch_diagnostic:
        summary["server_env"]["EMBER_BATCH_DIAGNOSTIC"] = "1"
    if args.controlled_suite:
        summary["server_env"]["EMBER_BATCH_DIAGNOSTIC"] = "shape"
    reference: Path | None = None
    for index, mode in enumerate(args.modes):
        allocation(lease_id, args.gpus, lease_kind)
        remaining = (end - datetime.now(end.tzinfo)).total_seconds() - 120
        if remaining < (single_arm_budget or 300):
            raise TimeoutError("not enough reservation time for another arm")
        assert_port_free(args.port)
        arm_dir = args.output / f"arm{index}-{mode}"
        arm_dir.mkdir()
        use_custom = mode == "native-custom" or (
            (args.experimental_custom_ar or args.tp4_pull_observe or args.tp4_pull_restore)
            and mode in ("save", "load")
        )
        command = base + (
            [] if use_custom else
            ["--disable-custom-all-reduce", "--enable-torch-symm-mem"]
        )
        if mode in ("save", "load"):
            command.extend(["--cuda-graph-persistence", mode,
                            "--cuda-graph-persistence-config", str(config)])
        record = {"mode": mode, "command": command, "passed": False}
        summary["arms"].append(record)
        if mode in ("save", "load"):
            preflight = [sys.executable, "-P", "-m",
                         "foundry.integration.sglang.preflight",
                         "--toml", str(config), f"--{mode}"]
            with (arm_dir / "preflight.log").open("w", encoding="utf-8") as log:
                subprocess.run(preflight, check=True, stdout=log,
                               stderr=subprocess.STDOUT, env=env, timeout=120)
        started = time.monotonic()
        started_perf = time.perf_counter()
        # Preflight can consume time: re-read the lease boundary before spawning.
        remaining = (end - datetime.now(end.tzinfo)).total_seconds() - 120
        if remaining < 60:
            raise TimeoutError('lease nearly over after preflight')
        with (arm_dir / "server.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                      env=env, start_new_session=True)
            previous_alarm = None
            try:
                if single_arm_budget:
                    def expire_arm(signum, frame):
                        raise TimeoutError('bounded single arm deadline reached')
                    previous_alarm = signal.signal(signal.SIGALRM, expire_arm)
                    signal.setitimer(signal.ITIMER_REAL, min(single_arm_budget, remaining))
                wait_ready(url, server, time.monotonic() + min(single_arm_budget or 900, remaining), ready_path="/health",
                           poll_seconds=summary['ready_poll_seconds'])
                record["ready_seconds"] = time.monotonic() - started
                if args.startup_probe:
                    from sglang_samehost_throughput import generate
                    first = generate(url, 16)
                    record['process_to_first_token_seconds'] = (
                        first['_started'] - started_perf + first['ttft_seconds'])
                    record['process_to_first_completion_seconds'] = first['_ended'] - started_perf
                    record['first_request'] = {k: v for k, v in first.items() if not k.startswith('_')}
                remaining = (end - datetime.now(end.tzinfo)).total_seconds() - 120
                if single_arm_budget:
                    remaining = min(remaining, single_arm_budget - (time.monotonic() - started))
                if remaining < 60:
                    raise TimeoutError("reservation nearly over after startup")
                client = [sys.executable, str(suite), "--url", url,
                          "--expected-hostname", socket.gethostname(),
                          "--output", str(arm_dir / "measure"),
                          "--runs", str(args.runs)]
                if args.controlled_suite:
                    client.extend(["--suite", args.controlled_suite])
                if args.smoke:
                    client.extend(["--concurrency", "1", "--max-new-tokens", "16"])
                elif not args.controlled_suite:
                    client.extend(["--concurrency", *map(str, args.concurrency)])
                if reference and not args.controlled_suite:
                    client.extend(["--reference", str(reference)])
                record["client_command"] = client
                with (arm_dir / "client.log").open("w", encoding="utf-8") as log:
                    subprocess.run(client, check=True, stdout=log,
                                   stderr=subprocess.STDOUT, env=env,
                                   timeout=min(600, remaining))
                result = json.loads(
                    (arm_dir / "measure" / "summary.json").read_text(encoding="utf-8"))
                record["passed"] = bool(result["all_passed"])
                if not args.controlled_suite:
                    record["all_outputs_match_reference"] = bool(
                        result["all_outputs_match_reference"])
                    record["medians_by_concurrency"] = result["medians_by_concurrency"]
                if args.logprob_probe:
                    remaining = (end - datetime.now(end.tzinfo)).total_seconds() - 120
                    if remaining < 90:
                        raise TimeoutError("reservation nearly over before logprob probe")
                    probe = [sys.executable,
                             str(Path(__file__).with_name("sglang_logprob_probe.py")),
                             "--url", url, "--expected-hostname", socket.gethostname(),
                             "--output", str(arm_dir / "logprob_probe")]
                    record["logprob_probe_command"] = probe
                    with (arm_dir / "logprob_probe.log").open("w", encoding="utf-8") as log:
                        subprocess.run(probe, check=True, stdout=log,
                                       stderr=subprocess.STDOUT, env=env,
                                       timeout=min(600, remaining))
                    record["logprob_probe_passed"] = True
                if mode == "native-symm":
                    reference = arm_dir / "measure" / "summary.json"
                print(f"{mode}: measured", flush=True)
            finally:
                if previous_alarm is not None:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, previous_alarm)
                stop_server(server)
                wait_gpus_empty(args.gpus)
                server_log = (arm_dir / "server.log").read_text(encoding="utf-8",
                                                             errors="replace")
                record["foundry_active"] = (
                    f"[Foundry] cuda graph persistence active:" in server_log
                    and f"mode={mode}" in server_log
                ) if mode in ("save", "load") else None
                record["foundry_fallback"] = (
                    "cuda-graph persistence disabled, continuing natively" in server_log
                ) if mode in ("save", "load") else None
                (args.output / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                print(f"{mode}: stopped, GPUs empty", flush=True)
        if mode in ("save", "load") and (
            not record["foundry_active"] or record["foundry_fallback"]
        ):
            raise RuntimeError(f"{mode}: Foundry not confirmed active")
        if (args.batch_diagnostic or args.controlled_suite) and "[Ember batch diagnostic] " not in server_log:
            raise RuntimeError(f"{mode}: requested batch diagnostic hook is missing")
        if args.tp4_pull_observe and mode == 'save' and '[Ember TP4 observation] ' not in server_log:
            raise RuntimeError('TP4 observation overlay was not active')
        if args.tp4_pull_restore and mode == 'load' and '[Ember TP4 LOAD guard] ' not in server_log:
            raise RuntimeError('TP4 LOAD guard was not active')
    summary["all_passed"] = all(arm["passed"] for arm in summary["arms"])
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": summary["all_passed"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
