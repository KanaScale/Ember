"""Spawn, supervise and drain a group of rank processes."""
import importlib.util
from multiprocessing import Pipe
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class WorkerGroup:
    """Lifecycle of a set of rank processes, independent of request scheduling."""

    def _spawn_workers(self, mode, width, timeout, *, module="ember.distributed.worker"):
        if os.name != "posix":
            raise RuntimeError("Distributed workers require Linux inherited control descriptors")
        rendezvous = "file://" + (Path(self._temporary.name) / "rendezvous").as_posix()
        env = os.environ.copy()
        env.update(EMBER_TP_PARENT=str(os.getpid()), PYTHONUNBUFFERED="1",
                   CUDA_VISIBLE_DEVICES=",".join(self.devices))
        env.setdefault("OMP_NUM_THREADS", "1")
        if mode in ("save", "load"):
            spec = importlib.util.find_spec("foundry")
            if spec is None or spec.origin is None:
                raise RuntimeError("Foundry is required for SAVE/LOAD")
            hook = Path(spec.origin).parent / "libcuda_hook.so"
            if not hook.is_file():
                raise RuntimeError("Foundry driver hook missing")
            env["LD_PRELOAD"] = str(hook) + (":" + env["LD_PRELOAD"] if env.get("LD_PRELOAD") else "")
            env["FOUNDRY_MODE"] = mode
        else:
            if "foundry" in env.get("LD_PRELOAD", "").lower():
                raise ValueError("native/eager coordinator must run without a Foundry preload")
            env.pop("FOUNDRY_MODE", None)
        if mode=='load' and getattr(getattr(self,'group_plan',None),'images',()):
            from ember.execution.startup import inherit_image_startup
            inherit_image_startup(self.config,self.group_plan,env,self.replica_group)
        if module=='ember.distributed.worker' and mode == 'load' and env.get('EMBER_NATIVE_LOAD') == '1':
            if not env.get('EMBER_WEIGHT_TRANSFER_LIBRARY') or env.get('EMBER_EARLY_CUDA_INIT', '1') != '1':
                raise ValueError('native LOAD requires the transfer library and early CUDA')
            module = "ember.distributed.bootstrap"
        masks = ()
        if (module == 'ember.distributed.bootstrap' and getattr(self, '_layers', None)
                and env.get('EMBER_LOAD_HOST_FAST') == '1' and self.config.worker_cpu_affinity):
            from .worker_affinity import startup_masks, host_topology
            masks = startup_masks(host_topology(),width,int(env.get('EMBER_WEIGHT_CPU_THREADS', '1')))
        from contextlib import nullcontext
        shared = nullcontext()
        if mode == 'load' and (path := env.get('EMBER_TP_READ_PLAN')):
            from ember.weights.tp_read import open_group
            if (not env.get('EMBER_WEIGHT_TRANSFER_LIBRARY') or self.replica_group is not None
                    or len(self.group_plan.weight_transfers) != width
                    or env.get('EMBER_WEIGHT_TRANSFER_PLAN') == '0'):
                raise ValueError('cooperative reads require a local TP group and planned transfer')
            shared = open_group(path, self.group_plan.weight_transfers)
        with shared as handle:
            shared_fds = ()
            if handle is not None:
                env['EMBER_TP_READ_FD'] = str(handle.fileno())
                shared_fds = (handle.fileno(),)
            for rank in range(width):
                if masks:
                    env['EMBER_RANK_START_CPUS'] = ','.join(map(str, masks[rank]))
                log = (self.log_dir / f"rank_{rank}.log").open("w", encoding="utf-8")
                self._logs.append(log)
                parent, child = Pipe(duplex=True)
                try:
                    process = subprocess.Popen([sys.executable, "-m", module, "--rank", str(rank),
                                                "--control-fd", str(child.fileno())],
                                               env=env, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True, pass_fds=(child.fileno(), *shared_fds))
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self._processes.append(process)
                self._connections.append(parent)
        # Private inherited descriptors identify the children; no TCP listener,
        # authentication handshake or accept backlog participates in startup.
        hellos = self._receive_all(timeout)
        if any(hello.get("pid") != process.pid for hello, process in zip(hellos, self._processes)):
            raise RuntimeError("invalid worker identity")
        return rendezvous

    def _send_all(self, command):
        for connection in self._connections:
            connection.send(command)

    def _receive_all(self, timeout):
        deadline = time.monotonic() + timeout
        responses = {}
        pending = {connection: rank for rank, connection in enumerate(self._connections)}
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Distributed group timed out; logs: {self.log_dir}")
            ready = wait(pending, timeout=min(remaining, 0.1))
            for connection in ready:
                rank = pending.pop(connection)
                reply = connection.recv()
                if reply.get("error"):
                    raise RuntimeError(f"Distributed rank {rank} failed:\n{reply['error']}")
                responses[rank] = reply
            if not ready:
                for rank in pending.values():
                    if self._processes[rank].poll() is not None:
                        raise RuntimeError(f"Distributed rank {rank} exited; see {self.log_dir / f'rank_{rank}.log'}")
        return [responses[r] for r in range(len(self._connections))]

    def _stop_workers(self):
        for process in self._processes:
            if process.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                except ProcessLookupError:
                    pass
        for process in self._processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait(timeout=5)
        for connection in self._connections:
            connection.close()
        for log in self._logs:
            log.close()
