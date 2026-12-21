"""Linux worker supervision, primary-context overlap and controller handshake."""
import argparse
from multiprocessing.connection import Connection
import os
import traceback

from .config import ParallelConfig


def run(connection, rank, config, identity, rendezvous, early_cuda=None,
        group_plan=None, saved_attention=None, replica_group=None, lora=None, adapters=None, layer_plan=None):
    from .worker_runtime import WorkerRuntime
    runtime = WorkerRuntime(rank, config, identity, group_plan)
    runtime.layers = layer_plan[rank] if layer_plan else None
    runtime.run(connection, rendezvous, early_cuda, saved_attention, replica_group, lora, adapters)


def main(*, early_cuda=None):
    # Workers must not outlive a crashed/timed-out coordinator (Linux GPU host).
    import ctypes
    parent = int(os.environ["EMBER_TP_PARENT"])
    if os.name != "posix" or ctypes.CDLL(None).prctl(1, 15, 0, 0, 0) != 0:
        raise RuntimeError("Distributed workers require Linux parent-death supervision")
    if os.getppid() != parent:
        raise RuntimeError("coordinator exited before worker initialization")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--control-fd", type=int, required=True)
    args = parser.parse_args()
    if early_cuda is None and os.environ.get('EMBER_EARLY_CUDA_INIT', '1') == '1':
        from .initialization import start_primary
        early_cuda = start_primary(args.rank)
    connection = Connection(args.control_fd)
    connection.send({"rank": args.rank, "pid": os.getpid()})
    try:
        request = connection.recv()
        if request.get('op') == 'prepare':
            from .resident_worker import prepare
            request = prepare(connection, args.rank, request, early_cuda)
            if request is None:
                return
        run(connection, args.rank, ParallelConfig(**request["config"]), request["identity"],
            request["rendezvous"], early_cuda, request["group_plan"], request["saved_attention"],
            request["replica_group"], request.get("lora"), request.get("adapters"), request.get("layer_plan"))
    except BaseException:
        message = traceback.format_exc()
        try:
            connection.send({"error": message, "rank": args.rank})
        finally:
            print(message, flush=True)
        raise
    finally:
        connection.close()
        if early_cuda is not None:
            thread, state = early_cuda
            thread.join()
            if 'driver' in state:
                state['driver'].cuDevicePrimaryCtxRelease(state['device'])


if __name__ == "__main__":
    main()
