"""Reserved two-GPU semantic-template proof; consumes/releases a dedicated claim.

Two fresh generations, three input rounds each. Every process reads the same
portable template, builds bindings from new allocations and new IPC handles,
and creates its own executable. No capture or per-rank graph archive is used.
This proves a controlled peer sum, not SGLang or Foundry model restoration.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
import traceback
import uuid

from ember.research.graph_template import DistributedGraphPlan, GraphTemplate, RankBinding, Resource, bind


def worker(rank, connection, template_path, binary, generation, generation_index):
    driver = executable = None
    try:
        from experiments.cuda_template_backend import Driver, Executable
        template = GraphTemplate.from_dict(json.loads(Path(template_path).read_text()))
        driver = Driver(rank)
        # Different allocation trajectories across ranks and generations.
        driver.allocate(4096 * (1 + rank + 2 * generation_index))
        inp, temporary, output = [driver.allocate(1024) for _ in range(3)]
        connection.send(dict(stage='export', handle=driver.export(inp)))
        handles = connection.recv()
        peers = [inp if i == rank else driver.open(handle) for i, handle in enumerate(handles)]
        resources = {f'peer.{i}': Resource(int(pointer), 1024, i, 'proof', generation)
                     for i, pointer in enumerate(peers)}
        resources.update(temporary=Resource(int(temporary), 1024, rank, 'proof', generation),
                         output=Resource(int(output), 1024, rank, 'proof', generation))
        binding = RankBinding(rank, 2, 'proof', generation, template.compatibility, resources,
                              {'scale': rank + 1}, {k.name: k.variants[rank] for k in template.kernels})
        bound = bind(template, binding)
        executable = Executable(driver, bound, binary)
        connection.send(dict(stage='ready', graph=bound, pid=os.getpid(),
                             addresses={key: value.address for key, value in resources.items()}))
        if connection.recv() != 'ready':
            raise RuntimeError('group was not ready')
        for iteration in range(3):
            values = [float(iteration * 16 + rank + i % 7) for i in range(256)]
            driver.write(inp, values)
            connection.send(dict(stage='input-ready'))
            if connection.recv() != 'execute':
                raise RuntimeError('peer inputs not ready')
            started = time.perf_counter()
            executable.launch()
            elapsed = time.perf_counter() - started
            actual = driver.read(output, 256)
            expected = [float((iteration * 32 + 1 + 2 * (i % 7)) * (rank + 1)) for i in range(256)]
            if actual != expected:
                raise RuntimeError('full output mismatch')
            connection.send(dict(stage='result', rank=rank, iteration=iteration, exact=True,
                                 output=actual, synchronized_replay_seconds=elapsed))
        # Do not free exported buffers while any peer can still execute.
        if connection.recv() != 'release':
            raise RuntimeError('group cleanup not acknowledged')
    except BaseException:
        connection.send(dict(stage='error', rank=rank, traceback=traceback.format_exc()))
        raise
    finally:
        if executable is not None:
            executable.close()
        if driver is not None:
            driver.close()
        connection.close()


def run_generation(template_path, binary, index, deadline):
    context = mp.get_context('spawn')
    generation = uuid.uuid4().hex
    processes, connections = [], []
    template = GraphTemplate.from_dict(json.loads(template_path.read_text()))

    def receive(connection, stage):
        if not connection.poll(max(0, deadline - time.monotonic())):
            raise TimeoutError(f'timed out waiting for {stage}')
        message = connection.recv()
        if message['stage'] != stage:
            raise RuntimeError(f'expected {stage}, received {message}')
        return message

    try:
        for rank in range(2):
            parent, child = context.Pipe()
            process = context.Process(target=worker, args=(rank, child, str(template_path), str(binary), generation, index))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        handles = [receive(c, 'export')['handle'] for c in connections]
        for c in connections:
            c.send(handles)
        ready = [receive(c, 'ready') for c in connections]
        DistributedGraphPlan(template, 'proof', generation).validate_ready([r['graph'] for r in ready])
        for c in connections:
            c.send('ready')
        results = []
        for _ in range(3):
            for c in connections:
                receive(c, 'input-ready')
            for c in connections:
                c.send('execute')
            results.extend(receive(c, 'result') for c in connections)
        for c in connections:
            c.send('release')
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
            if process.exitcode != 0:
                raise RuntimeError(f'worker did not exit successfully: {process.exitcode}')
        return dict(generation=generation, template_identity=template.identity,
                    ranks=[dict(rank=r['graph'].rank, pid=r['pid'], addresses=r['addresses']) for r in ready],
                    results=results, capture_calls=0, per_rank_graph_archives_read=0,
                    ipc_handles_exchanged=len(handles), all_passed=True)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(3)
            if process.is_alive():
                process.kill()
                process.join(3)
        for connection in connections:
            connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--gpus', nargs=2, required=True)
    parser.add_argument('--claim-id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be new')
    if len(set(args.gpus)) != 2:
        parser.error('requires two distinct GPUs')
    template = GraphTemplate.from_dict(json.loads(args.template.read_text()))
    binary_sha = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    if template.world_size != 2 or any(v.binary_sha256 != binary_sha for k in template.kernels for v in k.variants):
        parser.error('template/binary mismatch')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(args.gpus)
    from experiments.run_sglang_custom_ar_screen import allocation, wait_gpus_empty
    allocation(args.claim_id, args.gpus, 'claim')
    wait_gpus_empty(args.gpus)
    report = dict(scope='declared-ABI peer sum + rank-local scale, not SGLang/Foundry model LOAD or performance',
                  claim_id=args.claim_id, gpus=args.gpus, binary_sha256=binary_sha,
                  template_identity=template.identity, generations=[], all_passed=False)
    try:
        deadline = time.monotonic() + 90
        for index in range(2):
            report['generations'].append(run_generation(args.template, args.binary, index, deadline))
        report['all_passed'] = True
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        try:
            args.output.write_text(json.dumps(report, indent=2) + '\n')
        finally:
            wait_gpus_empty(args.gpus)
            released = subprocess.check_output(['scheduler', 'claim', 'release', args.claim_id], text=True)
            args.output.with_suffix('.release.json').write_text(released)
            print(json.dumps(dict(all_passed=report['all_passed'], generations=len(report['generations']))))


if __name__ == '__main__':
    main()
