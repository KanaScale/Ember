"""Compare the unmodified SGLang + Foundry engine with cumulative Ember startup changes."""
import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

from experiments import startup_fairness as bench

OUT = bench.RUNS / 'sglang-port-20261214'
INDEX = bench.TP4.parent / 'archive'
LIB = bench.RUNS / 'shared-ready-20261213/libember_transfer.so'
STAGES = ('original', 'parallel', 'indexed', 'pipeline', 'ember', 'bound', 'device')
PREFIX = Path('sglang/srt')
ENGINE = PREFIX / 'entrypoints/engine.py'
LOADER = PREFIX / 'model_loader/loader.py'
SCHEDULER = PREFIX / 'managers/scheduler.py'
PATCHES = {
    ENGINE: ('b5e035d66ddcfeec4e1d33156057fdf5f7455530a702becb4003dbed3af33349', [
        ('                        proc = mp.Process(target=target, args=args)\n',
         '                        from experiments.sglang_port_workers import dispatch\n'),
        ('                            proc.start()\n\n                    scheduler_procs.append(proc)',
         '                            proc = dispatch(target, args)\n\n                    scheduler_procs.append(proc)')]),
    LOADER: ('42ee6a2ea96a4172bf821d5f019d5510642380d7fd357a44a297d054f7e039f2', [
        ('''            self.load_weights_and_postprocess(
                model, self._get_all_weights(model_config, model), target_device
            )

        return model.eval()

    @staticmethod
    def load_weights_and_postprocess''',
         '''            from os import environ
            if environ['SG_PORT_STAGE'] in ('indexed', 'pipeline'):
                from experiments.sglang_port_workers import indexed_load
                indexed_load(self, model, model_config, target_device)
            else:
                self.load_weights_and_postprocess(
                    model, self._get_all_weights(model_config, model), target_device
                )

        return model.eval()

    @staticmethod
    def load_weights_and_postprocess''')]),
    SCHEDULER: ('6978fa257fd98a3291cc7861da7141a9dfd2cfb314776e007a44ef1d80bed2a7', [
        ('        self.init_tp_model_worker()\n        if get_model().is_startup_weight_load_overlap:',
         '''        self.init_tp_model_worker()
        from experiments.sglang_port_workers import mark, wait_weights
        mark('model')
        if get_model().is_startup_weight_load_overlap:'''),
        ('''        self.init_all_attention_backends()
        self.init_all_cuda_graphs()''',
         '''        self.init_all_attention_backends()
        mark('graphs')
        self.init_all_cuda_graphs()
        mark('restored')
        wait_weights('handover')''')]),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlay(source):
    # Private Python overlay for the three third-party call sites only.
    target = OUT / 'overlay'
    paths = set(PATCHES)
    parents = {d for p in paths for d in p.parents if d != Path('.')}
    target.mkdir(parents=True, exist_ok=True)
    for parent in sorted(parents, key=lambda x:len(x.parts)):
        dest = target / parent
        dest.mkdir(exist_ok=True)
        for p in (source / parent).iterdir():
            if p.name == '__pycache__' or p.relative_to(source) in (paths | parents):
                continue
            link = dest / p.name
            if not link.is_symlink():
                link.symlink_to(p)
            assert link.resolve() == p.resolve()
    for rel, (sha, changes) in PATCHES.items():
        path = source / rel
        if digest(path) != sha:
            raise ValueError(f'Unexpected upstream file {path}')
        data = path.read_text()
        for a,b in changes:
            if data.count(a) != 1:
                raise ValueError((rel,a))
            data = data.replace(a,b)
        compile(data, str(path), 'exec')
        dst = target / rel
        if not dst.exists():
            dst.write_text(data)
        assert not dst.is_symlink() and dst.read_text() == data
    return target


def index_files():
    manifest = bench.read(INDEX / 'complete.json')
    assert digest(INDEX / 'complete.json').startswith('eb71a008f4e4')
    paths = [INDEX / f'rank_{i}/weight-index.json' for i in range(4)]
    hashes = [digest(p) for p in paths]
    assert all(h in json.dumps(manifest) for h in hashes)
    return paths, hashes


@contextmanager
def configured(stage):
    from experiments import external_startup as ext
    initial, previous = bench.prepare, bench.OUT
    bench.OUT = OUT

    def prepare(folder, arm, claim):
        cmd, env, archive, files, expected, spec = initial(folder, arm, claim)
        if arm == 'E':
            return cmd, env, archive, files, expected, spec
        receipt = bench.read(folder / 'command.json')
        flags = receipt['env']
        lib = Path(cmd[0]).parents[1] / 'lib/python3.12/site-packages'
        foundry = lib / 'foundry'
        hook = (foundry / 'libcuda_hook.so').resolve()
        nvshmem = lib / 'nvidia/nvshmem/lib/libnvshmem_host.so.3'
        files += [Path(__file__).resolve(), Path(__file__).with_name('sglang_port_workers.py').resolve(),
                  hook, nvshmem, *sorted((foundry/'integration/sglang').glob('*.py'))]
        files += [ext.UP / p for p in PATCHES]
        if stage != 'original':
            src = overlay(ext.UP)
            files += [src / p for p in PATCHES]
            flags.update(PYTHONPATH=os.pathsep.join(map(str, (src, ext.UP, bench.ROOT))),
                         SG_PORT_STAGE=stage, SG_PORT_PRELOAD=f'{nvshmem}:{hook}', SG_PORT_RUN=str(folder))
            if stage in ('bound', 'device'):
                runtime = lib / 'nvidia/cu13/lib/libcudart.so.13'
                files.append(runtime)
                flags.update(SG_PORT_STAGE='indexed' if stage == 'bound' else 'pipeline',
                             SG_PORT_CUDART=str(runtime))
            if stage in ('indexed','pipeline','bound','device'):
                paths, hashes = index_files()
                files += [LIB, INDEX/'complete.json', *paths]
                flags.update(SG_PORT_INDEX=str(INDEX), SG_PORT_HASHES=json.dumps(hashes),
                             SG_PORT_LIB=str(LIB))
            cmd = [cmd[0], '-B', '-m', 'experiments.sglang_port', '--child', str(folder)]
            receipt['argv'] = cmd
            env.update(flags)
            bench.write(folder/'command.json', receipt)
        return cmd, env, archive, files, expected, spec

    bench.prepare = prepare
    try:
        yield
    finally:
        bench.prepare, bench.OUT = initial, previous


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('claim')
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('name')
    a = parser.parse_args()

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with configured(a.stage):
        bench.run(a.name, 'E' if a.stage=='ember' else 'C', a.claim)
    result = bench.read(OUT / a.name / 'summary.json')
    assert not result['mismatches'] and not result['text_misses']


if __name__ == '__main__':
    if sys.argv[1] == '--child':
        from experiments import sglang_port_workers as workers
        try:
            workers.start_workers()
            asyncio.run(bench.child(Path(sys.argv[2])))
        finally:
            workers.close_unused()
    else:
        run()
