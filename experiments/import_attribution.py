"""Run each arm from h20 with J pointing at a new results directory. No installed package edits."""
import os
from pathlib import Path
import signal
import sys

from experiments import startup_fairness as fair
from experiments import sglang_import_plan as plan
from experiments import sglang_port as port
from experiments.cross_engine import run, root, stop
from experiments.startup_fairness import read, write

PROBE = Path(__file__).with_name('import_observer').resolve() / 'sitecustomize.py'
EMBER = fair.RUNS/'service-20261217/native-p19aextcross-bench'


def operators(build=False):
    from experiments import sglang_import_stages as stage
    stage.ROOT = root/'plans'
    stage.PROFILES['p2'] = ('ops','catalog')
    layer = stage.ROOT/'p2/overlay'
    if build:
        stage.build('p2')
        # Drop the v6 module inventory calls so both arms use the exact same
        # dispatch and scheduler code including the lightweight probe.
        path = layer.parent/'manifest.json'
        manifest = read(path)
        for rel in (port.ENGINE,port.SCHEDULER):
            f = layer/rel
            assert not f.is_symlink() and port.digest(f)==manifest['sha256'][str(f)]
            f.write_text(stage.apply_port(rel))
            manifest['sha256'][str(f)] = port.digest(f)
        write(path,manifest)
    return layer,stage.validate('p2')


def measure(name, arm, lease):
    def traced(folder, label, claim):
        cmd, env, arch, files, refs, spec = initial(folder, label, claim)
        receipt = read(folder/'command.json')
        if arm == 'ember':
            # Retain the P73 engine, launch module, runtime, archive and all cumulative flags.
            receipt = read(EMBER/'command.json')
            cmd = [*receipt['argv'][:-1], str(folder)]
            receipt['argv'] = cmd
            cfg = read(EMBER/'config.json')
            write(folder/'config.json',cfg)
            arch = Path(cfg['archive'])
            files.extend([Path(receipt['env']['EMBER_WEIGHT_TRANSFER_LIBRARY']),
                          Path(__file__).with_name('feature_validation.py')])
            for key in list(env):
                if key.startswith(('EMBER_', 'FOUNDRY_')) or key in ('PYTHONPATH','LD_LIBRARY_PATH'):
                    env.pop(key)
        assert read(folder/'prompts.json') == read(EMBER/'prompts.json')
        flags = receipt['env']
        if arm in ('p0','p2'):
            files.extend(plan.validate())
            layer = plan.PLAN
            if arm=='p2':
                layer, extra = operators()
                files.extend(extra)
                for rel in (port.ENGINE,port.SCHEDULER,port.LOADER):
                    assert port.digest(root/'overlay'/rel) == port.digest(layer/rel)
            flags.update(SGLANG_EXTERNAL_MODEL_PACKAGE=plan.PKG,
                         PYTHONPATH=str(layer)+os.pathsep+flags['PYTHONPATH'])
        flags.update(EMBER_ATTRIBUTION_DIR=str(folder),
                     PYTHONPATH=str(PROBE.parent)+os.pathsep+flags['PYTHONPATH'])
        env.update(flags)
        receipt['cpu'] = sorted(os.sched_getaffinity(0))
        assert receipt['cpu'] == list(range(90,180))
        write(folder/'command.json',receipt)
        files.extend([PROBE,Path(__file__)])
        return cmd, env, arch, files, refs, spec

    port.OUT = root
    stage = {'p0':'device','p2':'device','ember':'original'}.get(arm,arm)
    with port.configured(stage):
        initial = fair.prepare
        fair.prepare = traced
        fair.run(name, 'E' if arm=='ember' else 'C', lease)
        folder = root/name
        reports = [read(f) for f in folder.glob('imports-*.json')]
        ranks = sorted(m[2] for r in reports for m in r['marks'] if m[1]=='receipt')
        assert ranks == list(range(4)), ranks
        result = read(folder/'summary.json')
        assert not result['mismatches'] and not result['text_misses']


if __name__ == '__main__':
    signal.signal(signal.SIGHUP,stop)
    signal.signal(signal.SIGTERM,stop)
    root.mkdir(exist_ok=True)
    for arg in sys.argv[1:]:
        arm = arg.split('-')[0]
        if arm == 'build':
            operators(build=True)
            continue
        assert arm in ('original','parallel','device','p0','p2','ember')
        run(arm,arg,measure)
