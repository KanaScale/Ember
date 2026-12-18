"""h20. Compare one graph SAVE, matching LOAD and C64 per deployment."""
import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

from experiments import startup_fairness as fair
from experiments.startup_fairness import RUNS, ROOT, clock, read, write

OUT = RUNS / 'features-20261216'
PREV = RUNS / 'native-bootstrap-20261215/N_cold2'
GPUS = list(map(int,os.environ.get('EMBER_EXPERIMENT_GPUS','4,5,6,7').split(',')))
if GPUS not in ([0,1,2,3],[4,5,6,7]):
    raise ValueError('expected a local TP4 group')
PRECISION = RUNS / 'precision-20261216'
FORMATS = ('int8', 'fp8', 'awq', 'gptq')
MODELS = (*FORMATS, 'llava')


def probe(folder):
    from ember.distributed.engine import DistributedEngine
    from ember.distributed.config import ParallelConfig
    config = ParallelConfig(**read(folder/'config.json'))
    engine = DistributedEngine(config)
    try:
        engine.tokenizer.eos_token_id = None
        ready = clock()
        checks = engine.validate_graphs()
        assert len(checks) == 4 and all(len(r['graphs']) == 10 for r in checks)
        first = engine.generate(read(folder/'prompts.json')[0], 32)
        write(folder/'checks.json', checks)
        write(folder/'first.json', first)
        vision = []
        if engine._vision:
            for color in ('red', 'blue', 'red'):
                start = clock()
                reply = engine.generate_images('Describe the image. <image>\nThe image shows', [
                    (OUT / (color + '.png')).read_bytes()], 16)
                vision.append(dict(color=color, tokens=reply['token_ids'], seconds=(clock()-start)/1e9))
                write(folder/'vision.json', vision)
            assert vision[0]['tokens'] == vision[2]['tokens'] != vision[1]['tokens']
        write(folder/'marks.json', dict(ready=ready))
    finally:
        engine.close()
        write(folder/'engine.json', engine.execution_stats())
    if folder.name.startswith(('fp8-p22','int8-p20i')) and config.mode=='load':
        from experiments.latent_checks import compare
        write(folder/'latent.json',compare('cuda'))
    if config.w8a8 and config.mode=='save':
        from experiments.native_dot import check
        check(folder)
        if config.attention_windows:
            from experiments.window_checks import compare
            compare(folder)


def prepare(folder, profile, action, version):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import _model_identity
    receipt = read(PREV/'command.json')
    cfg = read(PREV/'config.json')
    env = receipt['env']
    source = PRECISION if profile in MODELS else OUT
    model = Path(cfg['model']) if profile in ('dense','native','lora') else source/profile
    scored = version.startswith(('p17','p18','p19'))
    if profile=='native' and (scored or version.startswith(('p15','p16'))) and not version.endswith('plain'):
        if action=='save':
            base = RUNS/'resident-20261215/S3'
            cfg = read(base/'config.json')
            if scored:
                cfg['score_graph'] = True
            else:
                from ember.weights.graph_lora import prepare_layout
                if version.startswith('p16'):
                    from experiments.lora_scale import ADAPTERS
                else:
                    from experiments.service_extensions import ADAPTERS
                cfg['lora_graph'] = prepare_layout(model,ADAPTERS)
            env = read(base/'command.json')['env']
            env.update(CUDA_VISIBLE_DEVICES='4,5,6,7',EMBER_EXPERIMENT_GPUS='4,5,6,7')
        archive = 'p17'+version[3] if scored else version[:4]
        cfg['archive'] = str(RUNS/'service-20261217'/('archive-'+archive))
    if profile=='native' and version.startswith('p19aextmixedpersist'):
        cfg['archive'] = str(RUNS/'service-20261217/archive-verifytail')
        cfg['verification_shapes'] = [[8,2]]
    if profile == 'native' and version.startswith('p19aextlayout'):
        cfg['archive'] = str(source / ('archive-'+version))
        if 'alias' in version:
            from ember.models.adapter import register_model
            from ember.distributed.config import MODEL_REGISTRY
            alias = 'audit_qwen'
            register_model(alias, 'ember.models.adapter:Qwen3TPAdapter', revision='1', startup_like='qwen3')
            cfg['adapter_spec'] = MODEL_REGISTRY[alias]
            path = source / ('model-'+version)
            if action == 'save':
                path.mkdir()
                for file in model.iterdir():
                    if file.name != 'config.json':
                        (path/file.name).symlink_to(file.resolve())
                write(path/'config.json',dict(read(model/'config.json'),model_type=alias))
            model = path
            cfg['model'] = str(model)
    if profile not in ('native','lora'):
        cfg.update(archive=str(source/f'archive-{profile}-{version}'), model=str(model))
        for key in ('EMBER_EXECUTION_IMAGE','EMBER_NATIVE_LOAD','EMBER_RESIDENT_WEIGHTS',
                    'EMBER_IMAGE_STARTUP'):
            env.pop(key, None)
        if action == 'save':
            cfg['mode'] = 'save'
            cfg.pop('load_device_memory_budget_mib')
            env.update(EMBER_WEIGHT_INDEX='1')
            for key in ('EMBER_WEIGHT_TRANSFER_LIBRARY','EMBER_WEIGHT_RESTORE','EMBER_WEIGHT_TRANSFER_PLAN',
                        'EMBER_EARLY_MODEL_META','EMBER_WEIGHT_ON_STORAGE','EMBER_WEIGHT_TRANSFER_OVERLAP'):
                env.pop(key,None)
    if profile in ('int8','fp8') and version.startswith(('p20','p21','p22')):
        if version.startswith('p22'):
            cfg['archive'] = str(source/f'archive-{profile}-p20kv')
        elif version=='p20base':
            cfg['archive'] = str(source/f'archive-{profile}-p')
        elif action=='save':
            cfg['w8a8'] = True
            if version.startswith(('p20kv','p21','p22')):
                cfg['kv_dtype'] = 'fp8'
            if version.startswith('p21'):
                cfg['attention_windows'] = [0,1024]*(read(model/'config.json')['num_hidden_layers']//2)
    if profile=='fp8' and version.startswith('p21reclaim') and action=='save':
        cfg['reclaim_windows'] = True
    if profile == 'llava':
        # Llama's FP32 residual and lack of QK norm rule out the Qwen3 fusions.
        cfg.update(decode_reduce_norm=False, prefill_qkv_fusion=False, prefill_kv_only=False,
                   shared_blas_workspace=False)
        for key in ('EMBER_PREFILL_AOT','EMBER_FLASHINFER_AOT','EMBER_EXACT_CUTE_NORM',
                    'EMBER_WEIGHT_RESTORE'):
            env.pop(key, None)
    if profile=='mla':
        from experiments.mla_validation import configure, MODEL
        model = MODEL
        configure(folder,cfg,env,version,action)
    assert cfg['mode'] == ('save' if action == 'save' else 'load')
    if action not in ('bench','images','images16'):
        env['EMBER_IMPORT_AUDIT'] = '1'
    _model_identity(ParallelConfig(**cfg))
    cmd = [receipt['argv'][0], '-B', '-m', 'experiments.feature_validation',
           '--bench' if action == 'bench' else '--probe', str(folder)]
    if profile=='mla' and version.startswith('p32host') and action=='bench':
        cmd = [cmd[0],'-B','-m','experiments.kv_service',str(folder),version,action]
    elif profile=='mla' and version.startswith(('p33','p34','p35')):
        cmd = [cmd[0],'-B','-m','experiments.kv_service',str(folder),version,action]
    elif profile=='mla' and action=='service':
        cmd = [cmd[0],'-B','-m','experiments.kv_service',str(folder),version]
    elif profile=='mla' and action!='bench':
        cmd = [cmd[0],'-B','-m','experiments.mla_validation',str(folder)]
    if profile == 'lora':
        assert action == 'bench'
        cmd[4] = '--lora'
    if profile == 'native' and action == 'load':
        cmd = [cmd[0], '-B', '-m', 'experiments.feature_device_checks', str(folder)]
    if action == 'service' and profile!='mla':
        if version.startswith(('p13','p14')):
            cfg.update(max_inflight_requests=8,max_inflight_tokens=4096)
        cmd = [cmd[0], '-B', '-m', 'experiments.service_stages', str(folder), version]
    if (scored or version.startswith(('p15','p16'))) and action in ('service','save'):
        module = 'experiments.lora_scale' if version.startswith('p16') else 'experiments.lora_graph'
        if scored:
            module = 'experiments.scored_service'
        cmd = [cmd[0], '-B', '-m', module, str(folder), version]
        if action=='service':
            cfg.update(max_inflight_requests=8,max_inflight_tokens=4096)
    if action == 'quality':
        cmd = [cmd[0], '-B', '-m', 'experiments.precision_checks', str(folder)]
    if profile == 'llava':
        assert action in ('save', 'load', 'images', 'images16')
        if action == 'images16':
            env['EMBER_VISION_THREADS'] = '16'
        cmd = [cmd[0], '-B', '-m', 'experiments.vision_checks',
               'images' if action == 'images16' else action, str(folder)]
    if profile=='native' and version.startswith('p19aext') and action=='service':
        cmd = [cmd[0], '-B', '-m', 'experiments.extension_speculative', str(folder)]
        if version.startswith('p19aextmeter'):
            cmd[3]='experiments.extension_http_metrics'
        if version.startswith('p19aextmixed'):
            cfg['mixed_speculation']=not version.endswith('off')
            if 'look' in version:
                cfg['mixed_lookahead']=True
            cmd[3]='experiments.extension_mixed'
    devices = ','.join(map(str,GPUS))
    env.update(CUDA_VISIBLE_DEVICES=devices, EMBER_EXPERIMENT_GPUS=devices)
    write(folder/'spec.json', dict(arm='E', model=str(model), concurrency=4 if profile=='llava' else 64))
    write(folder/'config.json', cfg)
    if profile!='mla':
        write(folder/'prompts.json', read(PREV/'prompts.json'))
    write(folder/'command.json', dict(argv=cmd,env=env,cpu=sorted(os.sched_getaffinity(0))))
    child = {k:v for k,v in os.environ.items() if not k.startswith(('EMBER_', 'FOUNDRY_'))
             and k not in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYTHONPATH', 'TRITON_INTERPRET')}
    child.update(env)
    return model, Path(cfg['archive']), cmd, child


def run(lease, profile, action, version, tag):
    from experiments.external_startup import kv, init, MemorySampler
    import mmap
    assert profile in ('dense','q4','q4v','native','lora','mla', *MODELS)
    assert action in ('save', 'load', 'bench', 'quality', 'images', 'images16', 'service')
    assert Path.cwd() == ROOT and Path(tag).name == tag and set(os.sched_getaffinity(0)) == set(range(90,180) if GPUS[0] else range(90))
    root = PRECISION if profile in MODELS or action == 'quality' else OUT
    if profile == 'native' and version.startswith('p'):
        root = RUNS / 'service-20261217'
    if profile=='mla':
        root = RUNS/'mla-20261217'
    folder = root/tag
    folder.mkdir()
    model, archive, cmd, env = prepare(folder, profile, action, version)
    assert archive.is_dir() != (action == 'save')
    def stamp():
        files = [Path(__file__), Path(fair.__file__), ROOT/'experiments/feature_fixture.py',
                 Path(env['EMBER_BLAS_WORKSPACE_LIBRARY']), model/'config.json',model/'tokenizer.json',
                 folder/'config.json', folder/'command.json',folder/'prompts.json']
        if profile=='mla' and version.startswith(('p31','p32','p33','p34','p35')):
            files.extend([ROOT/'experiments/kv_service.py',ROOT/'tests/test_kv_service.py'])
        if profile=='mla':
            files.extend([ROOT/'experiments/mla_validation.py',ROOT/'tests/test_minicpm3.py',
                          model/'tokenizer_config.json',model/'generation_config.json',
                          root/'source.sha256',root/'model.sha256',RUNS/'service-20261217/claim-next.py'])
        else:
            files.append(model/'model.safetensors.index.json')
        if 'EMBER_WEIGHT_TRANSFER_LIBRARY' in env:
            files.append(Path(env['EMBER_WEIGHT_TRANSFER_LIBRARY']))
        if profile == 'lora' or (profile == 'native' and action == 'load'):
            files.extend([ROOT/'experiments/feature_device_checks.py', OUT/'lora/plan.json',
                          OUT/'lora/factors.safetensors'])
        if root.name == 'service-20261217':
            files.extend([ROOT/'experiments/service_stages.py', ROOT/'tests/test_service_stages.py',
                          ROOT/'pyproject.toml',root/'claim.py'])
            if version.startswith('p1'):
                files.extend([ROOT/'tests/test_request_control.py',root/'claim-next.py'])
            if int(version[1:].rstrip('abcdefghijklmnopqrstuvwxyz')) >= 12:
                files.extend([ROOT/'experiments/service_extensions.py', ROOT/'tests/test_service_extensions.py'])
        if version.startswith(('p25','p26','p27','p28')):
            files.append(ROOT/'tests/test_mla_startup.py')
        if version.startswith(('p29','p30')):
            files.extend([ROOT/'tests/test_latent.py',ROOT/'tests/test_split_kv.py'])
        if version.startswith(('p26','p27','p28','p29','p30')):
            files.append(ROOT/'tests/test_portable_startup.py')
        if version.startswith(('p22','p20i')):
            files.extend([ROOT/'experiments/latent_checks.py',ROOT/'tests/test_latent.py'])
        if version.startswith(('p21','p22')):
            files.extend([ROOT/'experiments/window_checks.py',ROOT/'tests/test_attention_groups.py'])
            if version.startswith('p21reclaim'):
                files.extend([ROOT/'tests/test_window_reclaim.py',ROOT/'experiments/window_replay.py'])
        if version.startswith(('p17','p18','p19')):
            files.extend([ROOT/'experiments/scored_service.py',ROOT/'tests/test_scored_decode.py'])
        if version.startswith('p16'):
            from experiments.lora_scale import ADAPTERS
            files.extend([ROOT/'experiments/lora_scale.py',ROOT/'tests/test_lora_graph.py'])
            files.extend(d/n for d in ADAPTERS.values() for n in ('plan.json','factors.safetensors'))
        if version.startswith('p15'):
            files.extend([ROOT/'experiments/lora_graph.py',ROOT/'tests/test_lora_graph.py'])
        if (action=='service' and version.startswith('p14')) or version.startswith('p15'):
            from experiments.service_extensions import ADAPTERS
            files.extend(d/n for d in ADAPTERS.values() for n in ('plan.json','factors.safetensors'))
        if action == 'service' and version.startswith('p7'):
            from experiments.service_stages import DRAFT
            files.extend([DRAFT/'tokenizer.json',DRAFT/'config.json',DRAFT/'model.safetensors.index.json'])
            write(folder/'draft.json',{p.name:p.resolve().name for p in DRAFT.glob('*.safetensors')})
        if profile == 'llava':
            files.extend([PRECISION/'llava.sha256', ROOT/'experiments/vision_checks.py',
                          *sorted((model/'vision').glob('*')), *sorted((PRECISION/'pictures').glob('*.png'))])
        if version.startswith(('p20','p21','p22')):
            files.extend([ROOT/'experiments/native_dot.py',ROOT/'tests/test_precision_plan.py'])
        if profile in FORMATS:
            files.extend([PRECISION/(profile+'.sha256'), ROOT/'experiments/precision_fixture.py'])
        if action == 'quality':
            files.append(ROOT/'experiments/precision_checks.py')
        if profile.startswith('q4'):
            files.append(OUT/'q4.sha256')
        if profile == 'q4v':
            files.extend([*sorted((model/'vision').glob('*')), OUT/'red.png',OUT/'blue.png'])
        for d in (ROOT/'ember',kv.RUNTIME/'foundry'):
            files.extend(f for f in d.rglob('*') if f.suffix in ('.py','.so'))
        return dict(commit=kv.git('rev-parse','HEAD').strip(), status=kv.git('status','--short'),
                    sha256={str(f):kv.digest(f) for f in files},
                    shards={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in model.glob('*.safetensors')},
                    archive=init.inventory(archive) if archive.is_dir() else None)
    write(folder/'allocation.json',kv.verify_lease(lease,GPUS))
    assert not kv.gpu_processes(GPUS)
    before=stamp()
    write(folder/'before.json',before)
    (folder/'changes.patch').write_text(kv.git('diff','--binary','HEAD'))
    dep='import importlib.metadata as m,json;print(json.dumps({d.name:d.version for d in m.distributions()}))'
    write(folder/'versions.json',json.loads(sp.check_output([cmd[0],'-B','-c',dep],env=env)))
    for f in sorted(model.glob('*.safetensors')):
        with f.open('rb') as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as pages:
            pages[::mmap.PAGESIZE]
    shards = sorted(model.glob('*.safetensors'))
    raw = sp.check_output(['fincore','-b','-n','-r','-o','RES,SIZE',*shards], text=True)
    values = [tuple(map(int,r.split())) for r in raw.splitlines()]
    page = os.sysconf('SC_PAGE_SIZE')
    assert len(values) == len(shards) and values and all(a==(b+page-1)//page*page for a,b in values)
    write(folder/'cache.json', dict(files=len(values), resident=sum(a for a,b in values),
                                    size=sum(b for a,b in values), all_resident=True))
    kv.verify_lease(lease,GPUS)
    assert not kv.gpu_processes(GPUS)
    sampler=MemorySampler(GPUS)
    sampler.start()
    p=None
    try:
        with (folder/'server.log').open('w') as log:
            start=clock()
            p=sp.Popen(cmd,env=env,start_new_session=True,stdout=log,stderr=log)
            write(folder/'clock.json',dict(start=start,pid=p.pid))
            code=p.wait(timeout=680)
            end=clock()
    finally:
        if p and p.poll() is None:
            kv.stop_server(p,GPUS)
        sampler.stop(folder/'memory.jsonl')
        remaining=kv.gpu_processes(GPUS)
        write(folder/'cleanup.json',dict(remaining=remaining,errors=sampler.errors))
        after=stamp()
        write(folder/'after.json',after)
        if action == 'save':
            before['archive']=after['archive']
        assert before==after and not remaining and not sampler.errors
    if code:
        raise RuntimeError((folder/'server.log').read_text(errors='replace')[-1500:])
    def peak(a,b):
        return max(d['used_bytes'] for r in sampler.rows if a<=r['perf_ns']<=b
                   for d in r['devices'].values())/2**20
    stats=read(folder/'engine.json')
    ready=read(folder/'marks.json')['ready']
    if action != 'save':
        assert all(not r['cuda_capture_calls'] for r in stats['rank_final'])
    r=dict(ready=(ready-start)/1e9,wall=(end-start)/1e9,peak_mib=peak(start,end),
           groups=(stats['memory_budget'] or {}).get('kv_group_limit'),preemptions=stats['kv_preemptions'])
    if action == 'bench':
        rows=read(folder/'events.json')
        r.update(fair.summarize(rows,start,ready,64))
        r.update(startup_mib=peak(start,ready),request_mib=peak(r['begin'],r['end']))
        if profile!='mla':
            base=read(PREV/'events.json')
            r['agree_bf16']=sum(a['token_ids']==b['token_ids'] for a,b in zip(rows,base,strict=True))
        if profile in ('dense','native'):
            assert r['agree_bf16']==133
        elif profile == 'lora':
            assert rows[0]['token_ids'] == read(OUT/'native-extra-d/tokens.json')[1]
            assert stats['lora'] is not None
        else:
            original = 'p20kv' if version.startswith('p22') else 'p' if version=='p20base' else version
            if profile=='mla':
                original = archive.name.removeprefix('archive-')
            assert rows[0]['token_ids']==read(root/f'{profile}-{original}-save/first.json')['token_ids']
        if profile=='q4v':
            other=read(OUT/f'q4-{version}-bench/events.json')
            r['agree_q4']=sum(a['token_ids']==b['token_ids'] for a,b in zip(rows,other,strict=True))
    elif action == 'load' and profile != 'native':
        original = 'p20kv' if version.startswith('p22') else version
        if profile=='mla':
            original = archive.name.removeprefix('archive-')
        saved=root/f'{profile}-{original}-save'
        assert read(folder/'checks.json')==read(saved/'checks.json')
        if profile=='mla':
            assert read(folder/'retrieval.json')==read(saved/'retrieval.json')
            assert read(folder/'numeric.json')['top1']==read(saved/'numeric.json')['top1']
        if profile != 'llava':
            assert read(folder/'first.json')['token_ids']==read(saved/'first.json')['token_ids']
        if profile in ('q4v','llava'):
            assert [t['tokens'] for t in read(folder/'vision.json')]==[t['tokens'] for t in read(saved/'vision.json')]
    elif action in ('images', 'images16'):
        r.update(read(folder/'vision-steady.json'))
        r.update(startup_mib=peak(start,ready), request_mib=peak(ready,end))
    elif action == 'quality':
        rows = read(folder/'answers.json')
        r.update(questions=len(rows), correct=sum(x['correct'] for x in rows))
    if action == 'service':
        service=read(folder/'service.json')
        assert service['verified']
        if version.startswith('p19aextmixedpersisttraffic'):
            assert all(x['prefill_graphs']['verification_replays']['8x2']==service['total_hits']
                       for x in stats['rank_final'])
            for key,case in service['cases'].items():
                rows=read(folder/(key+'.json'))[1:]
                case['request_mib']=peak(rows[0]['start'],rows[-1]['end'])
            write(folder/'traffic-summary.json',service['cases'])
        elif version.startswith('p19aextmixed'):
            rows=service['runs']
            r.update(steady=service['steady'],overall=service['overall'],first_ms=service['first'],
                     gap_ms=service['gap'],request_mib=peak(rows[0]['start'],rows[-1]['end']))
    write(folder/'summary.json',r)
    print(tag, {k:round(v,3) for k,v in r.items() if isinstance(v,(int,float)) and abs(v)<10**9},flush=True)


if __name__=='__main__':
    def stop(*args):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    if sys.argv[1]=='--probe':
        probe(Path(sys.argv[2]))
    elif sys.argv[1]=='--lora':
        class Adapter:
            def load(self, cfg):
                from ember.distributed.engine import DistributedEngine
                self.engine = DistributedEngine(cfg, lora=OUT/'lora')
                return self.engine

            def unload(self):
                self.engine.close()

        asyncio.run(fair.child(Path(sys.argv[2]), runtime=Adapter()))
    elif sys.argv[1]=='--bench':
        asyncio.run(fair.child(Path(sys.argv[2])))
    else:
        run(*sys.argv[1:])
