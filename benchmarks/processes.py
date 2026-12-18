"""Source identity, launch environment and owned-process cleanup for GPU benchmarks."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen


def gpu_processes(gpus):
    output = subprocess.check_output([
        'nvidia-smi', '--id=' + ','.join(map(str, gpus)),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    return [int(x.strip()) for x in output.splitlines() if x.strip()]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def identity(cfg):
    roots = {
        'sglang': Path(cfg['sglang_source']),
        'foundry_original': Path(cfg['foundry_runtime']) / 'foundry',
        'ember': Path(cfg['ember_source']) / 'ember',
        'ember_runtime': Path(cfg['ember_runtime']) / 'foundry',
    }
    result = {}
    for name, root in roots.items():
        if not root.is_dir():
            raise FileNotFoundError(root)
        files = [p for p in root.rglob('*') if p.is_file() and p.suffix in ('.py', '.so', '.cuh')]
        hashes = [(p.relative_to(root).as_posix(), file_sha256(p)) for p in sorted(files)]
        result[name] = {'root': str(root.resolve()), 'files': len(hashes),
                        'sha256': hashlib.sha256(json.dumps(hashes).encode()).hexdigest()}
    for name in ('config.json', 'model.safetensors.index.json'):
        path = Path(cfg['model']) / name
        if path.exists():
            result[name] = file_sha256(path)
    result['model'] = str(Path(cfg['model']).resolve())
    for name in ('sglang_python', 'sglang_foundry_python', 'ember_python'):
        if not Path(cfg[name]).is_file():
            raise FileNotFoundError(cfg[name])
    result['python'] = {name: str(Path(cfg[name]).resolve()) for name in
                        ('sglang_python', 'sglang_foundry_python', 'ember_python')}
    return result


def environment(cfg, arm):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('EMBER_', 'FOUNDRY_', 'SGLANG_'))
           and k not in ('PYTHONPATH', 'LD_PRELOAD')}
    env.update(CUDA_VISIBLE_DEVICES=','.join(map(str, cfg['gpus'])),
               OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               NVIDIA_TF32_OVERRIDE='0')
    if arm == 'ember':
        env['PYTHONPATH'] = f"{cfg['ember_source']}:{cfg['ember_runtime']}"
        env.update(FOUNDRY_KERNEL_ATTR_COPY='1', FOUNDRY_KERNEL_ATTR_VERIFY='0',
                   FOUNDRY_EXEC_POOL_PREWARM_MEMORY='0')
        if cfg.get('ember_blas_workspace_library'):
            env['EMBER_BLAS_WORKSPACE_LIBRARY'] = cfg['ember_blas_workspace_library']
    else:
        env['PYTHONPATH'] = cfg['sglang_source'] + (
            ':' + cfg['foundry_runtime'] if arm == 'sglang_foundry' else '')
        env.update(SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION='0',
                   SGLANG_ENABLE_PCIE_IPC_ALLREDUCE='0', TORCHDYNAMO_DISABLE='1',
                   SGLANG_JIT_DEEPGEMM_PRECOMPILE='0', NVSHMEM_DISABLE_NCCL='1',
                   NCCL_IB_DISABLE='1', NVSHMEM_REMOTE_TRANSPORT='none')
    if cfg.get('ld_library_path'):
        env['LD_LIBRARY_PATH'] = cfg['ld_library_path'] + ':' + env.get('LD_LIBRARY_PATH', '')
    return env


def sglang_command(cfg, arm, mode):
    root = Path(cfg['output'])
    python = cfg['sglang_python'] if arm == 'sglang_plain' else cfg['sglang_foundry_python']
    args = [python, '-m', 'sglang.launch_server', '--model-path', cfg['model'],
            '--tp-size', '4', '--host', '127.0.0.1', '--port', str(cfg['port']),
            '--dtype', 'bfloat16', '--context-length', '4096',
            '--max-running-requests', '64', '--max-total-tokens', '262144',
            '--mem-fraction-static', '0.6', '--page-size', '16',
            '--chunked-prefill-size', '128', '--attention-backend', 'flashinfer',
            '--cuda-graph-backend-decode', 'full',
            '--cuda-graph-backend-prefill', 'disabled',
            '--cuda-graph-max-bs-decode', '64', '--cuda-graph-bs-decode',
            '1', '2', '4', '8', '16', '32', '64',
            '--disable-custom-all-reduce', '--enable-torch-symm-mem',
            '--enforce-disable-flashinfer-allreduce-fusion',
            '--stream-interval', '1', '--random-seed', '0']
    if arm == 'sglang_foundry':
        args += ['--cuda-graph-persistence', mode,
                 '--cuda-graph-persistence-config', str(root / 'foundry.toml')]
    return args


def wait_ready(process, url, arm, timeout=360):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'server exited before Ready: {process.returncode}')
        try:
            with urlopen(url + '/health', timeout=1) as response:
                if response.status == 200 and (arm != 'ember' or
                                               json.load(response).get('status') == 'ready'):
                    return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.1)
    raise TimeoutError('server did not become Ready')


def is_task_process(pid, root_pid, known):
    if pid in known:
        return True
    current = pid
    for _ in range(20):
        if current == root_pid:
            known.add(pid)
            return True
        try:
            status = Path(f'/proc/{current}/status').read_text()
            current = int(next(line.split()[1] for line in status.splitlines()
                               if line.startswith('PPid:')))
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            return False
        if current <= 1:
            return False
    return False


def own_gpu_processes(process, gpus, known):
    return [pid for pid in gpu_processes(gpus)
            if is_task_process(pid, process.pid, known)]


def stop_server(process, gpus, known=None):
    known = set() if known is None else known
    own_gpu_processes(process, gpus, known)
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        remaining = own_gpu_processes(process, gpus, known)
        if not remaining:
            return
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(0.5)
    raise RuntimeError('GPU processes remain after stopping this arm')
