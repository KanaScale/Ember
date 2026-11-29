"""Prepare a fresh second-SAVE workspace for the qualified single-rank vLLM probe.

CPU only. Copies only the capacity seed, never graphs or kernels. Preparation
does not certify the seed's origin, runtime compatibility, or a completed SAVE.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tomllib


CONFIG_KEYS = {'mode', 'base_addr', 'region_size', 'workspace_root', 'scratch_space_size'}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_seed(seed: dict) -> None:
    if not isinstance(seed, dict):
        raise ValueError('warmup state must be an object')
    for key in ('num_gpu_blocks', 'gpu_total_memory', 'final_alloc_offset'):
        if type(seed.get(key)) is not int or seed[key] <= 0:
            raise ValueError(f'invalid warmup state: {key}')
    if type(seed.get('num_cpu_blocks')) is not int or seed['num_cpu_blocks'] < 0:
        raise ValueError('invalid warmup state: num_cpu_blocks')
    available = seed.get('available_gpu_memory')
    if (not isinstance(available, list) or len(available) != 1
            or type(available[0]) is not int or available[0] <= 0):
        raise ValueError('requires a single-rank positive available_gpu_memory seed')
    utilization = seed.get('gpu_memory_utilization')
    if type(utilization) not in (int, float) or not 0 < utilization <= 1:
        raise ValueError('invalid warmup state: gpu_memory_utilization')
    for key in ('vllm_version', 'cuda_version', 'gpu_name', 'timestamp'):
        if not isinstance(seed.get(key), str) or not seed[key].strip():
            raise ValueError(f'invalid warmup state: {key}')


def prepare(source_config: Path, destination: Path) -> dict:
    source_config = source_config.resolve(strict=True)
    config_bytes = source_config.read_bytes()
    config = tomllib.loads(config_bytes.decode('utf-8'))
    if set(config) != CONFIG_KEYS:
        raise ValueError('requires the qualified five-field probe config; review other settings explicitly')
    if config['mode'] != 'save':
        raise ValueError('source config must be SAVE')
    if type(config['base_addr']) is not int or config['base_addr'] <= 0:
        raise ValueError('base_addr must be positive')
    for key in ('region_size', 'scratch_space_size', 'workspace_root'):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f'invalid config: {key}')
    source_root = Path(config['workspace_root'])
    if not source_root.is_absolute():
        raise ValueError('source workspace_root must be absolute; run on the archive host')
    source_root = source_root.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f'destination must be new: {destination}')
    if destination.is_relative_to(source_root):
        raise ValueError('destination must be outside the source archive')
    seed_path = source_root / 'warmup_state.json'
    seed_bytes = seed_path.read_bytes()
    seed = json.loads(seed_bytes)
    validate_seed(seed)
    archive = destination / 'archive'
    configs = {}
    for mode in ('save', 'load'):
        updated = dict(config, mode=mode, workspace_root=str(archive))
        # This intentionally supports only the five scalar fields above.
        content = ''.join(f'{key} = {hex(value) if key == "base_addr" else json.dumps(value)}\n'
                          for key, value in updated.items())
        if tomllib.loads(content) != updated:
            raise ValueError('generated config failed round-trip validation')
        configs[mode] = content.encode('utf-8')
    provenance = dict(
        stage='prepared_for_save_pass_2', ready_for_load=False,
        prepared_at_utc=datetime.now(timezone.utc).isoformat(),
        source_config=str(source_config), source_config_sha256=sha256(config_bytes),
        source_warmup_state=str(seed_path), warmup_state_sha256=sha256(seed_bytes),
        source_warmup_state_metadata=seed, destination_archive=str(archive),
        generated_config_sha256={mode: sha256(data) for mode, data in configs.items()},
        scope='capacity-seed preparation only; not proof of runtime identity or completed SAVE',
        next_steps=['Verify runtime/model/launch settings against the source run before GPU allocation.',
                    'Run SAVE using save.toml; verify profiling was skipped and process succeeded.',
                    'Audit fresh rank archives before an independent LOAD and native-output check.'])
    # All input validation precedes writes. Refuse any existing destination,
    # including an empty directory; leave partial failures visible for review.
    destination.mkdir()
    archive.mkdir()
    (archive / 'warmup_state.json').write_bytes(seed_bytes)
    for mode, data in configs.items():
        (destination / f'{mode}.toml').write_bytes(data)
    (destination / 'preparation.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    return provenance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.source_config, args.output)
    print(json.dumps({key: report[key] for key in
                      ('stage', 'ready_for_load', 'destination_archive', 'warmup_state_sha256')}))
