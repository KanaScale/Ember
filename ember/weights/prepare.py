"""Offline safetensors conversion. Stream one source tensor at a time."""
import json
from pathlib import Path
import shutil


def sources(directory):
    from safetensors import safe_open
    files = {}
    for f in sorted(Path(directory).glob('*.safetensors')):
        with safe_open(f, framework='pt', device='cpu') as reader:
            for key in reader.keys():
                if key in files:
                    raise ValueError(f'duplicate tensor {key}')
                files[key] = f
    if not files:
        raise ValueError('no local safetensors checkpoint')
    return files


def read(files, name):
    from safetensors import safe_open
    with safe_open(files[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name)


class Writer:
    """Publish configuration last. Never modify or reuse a source directory."""
    def __init__(self, source, output, limit=512 << 20):
        self.root = Path(output)
        self.root.mkdir(parents=True, exist_ok=False)
        self.source = Path(source)
        self.limit = limit
        self.pending = {}
        self.index = {}
        self.size = self.total = self.number = 0

    def add(self, name, tensor):
        if name in self.index or name in self.pending:
            raise ValueError(f'duplicate output {name}')
        if self.pending and self.size + tensor.nbytes > self.limit:
            self.flush()
        self.pending[name] = tensor.contiguous()
        self.size += tensor.nbytes
        self.total += tensor.nbytes

    def flush(self):
        from safetensors.torch import save_file
        if self.pending:
            self.number += 1
            file = f'model-{self.number:05}.safetensors'
            save_file(self.pending, self.root / file, metadata={'format': 'pt'})
            self.index.update(dict.fromkeys(self.pending, file))
            self.pending.clear()
            self.size = 0

    def finish(self, config):
        self.flush()
        for f in self.source.iterdir():
            if f.is_file() and (f.name.startswith('tokenizer') or f.name in (
                    'merges.txt', 'vocab.json', 'vocab.txt', 'generation_config.json',
                    'special_tokens_map.json', 'added_tokens.json', 'chat_template.jinja')):
                shutil.copyfile(f, self.root / f.name)
        manifest = dict(metadata={'total_size': self.total}, weight_map=self.index)
        (self.root / 'model.safetensors.index.json').write_text(json.dumps(manifest, sort_keys=True))
        (self.root / 'config.json').write_text(json.dumps(config, sort_keys=True, indent=2))
        return dict(tensors=len(self.index), bytes=self.total, shards=self.number)
