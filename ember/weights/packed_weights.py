"""SAVE-side rank-local weight packing for the existing LOAD staging pipeline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


FORMAT = "ember-rank-weights-v1"


def _parameters(model):
    return {name: tensor for name, tensor in model.named_parameters()}


def _source(directory):
    directory = Path(directory)
    return {
        "config_sha256": hashlib.sha256((directory / "config.json").read_bytes()).hexdigest(),
        "shards": [[p.name, p.stat().st_size, p.stat().st_mtime_ns]
                   for p in sorted(directory.glob("*.safetensors"))],
    }


def write_rank_weights(archive, source, model, shards, rank, world_size):
    """Write after SAVE capture; publish the manifest only after all bytes exist."""
    import torch
    archive = Path(archive)
    params = _parameters(model)
    dtype = next(iter(params.values())).dtype
    if any(p.dtype != dtype for p in params.values()):
        raise ValueError("rank weight pack requires one parameter dtype")
    data = archive / "rank-weights.bin"
    temporary = archive / "rank-weights.bin.tmp"
    entries = []
    offset = 0
    with temporary.open("wb") as output:
        for name, rows, tensor, pad in shards:
            if tensor.dtype != dtype:
                raise ValueError(f"rank weight dtype mismatch: {name}")
            shape = list(tensor.shape)
            tensor.contiguous().view(torch.uint8).numpy().tofile(output)
            entries.append([name, [rows.start, rows.stop, rows.step], shape, offset,
                            tensor.numel(), bool(pad)])
            offset += tensor.numel()
    temporary.replace(data)
    manifest = {"format": FORMAT, "rank": rank, "world_size": world_size,
                "dtype": str(dtype), "elements": offset, "source": _source(source),
                "parameters": [[n, list(p.shape), str(p.dtype)] for n, p in params.items()],
                "entries": entries}
    temporary_manifest = archive / "rank-weights.json.tmp"
    temporary_manifest.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    temporary_manifest.replace(archive / "rank-weights.json")
    return {"elements": offset, "entries": len(entries), "bytes": data.stat().st_size}


def read_rank_weights(archive, source, model, rank, world_size):
    """Yield the original (name, rows, tensor, pad) contract from one mapped file."""
    import torch
    archive = Path(archive)
    record = json.loads((archive / "rank-weights.json").read_text(encoding="utf-8"))
    params = _parameters(model)
    dtype = next(iter(params.values())).dtype
    if (record["format"] != FORMAT or record["rank"] != rank
            or record["world_size"] != world_size or record["dtype"] != str(dtype)
            or record["source"] != _source(source)
            or record["parameters"] != [[n, list(p.shape), str(p.dtype)] for n, p in params.items()]):
        raise ValueError("rank weight pack differs from model or checkpoint")
    data = archive / "rank-weights.bin"
    if data.stat().st_size != record["elements"] * dtype.itemsize:
        raise ValueError("rank weight pack byte count differs")
    mapped = torch.from_file(str(data), size=record["elements"], dtype=dtype)
    for name, row, shape, offset, length, pad in record["entries"]:
        yield name, slice(*row), mapped[offset:offset + length].view(shape), pad
