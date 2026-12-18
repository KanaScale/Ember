"""Reserved input rows are external graph resources, never output vocabulary."""
import torch
from torch.nn import functional as F

from .dense import CheckpointEmbedding
from .tp_fastpath import VocabEmbedding


class _Input:
    def forward(self, ids):
        text = super().forward(ids.clamp_max(self.base - 1))
        rows = (ids - self.base).clamp_min(0)
        return torch.where((ids >= self.base).unsqueeze(-1), F.embedding(rows, self.visual), text)


class VisualEmbedding(_Input, CheckpointEmbedding):
    pass


class ShardedVisualEmbedding(_Input, VocabEmbedding):
    pass


def install(model, slots):
    emb = model.model.embed_tokens
    # Retain weight names, tied storage and TP collectives. The added buffer is
    # included by ExecutionPlan's normal model-buffer registration.
    emb.__class__ = ShardedVisualEmbedding if isinstance(emb, VocabEmbedding) else VisualEmbedding
    emb.base = model.config.vocab_size
    emb.register_buffer('visual', emb.weight.new_empty(slots, model.config.hidden_size),
                        persistent=False)


def stage(model, features, offset=0):
    table = model.model.embed_tokens.visual
    rows = torch.frombuffer(bytearray(features), dtype=torch.float32).view(-1, table.shape[1])
    if offset < 0 or not 0 < len(rows) <= len(table) - offset:
        raise ValueError('image rows exceed the prepared capacity')
    table[offset:offset + len(rows)].copy_(rows)
    if table.is_cuda:
        torch.cuda.current_stream(table.device).synchronize()
    return len(rows)
