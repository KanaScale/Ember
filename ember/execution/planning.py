"""Immutable, per-replica graph decisions. No CUDA imports in the coordinator."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os

from ember.distributed.layout import GroupLayout
from ember.execution.startup import StartupArtifacts
from ember.execution.capabilities import reduction_backend


@dataclass(frozen=True)
class ExpertOptions:
    vocab_shard: bool
    residual_fusion: bool
    small_decode: bool
    input_staging: bool

    @classmethod
    def resolve(cls, local, fused, saved=None):
        def option(key, allowed, field):
            key = 'EMBER_EP_' + key
            if saved is not None and key not in os.environ:
                return getattr(saved, field)
            return allowed and os.environ.get(key) == '1'
        return cls(option('VOCAB_SHARD', local, 'vocab_shard'),
                   option('EXECUTION_FUSION', local and fused, 'residual_fusion'),
                   option('SMALL_EXPERTS', local and fused, 'small_decode'),
                   option('INPUT_STAGING', local, 'input_staging'))


@dataclass(frozen=True)
class CommunicationPlan:
    algorithm: str
    bucket: int
    rows: int
    gather_rows: int
    gather_elements: int
    fastpath: bool
    ep_one_shot: bool
    pack_gather: bool
    push_reduce: bool
    borrow_reduce_output: bool
    prefill_borrow_reduce_output: bool

    @classmethod
    def resolve(cls, config, layout):
        bucket = 1 << (layout.max_batch - 1).bit_length()
        fast = config.decode_fastpath
        return cls(config.capabilities.reduction, bucket, max(bucket, config.prefill_capacity),
                   layout.relay_capacity if layout.private_rows else 0,
                   bucket * layout.width * 4 if fast else 0,
                   fast, config.ep_one_shot, config.pack_tp_buffers, config.decode_fusion,
                   config.borrow_reduce_output,
                   fast and config.capabilities.reduction == 'multimem' and config.dtype == 'bfloat16' and not config.decode_fusion)

    def bind(self, group, hidden_size, dtype, topology=None):
        import torch
        from ember.distributed.collective import Collective
        return Collective(group, self.rows * hidden_size, dtype, topology=topology,
            algorithm=self.algorithm, fastpath=self.fastpath, ep_one_shot=self.ep_one_shot,
            pack_gather=self.pack_gather, push_reduce=self.push_reduce,
            borrow_reduce_output=self.borrow_reduce_output,
            prefill_borrow_reduce_output=self.prefill_borrow_reduce_output,
            gather_capacity=self.gather_rows * hidden_size or self.gather_elements,
            gather_dtype=torch.float32 if self.fastpath else dtype)


def _digest(identity, payload):
    data = json.dumps([identity, payload], sort_keys=True, separators=(',', ':'))
    return sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class GroupPlan:
    layout: GroupLayout
    communication: CommunicationPlan
    experts: ExpertOptions
    startup: StartupArtifacts
    weight_indices: tuple = ()
    weight_transfers: tuple = ()
    images: tuple = ()

    @classmethod
    def resolve(cls, config, model_type, *, model=None):
        layout = GroupLayout.resolve(config, model_type)
        return cls(layout, CommunicationPlan.resolve(config, layout),
                   ExpertOptions.resolve(config.ep_attention_dp, config.ep_fused_moe),
                   StartupArtifacts.resolve(config, model=model))

    @property
    def input_staging(self):
        return self.communication.fastpath or self.experts.input_staging

    def archive(self, identity, attention, ranks=()):
        group = asdict(self)
        group['weight_indices'] = list(self.weight_indices)
        if self.startup.weight_index:
            indices = [rank['stages']['weight_index'] for rank in sorted(ranks, key=lambda x: x['rank'])]
            group['weight_indices'] = [index['sha256'] for index in indices]
            group['weight_transfers'] = [index.get('transfer', {}).get('sha256') for index in indices]
            if len(group['weight_indices']) != self.layout.width:
                raise ValueError('missing rank weight index')
        if not any(group['weight_transfers']):
            del group['weight_transfers']
        images = [r['stages'].get('execution_image', {}).get('sha256')
                  for r in sorted(ranks, key=lambda r: r['rank']) if 'stages' in r]
        if any(images):
            if len(images) != self.layout.width or not all(images) or not all(group.get('weight_transfers', ())):
                raise ValueError('incomplete execution image')
            group['images'] = images
        else:
            del group['images']
        payload = dict(version=3, group=group, attention=attention)
        return dict(payload=payload, sha256=_digest(identity, payload))

    @classmethod
    def restore(cls, config, identity, record):
        # validate_archive already checked the complete model and static config.
        # A v2 archive predating group plans has neither a plan nor rank profiles.
        if 'execution_plan' not in record and all('attention_profile' not in rank for rank in record['ranks']):
            plan = cls.resolve(config, identity['model']['model_type'])
            if plan.startup.weight_index or plan.startup.moe_aot:
                raise ValueError('weight index and MoE AOT require a new SAVE')
            return plan, None
        envelope = record.get('execution_plan') or {}
        payload = envelope.get('payload') or {}
        if payload.get('version') not in (2, 3) or _digest(identity, payload) != envelope.get('sha256'):
            raise ValueError('Invalid execution plan version or checksum')
        group = payload['group']
        plan = cls(GroupLayout(**group['layout']), CommunicationPlan(**group['communication']),
                   ExpertOptions(**group['experts']),
                   StartupArtifacts(**group['startup']) if payload['version'] == 3
                   else StartupArtifacts.resolve(config), tuple(group.get('weight_indices', ())),
                   tuple(group.get('weight_transfers', ())), tuple(group.get('images', ())))
        if plan.images and (len(plan.images) != plan.layout.width or not all(plan.images)
                            or not plan.weight_transfers or not all(plan.weight_transfers)):
            raise ValueError('incomplete execution image')
        if plan.weight_transfers and len(plan.weight_transfers) != plan.layout.width:
            raise ValueError('weight transfer plan count differs from group width')
        if plan.startup.weight_index and len(plan.weight_indices) != plan.layout.width:
            raise ValueError('weight index requires a new SAVE')
        if plan.startup.moe_aot and payload['version'] == 2:
            raise ValueError('MoE AOT requires a new SAVE')
        if ExpertOptions.resolve(config.ep_attention_dp, config.ep_fused_moe, plan.experts) != plan.experts:
            raise ValueError('EP operator selection differs from SAVE')
        if agreed_attention(record['ranks']) != payload['attention']:
            raise ValueError('Saved attention profile differs from rank manifests')
        return plan, payload['attention']


def agreed_attention(ranks):
    profiles = {rank.get('attention_profile') for rank in ranks}
    if len(profiles) != 1 or None in profiles:
        raise ValueError('Attention profiles must agree across ranks')
    return profiles.pop()
