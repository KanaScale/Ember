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
    logical_partitions: int = 0

    @classmethod
    def resolve(cls, local, fused, saved=None, *, layout=None, model=None):
        def option(key, allowed, field):
            key = 'EMBER_EP_' + key
            if saved is not None and key not in os.environ:
                return getattr(saved, field)
            return allowed and os.environ.get(key) == '1'
        # Preserve the reference TP arithmetic when experts are split further.
        logical = (layout.attention_tp if layout and 1 < layout.attention_tp < layout.expert_parallel
                   and ((model or {}).get('ember_experts') or {}).get('format')=='int8' else 0)
        return cls(option('VOCAB_SHARD', local, 'vocab_shard'),
                   option('EXECUTION_FUSION', local and fused, 'residual_fusion'),
                   option('SMALL_EXPERTS', local and fused, 'small_decode'),
                   option('INPUT_STAGING', local, 'input_staging'),logical)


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

    def bind(self, group, hidden_size, dtype, topology=None, *, layout=None, route_slots=0):
        import torch
        from ember.distributed.collective import Collective
        if layout and 1 < layout.attention_tp < layout.width:
            from ember.distributed.attention_groups import GroupedCollective
            return GroupedCollective(group,self.rows*hidden_size,dtype,topology=topology,
                tp=layout.attention_tp,gather_capacity=self.gather_rows*hidden_size,route_slots=route_slots)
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
    expert_slots: tuple = ()

    @classmethod
    def resolve(cls, config, model_type, *, model=None):
        layout = GroupLayout.resolve(config, model_type)
        slots = ()
        if layout.ffn=='expert' and (path:=os.getenv('EMBER_EXPERIMENTAL_EXPERT_PROFILE')) and config.mode=='save':
            from .expert_placement import prepare
            slots = prepare(path,model,layout.width)
        comm = CommunicationPlan.resolve(config,layout)
        if slots:
            if 1 < layout.attention_tp < layout.width:
                raise ValueError('profiled experts require one shared attention group')
            from dataclasses import replace
            if config.ep_attention_dp or config.ep_prefill_dp:
                raise ValueError('profiled experts require shared attention rows')
            comm = replace(comm,rows=comm.rows*2*model['num_experts_per_tok'])
        options = ExpertOptions.resolve(config.ep_attention_dp, config.ep_fused_moe,layout=layout,model=model)
        if options.vocab_shard and 1 < layout.attention_tp < layout.width:
            raise ValueError('nested attention requires replicated vocabulary')
        return cls(layout, comm,
                   options,
                   StartupArtifacts.resolve(config, model=model),expert_slots=slots)

    @property
    def input_staging(self):
        return self.communication.fastpath or self.experts.input_staging

    def archive(self, identity, attention, ranks=()):
        group = asdict(self)
        if self.experts.logical_partitions:
            group['expert_reduction'] = 'tp-logical-routes-v1'
        else:
            del group['experts']['logical_partitions']
        if self.expert_slots:
            group['expert_slots'] = [list(row) for row in self.expert_slots]
            group['expert_reduction'] = 'ordered-routes-v1'
        else:
            del group['expert_slots']
        if self.startup.serial_shapes:
            group['startup']['serial_shapes'] = [list(s) for s in self.startup.serial_shapes]
        else:
            del group['startup']['serial_shapes']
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
        slots = ()
        if 'expert_slots' in group:
            from .expert_placement import validate
            if group.get('expert_reduction')!='ordered-routes-v1':
                raise ValueError('expert reduction changed, create a fresh SAVE')
            slots = validate(group['expert_slots'],identity['model'])
        plan = cls(GroupLayout(**group['layout']), CommunicationPlan(**group['communication']),
                   ExpertOptions(**group['experts']),
                   StartupArtifacts(**group['startup']) if payload['version'] == 3
                   else StartupArtifacts.resolve(config), tuple(group.get('weight_indices', ())),
                   tuple(group.get('weight_transfers', ())), tuple(group.get('images', ())),slots)
        if plan.layout!=GroupLayout.resolve(config,identity['model']['model_type']):
            raise ValueError('attention partition or expert layout differs from SAVE')
        if 1 < plan.layout.attention_tp < plan.layout.width:
            if plan.communication!=CommunicationPlan.resolve(config,plan.layout):
                raise ValueError('attention partition or communication layout differs from SAVE')
        if plan.images and (len(plan.images) != plan.layout.width or not all(plan.images)
                            or not plan.weight_transfers or not all(plan.weight_transfers)):
            raise ValueError('incomplete execution image')
        if plan.weight_transfers and len(plan.weight_transfers) != plan.layout.width:
            raise ValueError('weight transfer plan count differs from group width')
        if plan.startup.weight_index and len(plan.weight_indices) != plan.layout.width:
            raise ValueError('weight index requires a new SAVE')
        if plan.startup.moe_aot and payload['version'] == 2:
            raise ValueError('MoE AOT requires a new SAVE')
        requested = ExpertOptions.resolve(config.ep_attention_dp,config.ep_fused_moe,plan.experts,
                                          layout=plan.layout,model=identity['model'])
        if requested.logical_partitions and group.get('expert_reduction')!='tp-logical-routes-v1':
            raise ValueError('expert rounding contract changed, create a fresh SAVE')
        if requested != plan.experts:
            raise ValueError('EP operator selection differs from SAVE')
        if agreed_attention(record['ranks']) != payload['attention']:
            raise ValueError('Saved attention profile differs from rank manifests')
        return plan, payload['attention']


def select_attention(directory, dtype, tp, mode, archive):
    """Choose once on SAVE. A previously captured implementation may not be substituted."""
    from pathlib import Path
    if mode == 'load':
        saved = json.loads((Path(archive)/'complete.json').read_bytes())
        return saved['identity']['configuration']['attention']
    if dtype != 'bfloat16':
        return 'torch'
    from importlib.util import find_spec
    raw = json.loads((Path(directory)/'config.json').read_bytes())
    heads = raw['num_attention_heads']
    kv = raw.get('num_key_value_heads',heads)
    dim = raw.get('head_dim') or raw['hidden_size']//heads
    from ember.weights.projection import head_partition
    head_partition(heads,kv,tp)
    if dim in (64,128,256) and find_spec('flashinfer') is not None:
        return 'flashinfer'
    return 'torch'


def agreed_attention(ranks):
    profiles = {rank.get('attention_profile') for rank in ranks}
    if len(profiles) != 1 or None in profiles:
        raise ValueError('Attention profiles must agree across ranks')
    return profiles.pop()
