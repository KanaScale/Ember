"""Resolve model identity and the saved plan for fresh or resident workers."""
from ember.distributed.config import model_identity, validate_archive
from ember.execution.planning import GroupPlan
from ember.models.adapter import dense_gqa, validate_model_execution


def deployment_identity(config):
    identity = {"configuration": config.compatibility(), "model": model_identity(config.model)}
    model = identity['model']
    override = getattr(config,'attention_windows',None)
    if override or model.get('use_sliding_window') or (
            model.get('layer_types') and set(model['layer_types'])!={'full_attention'}):
        from ember.cache.layer_attention import resolve_windows
        spans = resolve_windows(model,override or None)
        if spans:
            if not dense_gqa(config,model['model_type']) or config.decode_fusion or config.mixed_backbone:
                raise ValueError('window attention requires dense paged execution without fixed mixed buckets')
            model['ember_windows_v1'] = list(spans)
    if getattr(config,'reclaim_windows',False) and 'ember_windows_v1' not in model:
        raise ValueError('window reclamation needs a local attention layer')
    validate_model_execution(config, model)
    return identity


def load_plan(config, identity):
    return GroupPlan.restore(config, identity, validate_archive(config.archive, identity))
