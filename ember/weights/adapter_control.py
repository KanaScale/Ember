"""Serialize fixed-capacity adapter changes on the existing replica queues."""
from .graph_lora import validate_layout
from .lora import open_plan


def change(replicas, alias, directory):
    """Stage only free slots. A failed replica cannot expose a partial load."""
    if not isinstance(alias,str) or not alias:
        raise ValueError('expected a nonempty LoRA adapter name')
    plan = None if directory is None else open_plan(replicas[0].config.model,directory)
    prepared = []
    try:
        for replica in replicas:
            if not replica.config.lora_graph:
                raise ValueError('runtime adapters require a reserved LoRA graph layout')
            error = replica._diagnostic('stage_adapter',alias=alias,plan=plan)
            if error:
                raise ValueError(error)
            prepared.append(replica)
    except BaseException:
        for replica in prepared:
            replica._diagnostic('finish_adapter',commit=False)
        raise
    return [replica._diagnostic('finish_adapter',commit=True) for replica in prepared]


def stage(engine, alias, plan):
    if engine._staged_adapter or engine._lora is not None:
        return 'another adapter operation or a merged LoRA is active'
    slots = engine._adapter_slots
    if plan is None:
        if alias not in slots:
            return 'unknown LoRA adapter'
        if any(engine.scheduler.get(k).adapter==alias for k in engine._futures):
            return 'LoRA adapter is in use'
        slot = slots[alias]
    else:
        if alias in slots:
            return 'LoRA adapter already loaded'
        layout = engine.config.lora_graph
        try:
            validate_layout(layout,{alias:plan})
        except ValueError as e:
            return str(e)
        used = set(slots.values())
        slot = next((s for s in range(1, layout['slots']+1) if s not in used),None)
        if slot is None:
            return 'no free LoRA graph slot'
        replies = engine._rpc('bind_adapter',alias=alias,plan=plan,slot=slot)
        if any(r.get('digest')!=plan['digest'] for r in replies):
            engine._rpc('unbind_adapter',alias=alias,slot=slot)
            return next((r['binding_error'] for r in replies if r.get('binding_error')), 'inconsistent adapter binding')
    engine._staged_adapter = (alias,slot,plan)
    return None


def finish(engine, commit):
    alias,slot,plan = engine._staged_adapter
    # The alias is blocked between stage and finish. Other rows retain their IDs.
    if (plan is None)==commit:
        engine._rpc('unbind_adapter',alias=alias,slot=slot)
    if commit:
        plans = dict(engine._adapters or {})
        slots = dict(engine._adapter_slots)
        if plan is None:
            del slots[alias],plans[alias]
            engine.scheduler.prefix.discard_adapter(alias)
        else:
            slots[alias],plans[alias] = slot,plan
        engine._adapter_slots,engine._adapters = slots,plans
    engine._staged_adapter = None
    return dict(alias=alias,slot=slot,digest=plan['digest'] if plan else None)
