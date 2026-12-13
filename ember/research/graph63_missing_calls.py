"""Fail-closed graph-63 semantic coverage for a representative SAVE trace.

The old graph supplies node identities and ABI *shapes* only.  A live trace
supplies call ownership.  Neither is a source of target-rank pointer values.
"""

from collections import Counter


EXPECTED = {
    "event": 1,
    "embedding": 1,
    "push": 129,
    "rmsnorm": 1,
    "fused_rmsnorm": 128,
    "attention": 64,
    "merge": 64,
    "all_gather": 1,
    "softcap": 1,
}


def family(node):
    if node["type"] == "EventRecordNode":
        return "event"
    if node["type"] != "KernelNode":
        raise ValueError(f"unsupported node type {node['type']}")
    name = node["params"]["function_name"]
    if name == "_vocab_parallel_embedding_kernel":
        return "embedding"
    if "all_reduce_1shot_push_kernel" in name:
        return "push"
    if "FusedAddRMSNormKernel" in name:
        return "fused_rmsnorm"
    if "RMSNormKernel" in name:
        return "rmsnorm"
    if "BatchPrefillWithPagedKVCacheKernel" in name:
        return "attention"
    if "PersistentVariableLengthMergeStatesKernel" in name:
        return "merge"
    if name == "_all_gather_kernel_inner":
        return "all_gather"
    if name == "softcap_inplace_logits_kernel":
        return "softcap"
    raise ValueError(f"unclassified kernel {name}")


# Values are current-rank Framework responsibilities.  The source names are
# roles, not offsets into the representative archive.
SOURCES = {
    "event": ("graph_event_owner",),
    "embedding": ("call.input_ids", "model.embedding_shard", "call.output"),
    "push": ("push_group_ready.current_packed(rank, sequence, call_id)",),
    "rmsnorm": ("call.input", "model.norm_weight", "call.output", "call.epsilon"),
    "fused_rmsnorm": ("call.input", "call.residual", "model.norm_weight", "call.epsilon"),
    "attention": ("call.query", "kv_pool.layer(layer_id)", "attention_plan_receipt", "attention_workspace", "call.output"),
    "merge": ("call.partial_outputs", "call.logsumexp", "call.output"),
    "all_gather": ("call.local_input", "symmetric_workspace.multicast", "symmetric_workspace.signals", "call.output"),
    "softcap": ("call.logits", "call.softcap", "call.output"),
}

ABI_SIZES = {
    "event": (), "embedding": (8, 8, 8, 8, 8), "push": (80,),
    "rmsnorm": (16, 8, 16, 8, 4),
    "fused_rmsnorm": (16, 16, 8, 8, 4),
    "attention": (384,), "merge": (8, 8, 8, 8, 8, 4, 8, 4),
    "all_gather": (8, 8, 8, 4, 8, 8),
    "softcap": (8, 4, 4, 8, 4, 8, 8),
}

# Source-level pointer positions for the fixed Triton call sites.  These are
# semantic hints; the exact CUDA ABI and implicit arguments still need a
# qualified current-compiler decoder before native binding.
SLOT_SOURCE_HINTS = {
    "embedding": {0: "call.input_ids", 1: "model.embedding_shard", 2: "call.output"},
    "all_gather": {0: "call.local_input", 1: "symmetric_workspace.multicast",
                   2: "symmetric_workspace.signals"},
    "softcap": {0: "call.logits", 3: "call.output"},
}


def parameter_slots(node, node_family):
    sizes = tuple(p["size"] for p in node["params"].get("kernelParams", ()))
    if sizes != ABI_SIZES[node_family]:
        raise ValueError(f"{node_family} ABI slot sizes changed: {sizes}")
    if node_family == "push":
        return [{"index": 0, "bytes": 80, "source": SOURCES["push"][0],
                 "binding": "current_provider_pack"}]
    # The live call identifies the semantic operands; CUTLASS/FlashInfer and
    # specialized Triton packing still require a qualified binary-specific
    # decoder.  Never copy a representative slot or silently treat it as a
    # pointer just because its size is eight bytes.
    return [{"index": index, "bytes": size,
             "source": SLOT_SOURCE_HINTS.get(node_family, {}).get(
                 index, f"current_{node_family}_call_and_provider.abi_slot_{index}"),
             "binding": "abi_decoder_required"}
            for index, size in enumerate(sizes)]


def missing_nodes(graph, prior_trace):
    nodes = graph["nodes"]
    if len(nodes) != 1095 or [n["id"] for n in nodes] != list(range(1095)):
        raise ValueError("expected exact graph-63 node identity")
    covered = [i for call in prior_trace["calls"] for i in call["nodes"]]
    if len(covered) != 705 or len(set(covered)) != 705:
        raise ValueError("prior semantic trace is not the qualified 705-node set")
    missing = {n["id"]: family(n) for n in nodes if n["id"] not in covered}
    if Counter(missing.values()) != Counter(EXPECTED):
        raise ValueError("graph-63 missing-node family counts changed")
    return missing


def offline_source_matrix(graph, prior_trace):
    """Enumerate every gap without claiming live call ownership."""
    missing = missing_nodes(graph, prior_trace)
    ordinals = Counter()
    result = []
    for i, f in sorted(missing.items()):
        sequence = ordinals[f]
        ordinals[f] += 1
        result.append({"node_id": i, "family": f,
             "family_ordinal_from_old_graph": sequence,
             "current_sources": list(SOURCES[f]),
             "parameter_slots": parameter_slots(graph["nodes"][i], f),
             "call_id": None, "status": "offline_source_intent_only"})
    return result


def bind_trace(graph, prior_trace, live_trace):
    """Join representative call scopes to node IDs; reject ambiguity and drift.

    `live_trace` is generated during a *representative* full SAVE.  Its
    `node_functions` comes from the new SAVE archive, independently of this
    reference JSON.  Matching ordinal IDs is allowed only after exact symbol
    and node-type sequence equality is checked.
    """
    missing = missing_nodes(graph, prior_trace)
    expected_names = [n["params"].get("function_name", n["type"]) for n in graph["nodes"]]
    if live_trace["node_functions"] != expected_names:
        raise ValueError("live graph differs from reference node sequence")
    claims = {}
    calls = []
    for ordinal, call in enumerate(live_trace["calls"]):
        raw_nodes = call["nodes"]
        if any(not isinstance(i, int) or i < 0 or i >= len(graph["nodes"]) for i in raw_nodes):
            raise ValueError("live call contains invalid node ID")
        if len(set(raw_nodes)) != len(raw_nodes):
            raise ValueError("live call contains duplicate node ID")
        allowed = {
            "norm": {"rmsnorm", "fused_rmsnorm"},
            "attention": {"attention", "merge"},
            "push": {"push"},
            "embedding": {"embedding"},
            "all_gather": {"all_gather"},
            "softcap": {"softcap"},
        }.get(call["scope"])
        if allowed is None:
            raise ValueError(f"unknown call scope {call['scope']}")
        # A higher-level scope can contain an inner, separately traced call.
        # For example embedding may include its following push collective.
        scoped = [i for i in call["nodes"] if i in missing and missing[i] in allowed]
        if not scoped:
            continue
        counts = Counter(missing[i] for i in scoped)
        if (call["scope"] == "attention" and counts != Counter({"attention": 1, "merge": 1})) or (
                call["scope"] != "attention" and len(scoped) != 1):
            raise ValueError(f"scope {call['scope']} has ambiguous node cardinality {counts}")
        for node_id in scoped:
            if node_id in claims:
                raise ValueError(f"node {node_id} has overlapping semantic owners")
            claims[node_id] = ordinal
            node = graph["nodes"][node_id]
            params = node["params"]
            calls.append({
                "node_id": node_id,
                "family": missing[node_id],
                "call_id": ordinal,
                "call_scope": call["scope"],
                "call_metadata": call["metadata"],
                "parameter_slots": parameter_slots(node, missing[node_id]),
                "current_sources": list(SOURCES[missing[node_id]]),
                "status": "semantic_source_recipe_only",
            })
    event = next(i for i, f in missing.items() if f == "event")
    if event in claims:
        raise ValueError("event must be graph-scope owned")
    calls.append({"node_id": event, "family": "event", "call_id": None,
                  "call_scope": "graph", "call_metadata": {},
                  "parameter_slots": parameter_slots(graph["nodes"][event], "event"),
                  "current_sources": list(SOURCES["event"]),
                  "status": "semantic_source_recipe_only"})
    if set(x["node_id"] for x in calls) != set(missing):
        absent = sorted(set(missing) - {x["node_id"] for x in calls})
        raise ValueError(f"live trace lacks nodes {absent[:16]}")
    calls.sort(key=lambda item: item["node_id"])
    ordinals = Counter()
    for call in calls:
        call["family_ordinal"] = ordinals[call["family"]]
        ordinals[call["family"]] += 1
    return calls
