"""Select the deployment and run a prompt or HTTP service."""
from __future__ import annotations

import json

from ember.graphs.persistence import ensure_foundry_hook, prepare_foundry
from .arguments import build_parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    if argv is None:
        import sys
        argv = sys.argv[1:]
    args = parser.parse_args(argv)
    if args.task == 'generate' and args.mode in ('save', 'load') and args.auto_startup and not args.legacy_single_engine:
        from .deployment import configure, environment
        options = {item.partition('=')[0] for item in argv}
        explicit = {action.dest for action in parser._actions if options.intersection(action.option_strings)}
        try:
            changes = configure(args, explicit)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        with environment(changes):
            return _run(parser, args)
    return _run(parser, args)


def _run(parser, args):
    if args.operator_backend == 'vllm' and (args.task != 'generate' or args.legacy_single_engine):
        parser.error('vLLM operators require the distributed generation engine')
    if not args.model:
        parser.error('--model is required unless LOAD has a saved model path')
    if args.mtp and args.task != 'hybrid':
        parser.error('--mtp requires --task hybrid')
    if args.task_sampling and args.task!='hybrid':
        parser.error('--task-sampling requires --task hybrid')
    if args.vision_placement!='owner' and args.vision_cache_mib is None:
        parser.error('--vision-placement requires --vision-cache-mib')
    if args.vision_token_budget is not None and args.vision_cache_mib is None:
        parser.error('--vision-token-budget requires --vision-cache-mib')
    if args.vision_cache_mib is not None and args.task != 'hybrid':
        parser.error('--vision-cache-mib requires --task hybrid')
    if args.task != 'generate':
        from ember.execution.text_protocol import TextConfig
        from ember.distributed.text_worker import TextWorker
        defaults = parser.parse_args(['--model', args.model])
        try:
            TextConfig.check_cli(args,defaults)
        except ValueError as exc:
            parser.error(str(exc))
        config = TextConfig(args.model, args.task, args.max_context, args.max_batch, args.mode,
            args.archive, args.task_device, 'float32' if args.task_device == 'cpu' else args.dtype,
            args.block_size, args.num_blocks, 128 if args.prefill_chunk_size is None else args.prefill_chunk_size,
            base_addr=args.base_addr, region_size=args.region_size or '16GB',
            vision_cache_mib=args.vision_cache_mib, mtp=args.mtp,tp_size=args.tp_size,
            vision_placement=args.vision_placement,vision_token_budget=args.vision_token_budget,max_inflight_requests=args.max_inflight_requests,
            max_inflight_tokens=args.max_inflight_tokens,task_sampling=args.task_sampling,context_bucket=args.hybrid_context_bucket)
        if args.image and (args.vision_cache_mib is None or not args.prompt):
            parser.error('hybrid --image requires --vision-cache-mib and --prompt')
        if config.tp_size==1:
            ensure_foundry_hook(config.mode, 'ember')
        if args.dp_size>1:
            from ember.engine.replica_pool import ReplicaPool
            engine = ReplicaPool(config,args.dp_size,cache_aware=args.cache_aware_routing)
        else:
            engine = TextWorker(config)
        if args.prompt is None:
            from ember.serving.server import serve
            return serve(engine, args.host, args.port)
        try:
            if args.image:
                from pathlib import Path
                result = engine.submit_images(args.prompt,[Path(p).read_bytes() for p in args.image],
                                               args.max_new_tokens).result()
            else:
                opts = {'speculative_tokens': 1} if args.mtp else {}
                result = engine.submit_generation(args.prompt, args.max_new_tokens, **opts).result()
            print(json.dumps(result, ensure_ascii=False))
        finally:
            engine.close()
        return
    if args.decode_buckets == ['step4']:
        args.decode_buckets = 'step4'
    else:
        try:
            args.decode_buckets = tuple(map(int, args.decode_buckets))
        except ValueError:
            parser.error('--decode-buckets expects step4 or a list of integer sizes')
    from ember.distributed.topology import ParallelTopology
    try:
        topology = ParallelTopology(args.dp_size, args.tp_size, args.ep_size)
    except ValueError as error:
        parser.error(str(error))
    if topology.ep is not None:
        from ember.distributed.config import model_identity
        from ember.models.adapter import has_experts
        if not has_experts(None,model_identity(args.model).get('model_type')):
            parser.error('--ep-size requires a MoE checkpoint')
    group_size, pure_ep = topology.group_size, topology.pure_ep
    if pure_ep and args.decode_fastpath:
        parser.error('pure EP currently uses replicated vocabulary execution')
    if args.ep_attention_dp and (args.ep_size != 4 or args.tp_size>=args.ep_size):
        parser.error('--ep-attention-dp requires multiple attention groups within EP4')
    if args.ep_decode_relay and not args.ep_attention_dp:
        parser.error('--ep-decode-relay requires --ep-attention-dp')
    if args.image and (args.legacy_single_engine or not args.prompt):
        parser.error('--image requires --prompt and the worker runtime')
    if args.legacy_single_engine and (args.max_inflight_requests or args.max_inflight_tokens):
        parser.error('request limits require the distributed worker engine')
    adapters = {}
    for spec in args.lora_adapter:
        name, _, directory = spec.partition('=')
        if not name or not directory or name in adapters or args.lora or args.legacy_single_engine:
            parser.error('use distinct --lora-adapter NAME=DIR entries on an unmerged distributed engine')
        adapters[name] = directory
    if args.score_graph and (args.mode!='save' or args.legacy_single_engine):
        parser.error('--score-graph requires distributed SAVE')
    if args.lora_graph and (not adapters or args.mode!='save'):
        parser.error('--lora-graph requires SAVE and at least one --lora-adapter')
    if args.legacy_single_engine and args.lora is not None:
        parser.error("--lora requires the distributed worker engine")
    if args.legacy_single_engine and args.tp_size != 1:
        parser.error("--legacy-single-engine requires --tp-size 1")
    if args.legacy_single_engine and args.ep_size is not None:
        parser.error('--ep-size requires the modern worker Runtime')
    if args.legacy_single_engine and args.dp_size != 1:
        parser.error('--legacy-single-engine cannot be used with DP')
    use_worker_runtime = args.tp_size > 1 or not args.legacy_single_engine
    if (args.lifetime_admission or args.guard_decode_cost) and not use_worker_runtime:
        parser.error('--lifetime-admission requires the worker runtime')
    if (args.mla_fusion or args.w8a8 or args.kv_dtype=='fp8' or args.attention_windows or args.reclaim_windows) and not use_worker_runtime:
        parser.error('MLA fusion, quantized execution and attention windows require the worker runtime')
    if args.decode_buckets and not use_worker_runtime:
        parser.error('--decode-buckets requires the worker runtime')
    fastpath = not pure_ep and (args.decode_fastpath if args.decode_fastpath is not None
                                else args.tp_size == 1 and use_worker_runtime)
    args.attention = args.attention or ("flashinfer" if use_worker_runtime else "torch")
    if args.attention == 'auto':
        if not use_worker_runtime or (args.mode == 'load' and not args.archive):
            parser.error('automatic attention requires a worker deployment and a matching LOAD archive')
        from ember.execution.planning import select_attention
        args.attention = select_attention(args.model,args.dtype,args.tp_size,args.mode,args.archive)
    if args.weight_packing and args.tp_size == 1:
        parser.error('--weight-packing requires --tp-size 2 or 4')
    if args.shared_blas_workspace and not args.operator_resources:
        parser.error('--shared-blas-workspace requires --operator-resources')
    if args.prefill_decode_overlap and not args.operator_resources:
        parser.error('--prefill-decode-overlap requires --operator-resources')
    if args.overlap_weight_loading and (not (fastpath or pure_ep) or args.decode_fusion
                                       or args.mode not in ('save','load')):
        parser.error('--overlap-weight-loading requires non-fused fastpath or EP4 SAVE/LOAD')
    if args.worker_prepare_overlap and (not args.operator_resources
                                       or args.mode not in ('save','load')):
        parser.error('--worker-prepare-overlap requires --operator-resources and SAVE/LOAD')
    if args.elastic_kv and (args.tp_size == 1 or not fastpath or args.decode_fusion or args.attention != 'flashinfer'):
        parser.error('--elastic-kv requires TP non-fused FlashInfer fastpath')
    if args.auto_kv_capacity and args.tp_size == 1:
        parser.error('--auto-kv-capacity requires --tp-size 2 or 4')
    if args.device_memory_budget_mib < 0 or (args.device_memory_budget_mib and not args.elastic_kv):
        parser.error('--device-memory-budget-mib requires --elastic-kv and a positive limit')
    if args.kv_budget_mib<0 or (args.kv_budget_mib and not args.device_memory_budget_mib):
        parser.error('--kv-budget-mib requires a device budget and a positive limit')
    if args.load_device_memory_budget_mib < 0 or (args.load_device_memory_budget_mib and
            (args.mode != 'load' or not args.device_memory_budget_mib)):
        parser.error('--load-device-memory-budget-mib requires a budgeted elastic LOAD')
    if args.host_prefix_mib and (args.host_prefix_mib<0 or args.dp_size!=1 or args.legacy_single_engine):
        parser.error('host prefixes require a single worker group and a positive budget')
    if args.split_decode_assist and not args.split_serving:
        parser.error('--split-decode-assist requires --split-serving')
    if args.split_serving or args.elastic_replicas:
        if (args.mode!='load' or args.lora or args.lora_adapter or args.image or args.legacy_single_engine
                or args.dp_size<2 or (args.split_serving and (args.dp_size!=2 or args.elastic_replicas
                                                            or args.cache_aware_routing))):
            parser.error('split and elastic deployments require separate LOAD groups without adapters')
    if (args.cache_aware_routing or args.shared_replica_archive) and args.dp_size<2:
        parser.error('replica routing and shared archives require multiple DP replicas')
    if args.decode_fastpath and args.legacy_single_engine:
        parser.error("--decode-fastpath requires the modern worker Runtime")
    if args.decode_fusion and (not fastpath or args.tp_size == 1):
        parser.error("--decode-fusion requires --decode-fastpath")
    if args.borrow_reduce_output and (args.tp_size != 4 or not fastpath):
        parser.error("--borrow-reduce-output requires --tp-size 4 --decode-fastpath")
    if args.operator_resources and (not fastpath or
                                   args.decode_fusion or args.attention!='flashinfer'):
        parser.error('--operator-resources requires non-fused FlashInfer fastpath')
    args.region_size = args.region_size or ("64GB" if group_size > 1 else
        "128GB" if use_worker_runtime else "16GB")
    if args.mode in ("save", "load") and not args.archive:
        parser.error("--archive is required in save/load mode")
    if args.prefill_chunk_size is not None and args.prefill_chunk_size < (0 if args.tp_size > 1 else 1):
        parser.error("--prefill-chunk-size must be positive (TP permits 0 for token-wise)")
    if sum((args.graph_prefill, args.full_prefill, args.prefill_chunk_size is not None)) > 1:
        parser.error("choose one prefill strategy")
    if args.chunk_attention == "flashinfer" and args.prefill_chunk_size is None:
        parser.error("--chunk-attention flashinfer requires --prefill-chunk-size")
    if use_worker_runtime:
        if args.full_prefill or args.graph_prefill or args.dtype != "bfloat16":
            parser.error("The worker runtime uses BF16 with chunked prefill. Use --prefill-chunk-size.")
        from ember.distributed.config import ParallelConfig
        from ember.engine.coordinator import DistributedEngine
        graph_layout = None
        if args.lora_graph:
            from ember.weights.graph_lora import prepare_layout
            graph_layout = prepare_layout(args.model,adapters)
        config = ParallelConfig(
            attention_windows=args.attention_windows, reclaim_windows=args.reclaim_windows, mla_fusion=args.mla_fusion,
            kv_dtype=args.kv_dtype, w8a8=args.w8a8, lora_graph=graph_layout, score_graph=args.score_graph,
            model=args.model, world_size=group_size,
            attention_tp_size=args.tp_size if args.tp_size<group_size else 0, mode=args.mode, archive=args.archive,
            max_batch=args.max_batch, max_context=args.max_context, block_size=args.block_size,
            decode_buckets=args.decode_buckets,
            num_blocks=args.num_blocks, attention=args.attention, base_addr=args.base_addr,
            operator_backend=args.operator_backend,
            mixed_fa2_policy=args.mixed_fa2_policy, fa3_decode_splits=args.fa3_decode_splits,
            fa3_decode_schedule=args.fa3_decode_schedule,
            fa3_query_view=args.fa3_query_view, decode_reduce_pdl=args.decode_reduce_pdl,
            auto_kv_capacity=args.auto_kv_capacity,
            elastic_kv=args.elastic_kv,
            device_memory_budget_mib=args.device_memory_budget_mib,
            load_device_memory_budget_mib=args.load_device_memory_budget_mib,kv_budget_mib=args.kv_budget_mib,
            region_size=args.region_size, timeout=args.worker_timeout,
            prefill_chunk_size=args.prefill_chunk_size,
            decode_fastpath=fastpath,
            decode_fusion=args.decode_fusion,
            borrow_reduce_output=args.borrow_reduce_output,
            decode_reduce_norm=args.decode_reduce_norm,
            batch_token_budget=args.batch_token_budget,
            streaming_prefill_tokens=args.streaming_prefill_tokens, recover_backlog=args.recover_backlog,
            streaming_ttft_ms=args.streaming_ttft_ms, streaming_step_ms=args.streaming_step_ms,
            mixed_backbone=args.mixed_backbone,
            fa3_fence=args.fa3_fence,
            graph_schedule=args.graph_schedule,
            optimize_turnover=not args.disable_turnover,
            admission_window_ms=args.admission_window_ms,
            max_inflight_requests=args.max_inflight_requests, max_inflight_tokens=args.max_inflight_tokens,
            lifetime_admission=args.lifetime_admission or args.guard_decode_cost,
            guard_decode_cost=args.guard_decode_cost,
            operator_resources=args.operator_resources,
            shared_blas_workspace=args.shared_blas_workspace,
            prefill_decode_overlap=args.prefill_decode_overlap,
            overlap_weight_loading=args.overlap_weight_loading,
            ep_fused_moe=args.ep_fused_moe,
            ep_attention_dp=args.ep_attention_dp,
            ep_decode_relay=args.ep_decode_relay,
            ep_prefill_dp=args.ep_prefill_dp,
            ep_one_shot=args.ep_one_shot,
            worker_prepare_overlap=args.worker_prepare_overlap,
            prefill_graphs=args.prefill_graphs,
            prefill_tail_graphs=args.prefill_tail_graphs,
            prefill_qkv_fusion=args.prefill_qkv_fusion,
            prefill_kv_only=args.prefill_kv_only,
            coalesce_prefill=args.coalesce_prefill,
            mixed_prefill_tokens=args.mixed_prefill_tokens,
            mixed_forward=args.mixed_forward,
            mixed_speculation=args.mixed_speculation,
            mixed_lookahead=args.mixed_lookahead,
            verification_shapes=args.verification_shape or (),
            coalesce_requests=args.coalesce_requests,
            prefill_token_relay=args.prefill_token_relay,
            weight_packing=args.weight_packing,
            pack_tp_buffers=args.pack_tp_buffers,
            worker_cpu_affinity=not args.no_worker_cpu_affinity,
        )
        if args.split_serving:
            from ember.engine.disaggregated import SplitServing
            engine = SplitServing.from_archive(config,log_dir=args.worker_log_dir,profile=args.profile,
                                               assist=args.split_decode_assist)
        elif args.elastic_replicas:
            from ember.engine.replica_pool import ReplicaPool
            engine = ReplicaPool(config,topology.dp,log_dir=args.worker_log_dir,profile=args.profile,
                                 cache_aware=args.cache_aware_routing)
        elif topology.dp > 1:
            from ember.engine.dp_engine import DataParallelEngine
            route = {}
            if args.cache_aware_routing:
                route['cache_aware'] = True
            if args.shared_replica_archive:
                route['shared_archive'] = True
            engine = DataParallelEngine(config, topology.dp,**route,
                                        log_dir=args.worker_log_dir, profile=args.profile, lora=args.lora,
                                        lora_adapters=adapters)
        else:
            engine = DistributedEngine(config, log_dir=args.worker_log_dir, profile=args.profile, lora=args.lora,
                                       lora_adapters=adapters)
        if args.host_prefix_mib:
            try:
                engine.enable_host_cache(args.host_prefix_mib)
            except BaseException:
                engine.close()
                raise
        if args.prompt is not None:
            try:
                if args.image:
                    from pathlib import Path
                    result = engine.generate_images(args.prompt, [Path(p).read_bytes() for p in args.image],
                                                    args.max_new_tokens)
                else:
                    result = engine.generate(args.prompt, args.max_new_tokens)
                print(json.dumps(result, ensure_ascii=False))
            finally:
                engine.close()
        else:
            from ember.serving.server import serve
            serve(engine, args.host, args.port)
        return
    ensure_foundry_hook(args.mode, "ember")
    prepare_foundry(args.mode, args.archive, args.base_addr, args.region_size)
    from ember.legacy.engine import Engine

    engine = Engine(
        args.model, mode=args.mode, archive=args.archive, max_batch=args.max_batch,
        max_context=args.max_context, block_size=args.block_size,
        num_blocks=args.num_blocks, dtype=args.dtype, attention_backend=args.attention,
        graph_prefill=args.graph_prefill,
        full_prefill=args.full_prefill,
        prefill_chunk_size=args.prefill_chunk_size,
        chunk_attention_backend=args.chunk_attention,
        profile=args.profile,
    )
    if args.prompt is not None:
        try:
            print(json.dumps(engine.generate(args.prompt, args.max_new_tokens), ensure_ascii=False))
        finally:
            engine.close()
    else:
        from ember.serving.server import serve
        serve(engine, args.host, args.port)


if __name__ == "__main__":
    main()
