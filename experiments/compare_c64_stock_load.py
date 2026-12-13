"""Matched C64 API workload. Stock processes import no Ember code or runtime."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def memory():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
        '--format=csv,noheader,nounits'], text=True)
    return {row.split(',')[0].strip(): int(row.split(',')[1]) for row in text.splitlines()
            if row.split(',')[0].strip() in os.environ['CUDA_VISIBLE_DEVICES'].split(',')}


def main():
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', choices=('ember', 'sglang'), required=True)
    parser.add_argument('--mode', choices=('save', 'load'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--verify-relay', action='store_true', help='post-measurement EOS and reuse checks')
    parser.add_argument('--prefill-decode-overlap', action='store_true')
    parser.add_argument('--overlap-weight-loading', action='store_true')
    parser.add_argument('--prefill-graphs', action='store_true')
    parser.add_argument('--prefill-tail-graphs', action='store_true')
    parser.add_argument('--prefill-qkv-fusion', action='store_true')
    parser.add_argument('--prefill-kv-only', action='store_true')
    parser.add_argument('--prefill-token-relay', action='store_true')
    parser.add_argument('--coalesce-prefill', action='store_true')
    parser.add_argument('--request-timing', action='store_true')
    parser.add_argument('--worker-prepare-overlap', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    result, engine = {'passed': False, 'engine': args.engine, 'mode': args.mode}, None
    model = '/home/kanascale/models/Qwen3-32B'
    if args.engine == 'ember':
        from ember.distributed.config import ParallelConfig
        from ember.distributed.engine import DistributedEngine
    else:
        from sglang.srt.entrypoints.engine import Engine
        import sglang
        import foundry
        result.update(sglang_path=sglang.__file__, foundry_path=foundry.__file__)
    try:
        started = time.monotonic()
        if args.engine == 'ember':
            config = ParallelConfig(model, world_size=4, mode=args.mode, archive=str(args.archive),
                max_batch=64, max_context=4096, block_size=16, num_blocks=4097,
                auto_kv_capacity=True, decode_fastpath=True, elastic_kv=True,
                device_memory_budget_mib=24576, operator_resources=True,
                shared_blas_workspace=True, weight_packing=True,
                prefill_decode_overlap=args.prefill_decode_overlap,
                overlap_weight_loading=args.overlap_weight_loading,
                worker_prepare_overlap=args.worker_prepare_overlap,prefill_graphs=args.prefill_graphs,
                prefill_tail_graphs=args.prefill_tail_graphs,prefill_qkv_fusion=args.prefill_qkv_fusion,
                prefill_kv_only=args.prefill_kv_only,coalesce_prefill=args.coalesce_prefill,
                prefill_token_relay=args.prefill_token_relay)
            engine = DistributedEngine(config, log_dir=args.out/'workers',profile=args.request_timing)
        else:
            engine = Engine(model_path=model, tp_size=4, dtype='bfloat16', page_size=16,
                context_length=4096, max_running_requests=64, max_total_tokens=262144,
                mem_fraction_static=0.6, chunked_prefill_size=128, attention_backend='flashinfer',
                cuda_graph_backend_decode='full', cuda_graph_backend_prefill='disabled',
                cuda_graph_max_bs_decode=64, cuda_graph_bs_decode=[1,2,4,8,16,32,64],
                enforce_disable_flashinfer_allreduce_fusion=True, cuda_graph_persistence=args.mode,
                cuda_graph_persistence_config=str(args.archive), random_seed=0, log_level='info')
        ready = time.monotonic()
        result['api_startup_seconds'] = ready-started
        (args.out/'ready.json').write_text(json.dumps({'ready_monotonic': ready}))
        result['ready_memory_mib'] = memory()
        fixture = json.loads(args.fixture.read_text())
        if args.engine == 'ember':
            engine.tokenizer.eos_token_id = None
            tokenizer = engine.tokenizer
            assert engine.num_blocks == 16385 and engine.memory_budget['kv_group_limit'] >= 240
            engine.scheduler.configure_budget(engine._kv_residency, 240)
            result['configuration'] = engine.config.compatibility()
            result['rank_startup'] = engine.rank_startup
            if args.mode == 'load':
                assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0 for r in engine.rank_startup)
            generate = lambda prompts: engine.generate_many(prompts, 32)
            clear = engine.trim_kv_cache
            field = 'token_ids'
        else:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
            resolved = engine.server_args.resolved_dict()
            assert resolved['disable_custom_all_reduce'] and resolved['enable_torch_symm_mem']
            assert resolved['max_total_tokens'] == 262144 and resolved['page_size'] == 16
            result['resolved_args'] = resolved
            result['server_info'] = engine.get_server_info()
            assert not any(n == 'ember' or n.startswith('ember.') for n in sys.modules)
            generate = lambda prompts: engine.generate(prompts, sampling_params={
                'temperature': 0, 'max_new_tokens': 32, 'ignore_eos': True})
            clear = engine.flush_cache
            field = 'output_ids'
        prompts = [tokenizer.decode(ids) for ids in fixture['input_ids']]
        assert [tokenizer.encode(p) for p in prompts] == fixture['input_ids']
        assert len(prompts) == 64 and all(len(ids) == 2048 for ids in fixture['input_ids'])
        result['input_ids'] = fixture['input_ids']
        result['workload'] = dict(model=model, tp=4, dtype='bfloat16', context=4096,
            concurrency=64, input_tokens=2048, output_tokens=32, page=16, chunk=128,
            usable_logical_kv_tokens=262144, graph_buckets=[1,2,4,8,16,32,64])
        result['initial_clear'] = clear()
        warm = generate(prompts[:1])
        result['warmup_tokens'] = [r[field] for r in warm]
        assert result['warmup_tokens'] == fixture['cold']['tokens'][:1]
        result['after_warmup_clear'] = clear()
        if args.engine == 'ember':
            assert all(r['kv_residency']['mapped_groups'] == [0] for r in result['after_warmup_clear'])
            before = engine.execution_stats()
            if args.request_timing:engine.completed_metrics.clear()
        result['idle_memory_mib'] = memory()
        started = time.monotonic()
        responses = generate(prompts)
        elapsed = time.monotonic()-started
        result['generation_seconds'] = elapsed
        result['tokens_per_second'] = 2048/elapsed
        result['tokens'] = [r[field] for r in responses]
        result['responses'] = responses
        result['after_memory_mib'] = memory()
        if args.engine=='ember' and args.request_timing:
            result['request_metrics'] = list(engine.completed_metrics)
            assert len(result['request_metrics'])==64
            assert all(len(r['token_intervals_seconds'])==31 for r in result['request_metrics'])
        assert result['tokens'] == fixture['cold']['tokens']
        assert len(responses) == 64 and all(len(r[field]) == 32 for r in responses)
        if args.engine == 'ember':
            result['execution'] = {k: engine.execution_stats()[k]-before[k] for k in
                ('prefix_hit_tokens', 'kv_preemptions', 'admission_deferrals')}
            after = engine.execution_stats()['planned_batch_sizes']
            result['decode_batch_counts'] = {k: after.get(k,0)-before['planned_batch_sizes'].get(k,0)
                                             for k in after}
            result['after_kv'] = engine.kv_memory()
            result['graph_checks'] = engine.validate_graphs()
            assert all(len(r['graphs']) == 7 for r in result['graph_checks'])
            result['rank_benchmark'] = engine._diagnostic('stats')
            if args.verify_relay:
                clear()
                stop = fixture['cold']['tokens'][0][2]
                engine.tokenizer.eos_token_id = stop
                expected = fixture['cold']['tokens'][0][:fixture['cold']['tokens'][0].index(stop)+1]
                eos = engine.generate_many([prompts[0]]*4, 8)
                assert [r['token_ids'] for r in eos] == [expected]*4
                clear()
                engine.tokenizer.eos_token_id = None
                reused = engine.generate_many(prompts[:2], 4)
                assert [r['token_ids'] for r in reused] == [r[:4] for r in fixture['cold']['tokens'][:2]]
                result['relay_checks'] = {'eos_tokens': [r['token_ids'] for r in eos],
                                          'reuse_tokens': [r['token_ids'] for r in reused], 'passed': True}
        else:
            assert all(r['meta_info']['prompt_tokens'] == 2048 for r in responses)
            log = (args.out.parent/(args.out.name+'.log')).read_text()
            assert 'continuing natively' not in log and '[Ember TP4' not in log
            if args.mode == 'load':
                assert log.count('Loaded 7 SGLang graphs') == 4
        result['final_clear'] = clear()
        result['trimmed_memory_mib'] = memory()
        result['timing_scope'] = {'clock': 'server time.monotonic',
            'order': ['ready', 'clear', 'one_request_2048_to_32', 'clear',
                      'one_cold_batch_64x2048_to_32', 'memory', 'diagnostics', 'clear'],
            'generation': 'synchronous API entry to return, including tokenization and scheduling'}
        result['passed'] = True
    finally:
        try:
            if engine is not None:
                engine.close() if args.engine == 'ember' else engine.shutdown()
                if args.engine == 'ember':
                    result['rank_final'] = engine.rank_final
        finally:
            (args.out/'summary.json').write_text(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
