"""One isolated API process for a fixed three-way token correctness fixture."""

import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--arm', choices=('sglang_plain', 'sglang_foundry', 'ember'), required=True)
    parser.add_argument('--mode', choices=('native', 'save', 'load'), required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    fixture = json.loads(args.fixture.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'arm': args.arm, 'mode': args.mode, 'passed': False,
              'fixture_sha256': fixture['sha256'], 'cases': {}}
    engine = None
    try:
        if args.arm == 'ember':
            from ember.distributed.config import ParallelConfig
            from ember.distributed.engine import DistributedEngine
            config = ParallelConfig(
                cfg['model'], world_size=4, mode=args.mode, archive=str(args.archive),
                max_batch=64, max_context=4096, block_size=16, num_blocks=4097,
                auto_kv_capacity=True, decode_fastpath=True, elastic_kv=True,
                device_memory_budget_mib=24576, operator_resources=True,
                shared_blas_workspace=True, weight_packing=True,
                prefill_decode_overlap=True, overlap_weight_loading=True,
                worker_prepare_overlap=True, prefill_graphs=True,
                prefill_tail_graphs=True, prefill_qkv_fusion=True,
                prefill_kv_only=True, coalesce_prefill=True,
                prefill_token_relay=True,
            )
            engine = DistributedEngine(config, log_dir=args.output / 'workers')
            engine.tokenizer.eos_token_id = None
            assert engine.num_blocks == 16385 and engine.memory_budget['kv_group_limit'] >= 240
            engine.scheduler.configure_budget(engine._kv_residency, 240)
            result['configuration'] = config.compatibility()
            result['rank_startup'] = engine.rank_startup
            if args.mode == 'load':
                assert all(r['capture_calls'] == r['cuda_capture_calls'] == 0
                           for r in engine.rank_startup)
            checks = engine.validate_graphs()
            assert all(len(r['graphs']) == 7 for r in checks)
            result['decode_graphs_per_rank'] = [len(r['graphs']) for r in checks]
            generate = lambda prompts, length: engine.generate_many(prompts, length)
            clear = engine.trim_kv_cache
            field = 'token_ids'
        else:
            from sglang.srt.entrypoints.engine import Engine
            import sglang
            result['sglang_path'] = sglang.__file__
            kwargs = dict(
                model_path=cfg['model'], tp_size=4, dtype='bfloat16', page_size=16,
                context_length=4096, max_running_requests=64, max_total_tokens=262144,
                mem_fraction_static=0.6, chunked_prefill_size=128,
                attention_backend='flashinfer', cuda_graph_backend_decode='full',
                cuda_graph_backend_prefill='disabled', cuda_graph_max_bs_decode=64,
                cuda_graph_bs_decode=[1, 2, 4, 8, 16, 32, 64],
                disable_custom_all_reduce=True, enable_torch_symm_mem=True,
                enforce_disable_flashinfer_allreduce_fusion=True,
                random_seed=0, log_level='info')
            if args.arm == 'sglang_foundry':
                kwargs.update(cuda_graph_persistence=args.mode,
                              cuda_graph_persistence_config=str(args.archive))
            engine = Engine(**kwargs)
            resolved = engine.server_args.resolved_dict()
            assert resolved['disable_custom_all_reduce'] and resolved['enable_torch_symm_mem']
            assert resolved['max_total_tokens'] == 262144 and resolved['page_size'] == 16
            result['resolved_args'] = resolved
            if args.arm == 'sglang_foundry':
                import foundry
                if not Path(foundry.__file__).resolve().is_relative_to(
                        Path(cfg['foundry_runtime']).resolve()):
                    raise AssertionError('SGLang + Foundry imported a non-stock runtime')
                result['foundry_path'] = foundry.__file__
            else:
                assert not any(n == 'foundry' or n.startswith('foundry.') for n in sys.modules)
            assert not any(n == 'ember' or n.startswith('ember.') for n in sys.modules)
            generate = lambda prompts, length: engine.generate(prompts, sampling_params={
                'temperature': 0, 'max_new_tokens': length, 'ignore_eos': True})
            clear = engine.flush_cache
            field = 'output_ids'
        for case in fixture['cases']:
            if case['cache'] == 'cold':
                clear()
            prompts = [p['text'] for p in case['prompts']]
            responses = generate(prompts, case['output_tokens'])
            tokens = [r[field] for r in responses]
            assert len(tokens) == len(prompts)
            assert all(len(row) == case['output_tokens'] for row in tokens)
            if args.arm != 'ember':
                assert all(r['meta_info']['prompt_tokens'] == len(p['input_ids'])
                           for r, p in zip(responses, case['prompts']))
            result['cases'][case['name']] = {
                'tokens': tokens, 'prompt_lengths': [len(p['input_ids']) for p in case['prompts']],
                'output_lengths': [len(row) for row in tokens],
                'cache': case['cache']}
            print(f"{args.arm} {args.mode} {case['name']} complete", flush=True)
        result['passed'] = True
    finally:
        if engine is not None:
            engine.close() if args.arm == 'ember' else engine.shutdown()
        (args.output / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                             default=str))


if __name__ == '__main__':
    main()
