"""External API measurement; SGLang imports only its frozen stock installation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROMPT = 'Continue this ordered list of colors: red, orange, yellow, green, blue, indigo, violet. Next colors:'


def memory():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
        '--format=csv,noheader,nounits'], text=True).splitlines()
    gpu_ids = os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3').split(',')
    return {line.split(',')[0].strip(): int(line.split(',')[1]) for line in rows
            if line.split(',')[0].strip() in gpu_ids}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', choices=('sglang', 'ember'), required=True)
    parser.add_argument('--mode', choices=('save', 'load'), required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--activation-arena', action='store_true', help='Ember: add arena to the current optimization stack')
    parser.add_argument('--validate-ember', action='store_true', help='validate logits/resources before measurement')
    parser.add_argument('--baseline', type=Path, help='validated Ember summary for a single-feature comparison')
    parser.add_argument('--long-context', action='store_true', help='Qwen3 context4096/C4 with current elastic KV')
    parser.add_argument('--profile-scheduler', action='store_true', help='Ember-only RPC and prefill attribution')
    args = parser.parse_args()
    if args.engine != 'ember' and (args.activation_arena or args.validate_ember or args.baseline or args.profile_scheduler):
        parser.error('Ember options must not change the original SGLang baseline')
    if args.activation_arena or args.baseline:
        args.validate_ember = True
    label = f'{args.engine}-diagnose' if args.diagnose else f'{args.engine}-{args.mode}'
    output = args.root/label
    output.mkdir()
    model = '/home/kanascale/models/Qwen3-32B'
    context, capacity, concurrency, input_count = (4096,79872,4,2048) if args.long_context else (64,4096,16,25)
    result, engine = {'passed': False, 'engine': args.engine, 'mode': args.mode}, None
    if args.engine == 'sglang':
        from sglang.srt.entrypoints.engine import Engine
        import sglang
        import foundry
        result.update(sglang_path=sglang.__file__, foundry_path=foundry.__file__)
    else:
        from ember.distributed.engine import DistributedEngine
        from ember.distributed.config import ParallelConfig
    try:
        started = time.perf_counter()
        if args.engine == 'sglang':
            engine = Engine(model_path=model, tp_size=4, dtype='bfloat16', page_size=16,
                context_length=context, max_running_requests=64, max_total_tokens=capacity,
                mem_fraction_static=0.6, chunked_prefill_size=128, attention_backend='flashinfer',
                cuda_graph_backend_decode='full', cuda_graph_backend_prefill='disabled',
                cuda_graph_max_bs_decode=64, cuda_graph_bs_decode=[1,2,4,8,16,32,64],
                enforce_disable_flashinfer_allreduce_fusion=True, cuda_graph_persistence=args.mode,
                cuda_graph_persistence_config=str(args.root/'foundry.toml'), random_seed=0, log_level='info')
        else:
            engine = DistributedEngine(ParallelConfig(model, world_size=4, mode=args.mode,
                archive=str(args.root/'ember-archive'), max_batch=64, max_context=context,
                block_size=16, num_blocks=4097 if args.long_context else 40,
                auto_kv_capacity=True, decode_fastpath=True, elastic_kv=args.long_context,
                activation_arena=args.activation_arena),
                log_dir=output/'workers')
        result['api_startup_seconds'] = time.perf_counter() - started
        result['ready_monotonic'] = time.monotonic()
        (output/'ready.json').write_text(json.dumps(result))
        result['ready_memory_mib'] = memory()
        counters = {}
        if args.profile_scheduler:
            original_rpc, original_plan = engine._rpc, engine.scheduler.plan_iteration
            def rpc(op, **kwargs):
                started = time.monotonic()
                reply = original_rpc(op, **kwargs)
                key = 'rpc_'+op
                counters[key+'_seconds'] = counters.get(key+'_seconds',0)+time.monotonic()-started
                counters[key+'_calls'] = counters.get(key+'_calls',0)+1
                return reply
            def plan(**kwargs):
                started = time.monotonic()
                value = original_plan(**kwargs)
                counters['plan_seconds'] = counters.get('plan_seconds',0)+time.monotonic()-started
                counters['prefill_tokens'] = counters.get('prefill_tokens',0)+sum(len(c.token_ids) for c in value.prefills)
                return value
            engine._rpc, engine.scheduler.plan_iteration = rpc, plan
        prompt = PROMPT
        if args.long_context:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
            full = tokenizer.encode('Summarize the following passage. '+
                ('The city has a library, a river, and a railway station. '*500), add_special_tokens=True)
            prompt = tokenizer.decode(full[:input_count])
            assert len(tokenizer.encode(prompt, add_special_tokens=True)) == input_count
            result['input_ids'] = tokenizer.encode(prompt, add_special_tokens=True)
        result['workload'] = dict(context=context,usable_kv_tokens=capacity,concurrency=concurrency,
                                  input_tokens=input_count,output_tokens=32)
        if args.engine == 'sglang':
            resolved = engine.server_args.resolved_dict()
            result['resolved_args'] = resolved
            result['server_info'] = engine.get_server_info()
            assert resolved['disable_custom_all_reduce'] and resolved['enable_torch_symm_mem']
            assert resolved['page_size'] == 16 and resolved['max_total_tokens'] == capacity
            assert not any(name == 'ember' or name.startswith('ember.') for name in sys.modules)
            logs = (args.root/f'{label}.log').read_text()
            assert 'continuing natively' not in logs and '[Ember TP4' not in logs
            if args.mode == 'load':
                assert logs.count('Loaded 7 SGLang graphs') == 4
            generate = lambda: engine.generate([prompt]*concurrency,
                sampling_params={'temperature': 0, 'max_new_tokens': 32, 'ignore_eos': True})
            clear = engine.flush_cache
        else:
            engine.tokenizer.eos_token_id = None
            assert len(engine.tokenizer.encode(prompt)) == input_count and engine.num_blocks == capacity//16+1
            result['rank_startup'] = engine.rank_startup
            result['configuration'] = engine.config.compatibility()
            if args.mode == 'load':
                assert all(r['cuda_capture_calls'] == r['capture_calls'] == 0 for r in engine.rank_startup)
            generate = lambda: engine.generate_many([prompt]*concurrency, 32)
            clear = engine.trim_kv_cache if args.long_context else lambda: engine._diagnostic('stats')
            if args.validate_ember:
                result['graphs'] = engine.validate_graphs()
                result['resources'] = engine._diagnostic('resource_audit', poison=True)
                assert result['graphs'] == engine.validate_graphs(), 'resource poisoning changed logits'
                tokens = engine.tokenizer.encode(prompt)
                result['teacher_logits'] = engine.teacher_logits(tokens, prefill_chunk_size=0)[0]['logits']
                result['chunk_logits'] = engine.teacher_logits(tokens, prefill_chunk_size=128)[0]['logits']
                for path in (args.baseline, args.reference):
                    if path is not None:
                        previous = json.loads(path.read_text())
                        for key in ('graphs', 'teacher_logits', 'chunk_logits'):
                            assert result[key] == previous[key], key
        def ids(responses):
            field = 'output_ids' if args.engine == 'sglang' else 'token_ids'
            tokens = [r[field] for r in responses]
            assert len(tokens) == concurrency and all(len(t) == 32 for t in tokens)
            if args.engine == 'sglang':
                assert all(r['meta_info']['prompt_tokens'] == input_count for r in responses)
            return tokens
        if args.diagnose:
            clear()
            result['responses'] = engine.generate([prompt]*concurrency,
                sampling_params={'temperature':0,'max_new_tokens':32,'ignore_eos':True},
                return_logprob=True, top_logprobs_num=2)
            result['tokens'] = ids(result['responses'])
            result['passed'] = True
            return
        result['initial_clear'] = clear()
        result['warmup_tokens'] = ids(generate())
        result['warmup_clear'] = clear()
        result['idle_memory_mib'] = memory()
        if args.mode == 'load':
            before_counters = dict(counters)
            before_hits = engine.scheduler.prefix.hit_tokens if args.profile_scheduler else 0
            started = time.perf_counter()
            responses = generate()
            result['generation_seconds'] = time.perf_counter() - started
            if args.profile_scheduler:
                result['scheduler_profile'] = {k:v-before_counters.get(k,0) for k,v in counters.items()}
                result['scheduler_profile']['prefix_hit_tokens'] = engine.scheduler.prefix.hit_tokens-before_hits
            result['tokens_per_second'] = concurrency*32 / result['generation_seconds']
            result['tokens'] = ids(responses)
            result['responses'] = responses
            saved = json.loads(args.reference.read_text())
            result['output_checks'] = dict(measured_matches_warmup=result['tokens']==result['warmup_tokens'],
                warmup_matches_save=result['warmup_tokens']==saved['warmup_tokens'],
                measured_matches_save=result['tokens']==saved['warmup_tokens'])
            result['after_memory_mib'] = memory()
            if args.engine=='ember' and args.long_context:result['after_kv']=engine.kv_memory()
            result['final_clear'] = clear()
            result['trimmed_memory_mib'] = memory()
        result['passed'] = all(result.get('output_checks',{}).values())
    finally:
        if engine is not None:
            engine.shutdown() if args.engine == 'sglang' else engine.close()
        (output/'summary.json').write_text(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
