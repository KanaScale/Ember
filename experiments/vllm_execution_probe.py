"""Observe real vLLM prefill/decode/mixed execution before performance work.

Single GPU, synchronous in-process engine and fixed scheduling. Synchronization
around forward is diagnostic; these timings are not serving latency. The
uncompiled arm enters Qwen3Model's existing do_not_compile branch without
changing compilation configuration or writing installed source files.
"""
import argparse
import faulthandler
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import traceback


DECORATORS_SHA = '3a5b3042fd83c319800c1883e8cefa6b83554266d609d4dcae79c6e552c281df'
RUNNER_SHA = '6c92ded8468f44d6df863a617ce588f132fa6df7031feecc0cc421702a41610e'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--arm', choices=('compiled', 'uncompiled', 'shared-graphs'), required=True)
    p.add_argument('--mode', choices=('native', 'save', 'load'), default='native')
    p.add_argument('--foundry-config', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--claim-id', required=True)
    p.add_argument('--gpu', required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('output must be new')
    if (args.mode != 'native') != bool(args.foundry_config):
        p.error('SAVE/LOAD requires --foundry-config; native forbids it')
    if args.mode == 'load':
        from experiments.vllm_archive_preflight import check_load_config
        check_load_config(args.foundry_config)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, VLLM_USE_V2_MODEL_RUNNER='0',
                      VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    from experiments.run_sglang_custom_ar_screen import allocation
    if os.environ.get('EMBER_FOUNDRY_REEXEC') != '1':
        allocation(args.claim_id, [args.gpu], 'claim')
    from ember.persistence import ensure_foundry_hook
    ensure_foundry_hook(args.mode, 'experiments.vllm_execution_probe')
    # The shared-graph arm must initialize the compiled path on LOAD too;
    # only the graph-external branch changes after restoration is complete.
    os.environ['EMBER_VLLM_LOAD_COMPILE'] = '0' if args.arm == 'uncompiled' else '1'
    import torch
    import vllm
    import vllm.compilation.decorators as decorators
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.forward_context import get_forward_context
    from vllm import LLM, SamplingParams
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.compilation.counter import compilation_counter

    def graph_inventory():
        entries = []
        for wrapper in CUDAGraphWrapper._all_instances:
            for descriptor, entry in wrapper.concrete_cudagraph_entries.items():
                if entry.cudagraph is not None:
                    entries.append(dict(wrapper_id=id(wrapper), descriptor=repr(descriptor),
                                        graph_id=id(entry.cudagraph),
                                        graph_type=type(entry.cudagraph).__module__ + '.' +
                                        type(entry.cudagraph).__qualname__))
        return dict(capture_counter=compilation_counter.num_cudagraph_captured,
                    entries=sorted(entries, key=lambda item: (item['wrapper_id'], item['descriptor'])))

    fingerprints = {}
    for obj, expected in ((decorators, DECORATORS_SHA), (GPUModelRunner, RUNNER_SHA)):
        file = Path(inspect.getfile(obj))
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != expected:
            from experiments.prepare_vllm_compile_probe import OLD, NEW
            canonical = file.read_text().replace(NEW, OLD).encode()
            if obj is not decorators or hashlib.sha256(canonical).hexdigest() != expected:
                raise RuntimeError(f'unqualified source {file}: {actual}')
        fingerprints[str(file)] = actual
    result = dict(arm=args.arm, mode=args.mode, claim_id=args.claim_id, gpu=args.gpu, passed=False,
                  vllm_module=vllm.__file__, torch_version=torch.__version__,
                  source_sha256=fingerprints, steps=[], requests={})
    output_log = args.output.with_suffix('.steps.jsonl')
    if output_log.exists():
        p.error('step log must also be new')
    output_log.parent.mkdir(parents=True, exist_ok=True)
    original_ignore = decorators._should_ignore_torch_compile
    original_execute, original_forward = GPUModelRunner.execute_model, GPUModelRunner._model_forward
    phase = 'startup'
    runtime_uncompiled = False

    def ignore(cls):
        return (args.arm == 'uncompiled' and cls.__name__ == 'Qwen3Model') or original_ignore(cls)

    def execute(self, scheduler_output, *a, **kw):
        self._ember_probe_scheduled = dict(scheduler_output.num_scheduled_tokens)
        try:
            return original_execute(self, scheduler_output, *a, **kw)
        finally:
            del self._ember_probe_scheduled

    def forward(self, *a, **kw):
        scheduled = getattr(self, '_ember_probe_scheduled', None)
        if not scheduled:
            return original_forward(self, *a, **kw)
        batch = self.input_batch
        requests = []
        for i, rid in enumerate(batch.req_ids):
            computed = int(batch.num_computed_tokens_cpu[i])
            prompt = int(batch.num_prompt_tokens[i])
            requests.append(dict(id=rid, scheduled=int(scheduled[rid]),
                                 computed=computed, prompt=prompt,
                                 kind='prefill' if computed < prompt else 'decode'))
        kinds = {r['kind'] for r in requests}
        kind = 'mixed' if len(kinds) > 1 else next(iter(kinds))
        ctx = get_forward_context()
        if args.arm == 'shared-graphs':
            for _, mod in self.model.named_modules():
                if type(mod).__name__ == 'Qwen3Model':
                    mod.do_not_compile = runtime_uncompiled
        flags = [(name, bool(mod.do_not_compile)) for name, mod in self.model.named_modules()
                 if hasattr(mod, 'do_not_compile')]
        row = dict(phase=phase, kind=kind, requests=requests,
                   cudagraph_mode=ctx.cudagraph_runtime_mode.name, compile_flags=flags)
        with args.output.with_suffix('.forward-entry.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = original_forward(self, *a, **kw)
        torch.cuda.synchronize()
        row['synchronized_forward_ms'] = (time.perf_counter() - start) * 1000
        result['steps'].append(row)
        with output_log.open('a') as f:
            f.write(json.dumps(row) + '\n')
        return value

    decorators._should_ignore_torch_compile = ignore
    GPUModelRunner.execute_model, GPUModelRunner._model_forward = execute, forward
    llm = None
    try:
        compilation = {'mode': 3, 'cudagraph_mode': 'FULL_DECODE_ONLY',
                       'cudagraph_capture_sizes': [1, 2, 4, 8], 'cudagraph_num_of_warmups': 0}
        if args.foundry_config:
            compilation['graph_extension_config_path'] = str(args.foundry_config)
        started = time.perf_counter()
        llm = LLM(model=args.model, dtype='bfloat16', tensor_parallel_size=1,
                  distributed_executor_backend='uni', max_model_len=256,
                  max_num_seqs=8, max_num_batched_tokens=64, gpu_memory_utilization=0.20,
                  enable_prefix_caching=False, enable_chunked_prefill=True,
                  enforce_eager=False, attention_config={'backend': 'FLASH_ATTN'},
                  compilation_config=compilation,
                  seed=123, trust_remote_code=False)
        result['ready_seconds'] = time.perf_counter() - started
        if args.mode != 'native':
            import foundry
            from vllm.compilation.foundry_shim import get_graph_extension_mode
            active_mode = get_graph_extension_mode().value
            result.update(foundry_module=foundry.__file__, foundry_active_mode=active_mode)
            if active_mode != args.mode:
                raise RuntimeError(f'Foundry mode fallback: {active_mode}')
        engine = llm.llm_engine
        tokenizer = llm.get_tokenizer()
        unit = tokenizer.encode('Explain how a compiler transforms source code into machine instructions. ',
                                add_special_tokens=False)
        prompts = {'short': (unit * 2)[:16], 'long': (unit * 20)[:128]}
        params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
        faulthandler.dump_traceback_later(30, repeat=False)
        sequence = ['compiled', 'uncompiled', 'uncompiled', 'compiled'] if args.arm == 'shared-graphs' else [args.arm] * 2
        result['sequence'] = sequence
        if args.arm == 'shared-graphs':
            result['graph_inventory_before'] = graph_inventory()
            result['graph_inventory_after_rounds'] = []
            if not result['graph_inventory_before']['entries']:
                raise RuntimeError('no concrete graphs for the shared-graph comparison')
        for repeat, selected in enumerate(sequence):
            runtime_uncompiled = selected == 'uncompiled'
            phase = f'round-{repeat}-{selected}' if args.arm == 'shared-graphs' else f'round-{repeat}'
            short_id, long_id = f'{phase}-short', f'{phase}-long'
            engine.add_request(short_id, {'prompt_token_ids': prompts['short']}, params)
            outputs = []
            # Two synchronous iterations establish decode before a long prompt
            # arrives. Subsequent chunked steps must contain both request kinds.
            outputs.extend(engine.step())
            outputs.extend(engine.step())
            engine.add_request(long_id, {'prompt_token_ids': prompts['long']}, params)
            steps = 0
            while engine.has_unfinished_requests():
                outputs.extend(engine.step())
                steps += 1
                if steps > 64:
                    raise RuntimeError('bounded workload failed to finish')
            for out in outputs:
                if out.finished:
                    result['requests'][out.request_id] = dict(
                        tokens=list(out.outputs[0].token_ids), finish_reason=out.outputs[0].finish_reason)
            if args.arm == 'shared-graphs':
                snapshot = graph_inventory()
                result['graph_inventory_after_rounds'].append(snapshot)
                if snapshot != result['graph_inventory_before']:
                    raise RuntimeError('shared-graph comparison changed graph identities or capture count')
        observed = {s['kind'] for s in result['steps']}
        if observed != {'prefill', 'decode', 'mixed'}:
            raise RuntimeError(f'missing planned execution shape: {observed}')
        if len(result['requests']) != 2 * len(sequence) or any(len(v['tokens']) != 16 for v in result['requests'].values()):
            raise RuntimeError('not all requests completed the exact output length')
        expected = args.arm == 'uncompiled'
        for step in result['steps']:
            expected = step['phase'].endswith('-uncompiled') if args.arm == 'shared-graphs' else args.arm == 'uncompiled'
            flags = [flag for _, flag in step['compile_flags']]
            if not flags or any(flag != expected for flag in flags):
                raise RuntimeError(f'compile arm not active: {set(flags)}')
        result['passed'] = True
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    finally:
        faulthandler.cancel_dump_traceback_later()
        decorators._should_ignore_torch_compile = original_ignore
        GPUModelRunner.execute_model, GPUModelRunner._model_forward = original_execute, original_forward
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('arm', 'passed')}))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
