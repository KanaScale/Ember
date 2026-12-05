"""One offline Engine API measurement with unmodified SGLang/Foundry imports."""
import argparse
import json
import sys
import time
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',required=True)
    parser.add_argument('--mode',choices=('save','load'),required=True)
    parser.add_argument('--config',required=True)
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--log',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    args.output.mkdir()
    fixture=json.loads(args.fixture.read_text())
    prompt=fixture['prompts'][0]
    # Resolve the lazy import before the constructor timer, matching Ember's
    # already-imported TensorParallelEngine constructor boundary.
    imported=time.perf_counter()
    from sglang.srt.entrypoints.engine import Engine
    import sglang
    import foundry
    from transformers import AutoTokenizer
    engine_class=Engine
    import_seconds=time.perf_counter()-imported
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    assert tokenizer.encode(prompt)==fixture['inputs'][0] and len(fixture['inputs'][0])==25
    result=dict(passed=False,mode=args.mode,import_seconds_excluded=import_seconds,
        sglang_path=sglang.__file__,foundry_path=foundry.__file__,prompt=prompt,input_ids=fixture['inputs'][0],
        measurement='h20 perf_counter, constructor-to-ready; blocking generate completion, no HTTP')
    engine=None
    try:
        started=time.perf_counter()
        engine=engine_class(model_path=args.model,tp_size=4,dtype='bfloat16',
            context_length=64,max_running_requests=16,max_total_tokens=640,mem_fraction_static=0.6,
            disable_radix_cache=True,chunked_prefill_size=128,attention_backend='flashinfer',
            cuda_graph_backend_decode='full',cuda_graph_backend_prefill='disabled',
            cuda_graph_max_bs_decode=16,cuda_graph_bs_decode=[1,2,4,8,16],
            enforce_disable_flashinfer_allreduce_fusion=True,cuda_graph_persistence=args.mode,
            cuda_graph_persistence_config=args.config,random_seed=0,log_level='info')
        result['startup_seconds']=time.perf_counter()-started
        resolved=engine.server_args.resolved_dict()
        result['resolved_args']=resolved
        assert resolved['disable_custom_all_reduce'] is True
        assert resolved['enable_torch_symm_mem'] is True
        logs=args.log.read_text()
        assert 'continuing natively' not in logs and '[Ember TP4' not in logs
        if args.mode=='load':
            assert logs.count('Loaded 5 SGLang graphs')==4
        assert not any(k=='ember' or k.startswith('ember.') for k in sys.modules)
        params=dict(temperature=0,max_new_tokens=32,ignore_eos=True)
        warm=engine.generate(prompt,sampling_params=params)
        result['warmup']=warm
        assert len(warm['output_ids'])==32 and warm['meta_info']['prompt_tokens']==25
        if args.reference:
            saved=json.loads(args.reference.read_text())
            assert warm['output_ids']==saved['warmup']['output_ids']
        if args.mode=='load':
            started=time.perf_counter()
            measured=engine.generate(prompt,sampling_params=params)
            elapsed=time.perf_counter()-started
            result['measurement_result']=dict(seconds=elapsed,output_tokens_per_second=32/elapsed,
                                               response=measured)
            assert len(measured['output_ids'])==32
            assert measured['output_ids']==warm['output_ids']
        result['passed']=True
    finally:
        if engine is not None:engine.shutdown()
        (args.output/'summary.json').write_text(json.dumps(result,indent=2,default=str))


if __name__=='__main__':
    main()
