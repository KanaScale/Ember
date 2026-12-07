"""Short experiment-only Nsight/cProfile window on the retained LOAD path."""
import cProfile
import io
import os
from pathlib import Path
import pstats

from greedy_profile import Profile as BaseProfile


class Profile(BaseProfile):
    def __init__(self,prefill,graphs,rank,collective):
        super().__init__(prefill,graphs,rank,collective)
        import torch
        self.tracing = False
        profiler = cProfile.Profile()

        def wrap(owner,name,label):
            original = getattr(owner,name)
            def call(*args,**kwargs):
                if not self.tracing:return original(*args,**kwargs)
                torch.cuda.nvtx.range_push(label)
                try:return original(*args,**kwargs)
                finally:torch.cuda.nvtx.range_pop()
            setattr(owner,name,call)

        wrap(prefill.attention,'plan_batch','prefill_plan')
        wrap(prefill.attention,'run','attention_run')
        wrap(prefill.cache,'write','kv_write')
        wrap(collective,'linear_reduce','row_gemm_reduce')
        wrap(collective,'_finish_reduce','reduce_finish')
        for layer in prefill.model.model.layers:
            wrap(layer.self_attn,'_qkv','qkv')
            wrap(layer.self_attn.q_norm,'forward','q_norm')
            wrap(layer.self_attn.k_norm,'forward','k_norm')
            wrap(layer.self_attn,'_rope','rope')
            wrap(layer.mlp,'forward','mlp')
        original = prefill.batch

        def batch(*args,**kwargs):
            index = len(self.rows)
            if self.active and index==20:
                collective.stream.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                self.tracing = True
                profiler.enable()
            if self.tracing:torch.cuda.nvtx.range_push(f'prefill_{index}')
            result = original(*args,**kwargs)
            if self.tracing:torch.cuda.nvtx.range_pop()
            if self.active and index==35:
                profiler.disable()
                self.tracing = False
                collective.stream.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                root = Path(os.environ['PREFILL_TRACE_OUTPUT'])
                profiler.dump_stats(str(root/f'rank{rank}.pstats'))
                text = io.StringIO()
                pstats.Stats(profiler,stream=text).sort_stats('cumtime').print_stats(60)
                (root/f'rank{rank}-cpu.txt').write_text(text.getvalue())
            return result
        prefill.batch = batch
