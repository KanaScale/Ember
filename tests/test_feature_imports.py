"""Activation boundaries need fresh interpreters, independent of pytest import order."""
import os
import subprocess
import sys
import textwrap

import pytest


def child(source):
    subprocess.run([sys.executable, '-B', '-c', textwrap.dedent(source)],
                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, check=True)


@pytest.mark.parametrize('module', ['ember.distributed.engine', 'ember.distributed.worker',
                                    'ember.models.adapter', 'ember.execution.startup'])
def test_import_boundary(module):
    child(f"""
        import importlib, sys
        importlib.import_module({module!r})
        forbidden = ('torch', 'triton', 'flashinfer', 'transformers', 'torchvision',
                     'ember.models.expert_parallel', 'ember.models.qwen3_moe',
                     'ember.execution.moe_aot', 'ember.weights.expert_slices', 'ember.vision', 'ember.models.visual_tokens',
                     'ember.models.weight_only', 'ember.models.w8a8_kernel', 'ember.cache.layer_attention', 'ember.cache.window_plan', 'ember.cache.window_memory', 'ember.cache.window_schedule', 'ember.cache.recurrent', 'ember.scheduling.recurrent', 'ember.models.gated_delta', 'ember.models.qwen3_5',
                     'ember.execution.expert_trace','ember.execution.expert_traffic','ember.execution.expert_placement','ember.scheduling.mtp_sampling',
                     'ember.distributed.attention_groups','ember.execution.context_packet',
                     'ember.distributed.hybrid_group','ember.weights.hybrid_slices','ember.execution.hybrid_chat',
                     'ember.distributed.releases','ember.cache.external_prefix','jinja2','ember.distributed.draft_group','ember.distributed.visual_group',
               'ember.models.mtp', 'ember.scheduling.rejection', 'ember.models.int8_experts',
               'ember.models.int8_expert_kernel', 'ember.weights.adapter_versions', 'ember.stream_output',
               'ember.models.dynamic_vision', 'ember.models.pooled_text', 'ember.execution.text_protocol', 'ember.execution.text_execution', 'ember.distributed.text_worker', 'ember.cache.latent', 'ember.cache.split_kv', 'ember.cache.transfer', 'ember.cache.transfer_worker', 'ember.cache.host_prefix', 'ember.distributed.routing', 'ember.distributed.disaggregated', 'ember.distributed.replica_pool', 'ember.models.minicpm3', 'ember.models.mla_prepare', 'ember.execution.mla_startup', 'ember.execution.split_image', 'ember.graphs.serial_prefill', 'ember.weights.quantize', 'ember.weights.lora',
                     'ember.scheduling.sampling', 'ember.scheduling.speculation', 'ember.execution.draft_lookup', 'ember.scheduling.constraints',
                     'ember.execution.score_rows', 'ember.execution.score_buffer', 'ember.execution.device_sampling', 'ember.weights.batched_lora',
                     'ember.weights.graph_lora', 'ember.weights.lora_kernel',
                     'ember.weights.adapter_control', 'ember.serving', 'xgrammar', 'jsonschema')
        assert not set(forbidden).intersection(sys.modules), set(forbidden).intersection(sys.modules)
    """)


def test_lora_layout_keeps_capture_dependencies_out_of_control_process():
    child("""
        import sys
        from ember.weights.graph_lora import graph_layout, validate_layout
        plans = {'a':dict(rank=2,slices={'q':(0,16,32)})}
        layout = graph_layout(plans)
        validate_layout(layout,plans)
        assert not {'torch','triton','ember.weights.batched_lora','ember.weights.lora_kernel'}.intersection(sys.modules)
    """)


def test_worker_configuration_does_not_import_adapters():
    child("""
        import sys
        from ember.distributed.config import ParallelConfig
        ParallelConfig(model='unused')
        assert 'ember.models.adapter' not in sys.modules
    """)


def test_dense_checkpoint_needs_no_optional_backend():
    child("""
        import sys, tempfile, torch
        from pathlib import Path
        from safetensors.torch import save_file
        from types import SimpleNamespace
        from ember.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
        from ember.models.dense_tp import load_dense_tp
        cfg = Qwen3Config(32, 16, 32, 1, 4, 2, 4, 1e-6, 10000., True, False)
        with tempfile.TemporaryDirectory() as tmp:
            save_file(dict(Qwen3ForCausalLM(cfg).named_parameters()), Path(tmp)/'model.safetensors')
            load_dense_tp(tmp, cfg, SimpleNamespace(rank=0, world_size=1), device='cpu')
        forbidden = ('ember.models.expert_parallel', 'ember.weights.expert_slices', 'ember.vision', 'ember.models.visual_tokens',
                     'ember.models.weight_only', 'ember.weights.quantize',
                     'ember.execution.moe_aot', 'ember.weights.lora', 'peft', 'torchvision')
        assert not set(forbidden).intersection(sys.modules), set(forbidden).intersection(sys.modules)
        assert not torch.cuda.is_initialized()
    """)


def test_planning_and_audit_do_not_pull_in_a_decoder():
    child("""
        import sys
        from ember.execution.startup import import_snapshot
        from ember.weights.lora import open_plan
        from ember.weights.projection import packed_parameter
        assert import_snapshot()['loaded'] == ['ember.weights.lora']
        assert not {'safetensors', 'ember.models.dense', 'ember.models.dense_tp'} & sys.modules.keys()
    """)
