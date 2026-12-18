"""Small deterministic CPU checkpoint, independent full-prefix reference logits."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers import __version__
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.cache.recurrent import RecurrentState
from ember.models.qwen3_5 import Qwen35Text
from ember.scheduling.recurrent import RecurrentScheduler
from ember.scheduling.scheduler import Request


@torch.inference_mode()
def verify():
    torch.manual_seed(38)
    cfg = Qwen3_5TextConfig(hidden_size=32, intermediate_size=48, vocab_size=64, head_dim=16,
        num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=4, linear_num_key_heads=1,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=4, layer_types=['linear_attention']*3+['full_attention'],
        tie_word_embeddings=True, rope_parameters=dict(rope_type='default', rope_theta=10000000,
        partial_rotary_factor=.5, mrope_section=[2, 1, 1], mrope_interleaved=True))
    cfg._attn_implementation = 'eager'
    ref = Qwen3_5ForCausalLM(cfg).eval()
    # Nonzero norm offsets, attention gates and recurrence exercise all paths.
    for name, t in ref.named_parameters():
        if 'norm.weight' in name and 'linear_attn' not in name:
            t.uniform_(-.15, .15)
        elif 'proj.weight' in name:
            t.normal_(std=.12)
    with TemporaryDirectory() as tmp:
        weights = {'model.language_model.'+k.removeprefix('model.'): v for k, v in ref.state_dict().items()
                   if k.startswith('model.')}
        save_file(weights, Path(tmp)/'model.safetensors')
        (Path(tmp)/'config.json').write_text(json.dumps(dict(text_config=cfg.to_dict())))
        model = Qwen35Text.from_directory(tmp, slots=2, checkpoints=4)
    state = RecurrentState(model.plan, 'cpu')
    s = RecurrentScheduler(state, max_batch=2, max_context=32, block_size=2, num_blocks=20)
    kv = PagedKVStore(CacheGeometry(model.full_layers, 20, 2, 1, 16), device='cpu', dtype=torch.float32)
    checks, errors, outputs, starts = 0, [], {}, {}

    def run(key, ids, slots, past):
        nonlocal checks
        r = s.get(key)
        starts.setdefault(key, len(past))
        history = (r.prompt_tokens+tuple(r.generated))[:len(past)] + tuple(ids)
        expected = ref(torch.tensor([history]), use_cache=False).logits[0, len(past):]
        actual = model.forward_chunk(key, torch.tensor(ids), torch.tensor(slots),
                    torch.tensor(past, dtype=torch.long), kv, state, all_logits=True)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=1e-5)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
        errors.append((expected-actual).abs().max().item())
        checks += expected.numel()
        return int(actual[-1].argmax())

    def drain():
        while s.has_work:
            p = s.plan_iteration(token_budget=6, chunk_size=2)
            assert p.token_count
            kv.copy_pages(p.copies)
            s.complete_copies(p.copies)
            sampled = {t.request_id: run(t.request_id, (t.token_id,), (t.write_slot,), t.context_slots[:-1])
                       for t in p.decode.tasks}
            completed = s.complete(p.decode, sampled)
            for c in p.prefills:
                token = run(c.request_id, c.token_ids, c.write_slots, c.past_slots)
                completed.extend(s.complete_chunk(c, token if c.sample else None))
            for r in completed:
                outputs[r.request_id] = r.generated
    prefix = (1, 2, 3, 4, 5)
    s.submit(Request('source', prefix, 1))
    drain()
    s.submit(Request('left', prefix+(6, 7, 8), 4))
    s.submit(Request('right', prefix+(9, 10), 4))
    drain()
    assert starts == {'source': 0, 'left': 5, 'right': 5}
    assert not state.live and s.cow_copies >= 2 and outputs['left'] != outputs['right']
    return dict(checkpoint='synthetic', layers=cfg.layer_types, seed=38, torch=torch.__version__,
                transformers=__version__, device='cpu', dtype='float32', checked_logits=checks,
                max_abs=max(errors), starts=starts, greedy=outputs, copies=s.cow_copies,
                prefix_hit_tokens=s.prefix.hit_tokens)


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
