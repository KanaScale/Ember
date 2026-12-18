"""CPU full-vocabulary comparison on a local Qwen3.5 text checkpoint."""
import json
import sys
from pathlib import Path
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig, AutoTokenizer, __version__
from safetensors import safe_open
from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.cache.recurrent import RecurrentState
from ember.models.qwen3_5 import Qwen35Text
from ember.scheduling.recurrent import RecurrentScheduler
from ember.scheduling.scheduler import Request


@torch.inference_mode()
def check(path):
    cfg = Qwen3_5TextConfig(**json.loads((path/'config.json').read_text())['text_config'])
    cfg._attn_implementation = 'eager'
    weights = {}
    for f in path.glob('*.safetensors'):
        with safe_open(f, framework='pt') as shard:
            for name in shard.keys():
                if name.startswith('model.language_model.'):
                    weights[name.replace('model.language_model.', 'model.')] = shard.get_tensor(name).float()
    weights['lm_head.weight'] = weights['model.embed_tokens.weight']
    # Construct on CPU so the reference RoPE buffers also have real values.
    ref = Qwen3_5ForCausalLM(cfg).eval()
    ref.load_state_dict(weights, strict=True, assign=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompt = tuple(tok.encode('The capital of France is'))
    native = Qwen35Text.from_directory(path, 2, 4)
    state = RecurrentState(native.plan, 'cpu')
    kv = PagedKVStore(CacheGeometry(native.full_layers, 40, 4, cfg.num_key_value_heads, cfg.head_dim),
                      device='cpu', dtype=torch.float32)
    sched = RecurrentScheduler(state, max_batch=2, block_size=4, num_blocks=40, max_context=64)
    starts, generated, errors = {}, {}, []
    def forward(key, ids, slots, past):
        r = sched.get(key)
        history = (r.prompt_tokens + tuple(r.generated))[:len(past)] + tuple(ids)
        starts.setdefault(key, len(past))
        target = ref(torch.tensor([history]), use_cache=False).logits[0, len(past):]
        actual = native.forward_chunk(key, torch.tensor(ids), torch.tensor(slots),
                    torch.tensor(past, dtype=torch.long), kv, state, all_logits=True)
        delta = (actual-target).abs()
        errors.append((delta.numel(), delta.max().item(), delta.sum().item()))
        assert torch.equal(target.argmax(-1), actual.argmax(-1)), (key, errors, target.argmax(-1), actual.argmax(-1))
        torch.testing.assert_close(actual, target, atol=1e-3, rtol=1e-4)
        return int(actual[-1].argmax())

    def drain():
        while sched.has_work:
            step = sched.plan_iteration(token_budget=6, chunk_size=3)
            assert step.token_count
            kv.copy_pages(step.copies)
            sched.complete_copies(step.copies)
            samples = {t.request_id: forward(t.request_id, (t.token_id,), (t.write_slot,), t.context_slots[:-1])
                       for t in step.decode.tasks}
            done = sched.complete(step.decode, samples)
            for c in step.prefills:
                token = forward(c.request_id, c.token_ids, c.write_slots, c.past_slots)
                done.extend(sched.complete_chunk(c, token if c.sample else None))
            for r in done:
                generated[r.request_id] = r.generated
    sched.submit(Request('stem', prompt, 1))
    drain()
    for key, suffix in [('left', ' Paris'), ('right', ' a city')]:
        sched.submit(Request(key, prompt + tuple(tok.encode(suffix)), 4))
    drain()
    assert starts['left'] == starts['right'] == len(prompt)
    # Removing only the reusable state forces a fresh prefill with KV still cached.
    state.saved.clear()
    sched.submit(Request('rebuild', prompt+tuple(tok.encode(' Paris')), 4))
    drain()
    assert starts['rebuild'] == 0 and generated['rebuild'] == generated['left'] and not state.live
    n = sum(x[0] for x in errors)
    return dict(model=path.name, torch=torch.__version__, transformers=__version__, dtype='float32',
                device='cpu', layers=cfg.num_hidden_layers, full=native.full_layers, logits=n,
                max_abs=max(x[1] for x in errors), mean_abs=sum(x[2] for x in errors)/n,
                starts=starts, greedy=generated, hits=sched.prefix.hit_tokens, cow=sched.cow_copies)


if __name__ == '__main__':
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
