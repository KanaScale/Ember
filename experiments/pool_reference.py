"""Independent CPU references for real embedding and reranking checkpoints."""
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, __version__
from ember.distributed.text_worker import TextWorker
from ember.execution.text_protocol import TextConfig

QUERY = 'What is the capital of France?'
DOCS = ['Water freezes at zero degrees Celsius.', 'Paris is the capital of France.',
        'Beijing is the capital of China.', 'France is in Europe.']
TASK = 'Given a web search query, retrieve relevant passages that answer the query'


@torch.inference_mode()
def verify(root, task):
    embed = task == 'embed'
    path = root/('Qwen3-Embedding-0.6B' if embed else 'Qwen3-Reranker-0.6B')
    tok = AutoTokenizer.from_pretrained(path, padding_side='left', local_files_only=True)
    cls = AutoModel if embed else AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.float32, local_files_only=True, attn_implementation='eager').eval()
    e = TextWorker(TextConfig(str(path), task, device='cpu', dtype='float32', max_context=128, max_batch=3))
    try:
        if embed:
            texts = [f'Instruct: {TASK}\nQuery: {QUERY}', *DOCS]
            body = dict(input=texts)
            inputs = tok(texts, padding=True, return_tensors='pt')
            last = model(**inputs, use_cache=False).last_hidden_state[:, -1]
            ref = torch.nn.functional.normalize(last)
            result = e.submit_task(body).result()
            got = torch.tensor([item['embedding'] for item in result['data']])
            assert [item['index'] for item in result['data']] == list(range(len(texts)))
            scores, targets = got[1:]@got[0], ref[1:]@ref[0]
            torch.testing.assert_close(got.norm(dim=1), torch.ones(len(texts)))
        else:
            docs = [*DOCS, 'Weather ' * 200]
            body = dict(query=QUERY, documents=docs)
            prefix = tok.encode('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n', add_special_tokens=False)
            suffix = tok.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False)
            pairs = [f'<Instruct>: {TASK}\n<Query>: {QUERY}\n<Document>: {d}' for d in docs]
            rows = tok(pairs, truncation=True, max_length=128-len(prefix)-len(suffix))['input_ids']
            inputs = tok.pad({'input_ids': [prefix+r+suffix for r in rows]}, padding=True, return_tensors='pt')
            logits = model(**inputs, use_cache=False).logits[:, -1].float()
            targets = ref = logits[:, tok.convert_tokens_to_ids(['no','yes'])].softmax(-1)[:, 1]
            result = e.submit_task(body).result()
            scores = got = torch.tensor([r['relevance_score'] for r in sorted(result['results'], key=lambda r:r['index'])])
        assert [list(r) for r in e.tokenizer.prepare(body)] == [ids[mask.bool()].tolist() for ids, mask in
                                                              zip(inputs.input_ids, inputs.attention_mask)]
        torch.testing.assert_close(got, ref, rtol=2e-4, atol=1e-5)
        assert torch.equal(scores.argsort(descending=True), targets.argsort(descending=True))
        assert scores.argmax().item() == 1
        return dict(model=path.name, dtype='float32', device='cpu', torch=torch.__version__,
                    transformers=__version__, lengths=inputs.attention_mask.sum(1).tolist(),
                    shape=list(ref.shape), max_abs=(got-ref).abs().max().item(), reference=targets.tolist(),
                    actual=scores.tolist(), order=scores.argsort(descending=True).tolist())
    finally:
        e.close()


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1]), sys.argv[2]), indent=2))
