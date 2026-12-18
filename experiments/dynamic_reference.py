"""Qwen3.5 dynamic image reference. Only this test imports the HF model."""
import json
from io import BytesIO
from pathlib import Path
import sys
import torch

from ember.execution.text_protocol import TextConfig, TextCodec
from ember.cache.recurrent import RecurrentState
from ember.cache.kv_cache import CacheGeometry, PagedKVStore
from ember.models.dynamic_vision import DynamicVision, extract
from ember.models.qwen3_5 import Qwen35Text


def examples():
    root = Path('experiments/runs')
    return [(root/'precision-20261216/pictures/red.png').read_bytes(),
            (root/'features-20261216/blue.png').read_bytes()]


def question(n):
    return '<|im_start|>user\n'+'<image>'*n+'What is the main color of the first image? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


@torch.inference_mode()
def check(root):
    from PIL import Image
    from transformers import Qwen3_5ForConditionalGeneration, AutoImageProcessor, __version__
    cfg = TextConfig(str(root),'hybrid',256,2,device='cpu',dtype='float32',vision_cache_mib=2)
    codec = TextCodec(cfg)
    model = Qwen35Text.from_directory(root,2)
    vision = DynamicVision(cfg,codec,model)
    raw = examples()
    job = vision.plan(question(2),raw,4)
    processor = AutoImageProcessor.from_pretrained(root,local_files_only=True)
    batch = processor(images=[Image.open(BytesIO(r)).convert('RGB') for r in raw],return_tensors='pt')
    pixels = torch.cat([extract(data,h,w,vision.settings) for _,_,data,h,w in job.spans])
    diff = (batch.pixel_values-pixels).abs().max().item()
    print('patch error',diff,file=sys.stderr,flush=True)
    assert diff < 1e-5
    vision.bind(job, lambda:False)
    ref = Qwen3_5ForConditionalGeneration.from_pretrained(root,local_files_only=True,
            dtype=torch.float32,attn_implementation='eager').eval()
    target = ref.model.visual(batch.pixel_values,grid_thw=batch.image_grid_thw).pooler_output
    actual = torch.cat([v for _,v in job.spans])
    fe = (actual-target).abs().max().item()
    print('features',fe,file=sys.stderr,flush=True)
    torch.testing.assert_close(actual,target,atol=5e-4,rtol=3e-4)
    ids = torch.tensor([job.ids])
    types = (ids == vision.raw['image_token_id']).long()
    positions, offset = ref.model.get_rope_index(input_ids=ids,mm_token_type_ids=types,
                                                 image_grid_thw=batch.image_grid_thw)
    assert torch.equal(positions[:,0].T,torch.tensor(job.positions)) and offset.item()==job.delta
    logits = ref(input_ids=ids,mm_token_type_ids=types,**batch,use_cache=False,logits_to_keep=1).logits[0,-1]
    state = RecurrentState(model.plan, 'cpu')
    state.acquire(0)
    kv = PagedKVStore(CacheGeometry(model.full_layers, 18, 16, 2, 256),device='cpu',dtype=torch.float32)
    x = model.embed[ids[0]].clone()
    for start,rows in job.spans:
        x[start:start+len(rows)] = rows
    pos = torch.tensor(job.positions)
    for begin in range(0,len(x),32):
        end = min(begin+32,len(x))
        answer = model.visual_chunk(0,x[begin:end],pos[begin:end],torch.arange(16+begin,16+end),
                                    torch.arange(16,16+begin),kv,state)
    err = (answer-logits).abs().max().item()
    print('logits',err,int(answer.argmax()),int(logits.argmax()),file=sys.stderr)
    assert answer.argmax()==logits.argmax()
    torch.testing.assert_close(answer,logits,atol=2e-3,rtol=1e-4)
    return dict(model=root.name,torch=str(torch.__version__),transformers=__version__,device='cpu',dtype='float32',
                input_tokens=len(job.ids),grid=batch.image_grid_thw.tolist(),delta=job.delta,
                visual_tokens=[len(v) for _,v in job.spans],patch_max=diff,feature_max=fe,logits_max=err,
                greedy=int(answer.argmax()),text=codec.decode([int(answer.argmax())]))


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
