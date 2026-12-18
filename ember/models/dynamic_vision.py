"""Qwen3.5 still images. Each deployment owns a byte-bounded feature cache."""
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path



def image_shape(height, width, factor, limits):
    if min(height,width)<1 or max(height,width)>200*min(height,width) or height*width>32_000_000:
        raise ValueError('unsupported image dimensions')
    h, w = [round(size/factor)*factor for size in (height,width)]
    low, high = limits['shortest_edge'], limits['longest_edge']
    if h*w > high:
        scale = math.sqrt(high/(height*width))
        h, w = [max(1,math.floor(size*scale/factor))*factor for size in (height,width)]
    elif h*w < low:
        scale = math.sqrt(low/(height*width))
        h, w = [math.ceil(size*scale/factor)*factor for size in (height,width)]
    return h, w


def extract(raw, height, width, settings):
    import torch
    from torch.nn import functional as F
    from PIL import Image
    with Image.open(BytesIO(raw)) as source:
        rgb = source.convert('RGB')
    x = torch.frombuffer(bytearray(rgb.tobytes()),dtype=torch.uint8).view(rgb.height,rgb.width,3)
    x = x.permute(2,0,1)[None]
    if (rgb.height,rgb.width) != (height,width):
        x = F.interpolate(x, (height,width), mode='bicubic', align_corners=False, antialias=True)
    x = (x/255 - torch.tensor(settings['image_mean'])[:,None,None])/torch.tensor(settings['image_std'])[:,None,None]
    p, m, t = (settings[k] for k in ('patch_size','merge_size','temporal_patch_size'))
    blocks = x.reshape(3,height//p//m,m,p,width//p//m,m,p).permute(1,4,2,5,0,3,6)
    return blocks.reshape(-1,3,1,p,p).expand(-1,-1,t,-1,-1).reshape(-1,3*t*p*p)


def encode(patches, h, w, weights, config):
    import torch
    from torch.nn import functional as F
    from .dense import _rotate_half
    m = config['spatial_merge_size']
    d, heads = config['hidden_size'], config['num_heads']
    def linear(x, key):
        weight,bias=weights[key+'.weight'],weights[key+'.bias']
        if key=='patch_embed.proj':
            weight=weight.flatten(1)
        # Preserve the single-image GEMM geometry (and accumulation order).
        # Attention, positions, normalizations and activation remain batched.
        if x.ndim==3:
            return torch.stack([F.linear(row,weight,bias) for row in x.unbind()])
        return F.linear(x,weight,bias)
    def norm(x, key):
        return F.layer_norm(x,(d,),weights[key+'.weight'],weights[key+'.bias'],1e-6)
    def merged(t):
        return t.reshape(h//m,m,w//m,m,-1).transpose(1,2).reshape(h*w,-1)
    x = linear(patches,'patch_embed.proj')
    side = math.isqrt(config['num_position_embeddings'])
    grid = weights['pos_embed.weight'].view(side,side,d).permute(2,0,1)[None]
    pos = F.interpolate(grid, (h,w), mode='bilinear', align_corners=True)
    x = x + merged(pos[0].permute(1,2,0))
    coords = torch.stack(torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),
                                       indexing='ij'),dim=-1)
    spatial = d//heads//2
    theta = config.get('rope_parameters', {}).get('rope_theta', 10000.)
    freq = 1/(theta**(torch.arange(0,spatial,2,device=x.device).float()/spatial))
    angles = (merged(coords)[...,None]*freq).flatten(1).repeat(1,2)[:,None]
    cos, sin = angles.cos(), angles.sin()
    for i in range(config['depth']):
        base = f'blocks.{i}.'
        qkv = linear(norm(x,base+'norm1'),base+'attn.qkv').view(-1,h*w,3,heads,d//heads)
        q, k, v = qkv.unbind(2)
        q, k = [r*cos + _rotate_half(r)*sin for r in (q,k)]
        y = F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
        x = x + linear(y.transpose(1,2).reshape_as(x),base+'attn.proj')
        z = linear(norm(x,base+'norm2'),base+'mlp.linear_fc1')
        x = x + linear(F.gelu(z,approximate='tanh'),base+'mlp.linear_fc2')
    x = norm(x,'merger.norm').reshape(*x.shape[:-2],-1,m*m*d)
    return linear(F.gelu(linear(x,'merger.linear_fc1')), 'merger.linear_fc2')


@dataclass
class VisualPrompt:
    ids: tuple
    positions: list
    spans: list
    namespace: str
    delta: int
    tokens: int

    def scoped(self,salt):
        # Separate image-feature hits and in-batch deduplication across cache namespaces.
        from dataclasses import replace
        prefix=sha256(salt.encode()).digest()
        return replace(self,spans=[(offset,sha256(prefix+key).digest(),raw,h,w)
                                  for offset,key,raw,h,w in self.spans])

    def chunk(self, plan, execution):
        import torch
        from torch.nn import functional as F
        model = execution.model
        start, n = plan.start, len(plan.token_ids)
        device = model.embed.device
        positions = self.positions[start:start+n]
        # A retracted request may have generated text beyond the prompt.
        positions = positions + [(i+self.delta,)*3 for i in range(start+len(positions), start+n)]
        def tensor(values):
            return torch.tensor(values,device=device,dtype=torch.long)
        hidden = F.embedding(tensor(plan.token_ids),model.embed)
        for offset, features in self.spans:
            a, b = max(start,offset), min(start+n,offset+len(features))
            if b>a:
                hidden[a-start:b-start].copy_(features[a-offset:b-offset])
        logits = model.visual_chunk(plan.request_id,hidden,tensor(positions),tensor(plan.write_slots),
                                    tensor(plan.past_slots),execution.cache,execution.state)
        return int(logits.argmax()) if plan.sample else None


class VisionPlan:
    def __init__(self,config,codec):
        self.codec = codec
        root = Path(config.model)
        self.settings = json.loads((root/'preprocessor_config.json').read_text())
        self.raw = json.loads((root/'config.json').read_text())
        self.cfg = self.raw['vision_config']
        self.limit = config.vision_cache_mib*2**20
        self.batching = os.environ.get('EMBER_VISION_BATCH','1')!='0'
        self.text_first = os.environ.get('EMBER_VISION_TEXT_FIRST','1')!='0'
        self.budget = config.vision_token_budget or config.max_batch*config.max_context
        self.active = self.peak = self.deferrals = 0

    def admit(self, visual):
        if self.active+visual.tokens>self.budget:
            self.deferrals += 1
            return False
        self.active += visual.tokens
        self.peak = max(self.active,self.peak)
        return True

    def release(self, visual):
        self.active -= visual.tokens
        visual.spans.clear()

    def plan(self, prompt, images, count):
        from PIL import Image
        parts = prompt.split('<image>')
        if len(parts)!=len(images)+1 or not images or count<1:
            raise ValueError('supply one <image> marker per image')
        p, m = self.settings['patch_size'], self.settings['merge_size']
        ids, positions, spans = [], [], []
        digest = sha256()
        pos = tokens = 0
        def text(values):
            nonlocal pos
            ids.extend(values)
            positions.extend((i,i,i) for i in range(pos,pos+len(values)))
            pos += len(values)
        for i, part in enumerate(parts):
            if i:
                raw = images[i-1]
                try:
                    with Image.open(BytesIO(raw)) as src:
                        height,width = image_shape(src.height,src.width,p*m,self.settings['size'])
                except (OSError, Image.DecompressionBombError) as exc:
                    raise ValueError('invalid image') from exc
                h,w = height//(p*m),width//(p*m)
                tokens += h*w
                if tokens>getattr(self,'budget',self.codec.limit):
                    raise ValueError('image token budget exceeded')
                text([self.raw['vision_start_token_id']])
                if min(h,w)<1 or len(ids)+h*w+count > self.codec.limit:
                    raise ValueError('image exceeds model context')
                key = sha256(raw).digest()
                digest.update(key)
                spans.append((len(ids),key,raw,height,width))
                ids.extend([self.raw['image_token_id']]*(h*w))
                positions.extend((pos,pos+y,pos+x) for y in range(h) for x in range(w))
                pos += max(h,w)
                text([self.raw['vision_end_token_id']])
            text(self.codec.encode(part,False))
        if len(ids)+count-1 > self.codec.limit:
            raise ValueError('multimodal context exceeded')
        # Include image offsets in case ordinary text spells a vision special token.
        digest.update(str([s[0] for s in spans]).encode())
        return VisualPrompt(tuple(ids),positions,spans,'visual:'+digest.hexdigest(),pos-len(ids),tokens)


class DynamicVision(VisionPlan):
    calls = shared = widest = 0
    def __init__(self, config, codec, model):
        import torch
        from safetensors import safe_open
        super().__init__(config,codec)
        root=Path(config.model)
        self.cache = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0
        self.device, self.dtype = model.embed.device, model.embed.dtype
        self.weights = {}
        for file in sorted(root.glob('*.safetensors')):
            with safe_open(file,framework='pt') as f:
                for name in f.keys():
                    if name.startswith('model.visual.'):
                        self.weights[name.removeprefix('model.visual.')] = f.get_tensor(name).to(
                            device=self.device,dtype=torch.float32)
        if 'pos_embed.weight' not in self.weights or self.cfg.get('deepstack_visual_indexes'):
            raise ValueError('expected Qwen3.5 vision tower without deepstack')
        self.weight_bytes = sum(w.nbytes for w in self.weights.values())

    def report(self):
        return dict(encoder_calls=self.calls,shared=self.shared,max_batch=self.widest,
                    batching=self.batching,active_tokens=self.active,peak_tokens=self.peak,budget=self.budget,deferrals=self.deferrals,
                    hits=self.hits, misses=self.misses, evictions=self.evictions, entries=len(self.cache),
                    bytes=self.bytes, capacity=self.limit, weight_bytes=self.weight_bytes)

    def bind(self,visual,cancelled):
        failed=self.bind_many([(visual,cancelled)])
        if failed:
            raise next(iter(failed.values()))

    def bind_many(self,items):
        import torch
        # Coalesce only the admitted wave. Shared features outlive LRU eviction.
        values,groups,failed,owners={},{},{},{}
        for i,(visual,cancelled) in enumerate(items):
            if cancelled():
                continue
            for offset,key,raw,h,w in visual.spans:
                owners.setdefault(key,[]).append(i)
                if key in values:
                    self.hits+=1
                    self.shared+=1
                elif key in self.cache:
                    self.hits+=1
                    self.cache.move_to_end(key)
                    values[key]=self.cache[key]
                else:
                    self.misses+=1
                    values[key]=None
                    groups.setdefault((h,w),[]).append((key,raw))
        p=self.settings['patch_size']
        for (h,w),rows in groups.items():
            patches=[]
            keys=[]
            for key,raw in rows:
                if all(items[i][1]() or i in failed for i in owners[key]):
                    continue
                try:
                    patches.append(extract(raw,h,w,self.settings))
                except (OSError,ValueError):
                    for i in owners[key]:
                        failed[i]=ValueError('invalid image payload')
                    continue
                keys.append(key)
            if not keys:
                continue
            self.calls+=1
            self.widest=max(self.widest,len(keys))
            batch=torch.stack(patches) if len(keys)>1 else patches[0]
            out=encode(batch.to(self.device),h//p,w//p,self.weights,self.cfg).to(self.dtype)
            for key,value in zip(keys,out if len(keys)>1 else (out,),strict=True):
                # Never pin an evicted sibling through a view of the same allocation.
                value=value.clone() if len(keys)>1 else value
                values[key]=value
                if value.nbytes<=self.limit:
                    while self.bytes+value.nbytes>self.limit:
                        self.bytes-=self.cache.popitem(last=False)[1].nbytes
                        self.evictions+=1
                    self.cache[key]=value
                    self.bytes+=value.nbytes
        for i,(visual,cancelled) in enumerate(items):
            if i not in failed and not cancelled():
                visual.spans=[(offset,values[key]) for offset,key,*_ in visual.spans]
        return failed
