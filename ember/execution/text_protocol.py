"""Protocol and token boundaries for text-only deployments. No tensor imports."""
from dataclasses import dataclass
import json
from pathlib import Path

_DEFAULT = 'Given a web search query, retrieve relevant passages that answer the query'
_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
           'and the Instruct provided. Note that the answer can only be "yes" or "no".'
           '<|im_end|>\n<|im_start|>user\n')
_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


from ember.models.adapter import TEXT_TASKS, require_task

TASK_MODELS = {k:v[0] for k,v in TEXT_TASKS.items()}
_TASK_ARGS = frozenset(('model','task','task_device','host','port','mode','archive',
                        'max_batch','max_context','dtype','base_addr','region_size','max_inflight_requests','max_inflight_tokens'))
_HYBRID_ARGS = _TASK_ARGS.union(('prompt','max_new_tokens','num_blocks','block_size',
                                 'prefill_chunk_size','vision_cache_mib','image','mtp','tp_size','vision_token_budget','task_sampling','vision_placement','hybrid_context_bucket','dp_size','cache_aware_routing'))


@dataclass(frozen=True)
class TextConfig:
    model: str
    task: str
    max_context: int = 256
    max_batch: int = 4
    mode: str = 'eager'
    archive: str | None = None
    device: str = 'cuda'
    dtype: str = 'bfloat16'
    block_size: int = 16
    num_blocks: int = 128
    chunk_size: int = 128
    checkpoints: int = 4
    base_addr: int = 0x400000000000
    region_size: str = '16GB'
    vision_cache_mib: int | None = None
    mtp: bool = False
    tp_size: int = 1
    vision_token_budget: int | None = None
    max_inflight_requests: int = 0
    max_inflight_tokens: int = 0
    task_sampling: bool = False
    vision_placement: str = 'owner'
    context_bucket: int = 0

    @staticmethod
    def check_cli(args, defaults):
        supported = _HYBRID_ARGS if args.task=='hybrid' else _TASK_ARGS
        unknown = [k for k,v in vars(args).items() if k not in supported and v!=getattr(defaults,k)]
        if unknown:
            raise ValueError('unsupported text task arguments: '+', '.join(unknown))
        if args.tp_size>1 and args.task_device!='cuda':
            raise ValueError('hybrid TP requires CUDA')
        if args.dp_size>1 and (args.mode!='load' or args.tp_size<2):
            raise ValueError('hybrid DP requires a shared TP LOAD archive')
        if args.dp_size<1 or (args.cache_aware_routing and args.dp_size==1):
            raise ValueError('invalid replica routing configuration')
        if args.mtp and args.image:
            raise ValueError('MTP requests require text input')

    def check_archive(self, saved):
        for key,value in (('task',self.task),('context',self.max_context),
                          ('batch',self.max_batch),('dtype',self.dtype)):
            if saved[key]!=value:
                raise ValueError(key+' differs from SAVE')
        if saved.get('hybrid_tp',{}).get('width',1)!=self.tp_size:
            raise ValueError('TP width differs from SAVE')
        visual_rows=self.chunk_size if self.tp_size>1 and self.vision_cache_mib is not None else None
        if saved.get('hybrid_tp',{}).get('visual_rows')!=visual_rows:
            raise ValueError('distributed visual workspace differs from SAVE')
        if (saved.get('result')=='scores-v1')!=self.task_sampling:
            raise ValueError('sampling output differs from SAVE')
        if self.context_bucket and saved.get('hybrid_shapes',{}).get('short')!=self.context_bucket:
            raise ValueError('context bucket differs from SAVE')
        if bool(saved.get('mtp'))!=self.mtp:
            raise ValueError('MTP selection differs from SAVE')

    def capabilities(self):
        return dict(**require_task(TASK_MODELS[self.task],self.task,tp=self.tp_size),dp=1,ep=None,
                    mtp_depth=int(self.mtp),sampling=self.task_sampling,vision=self.vision_cache_mib is not None,
                    mode=self.mode,context=self.max_context,max_batch=self.max_batch)

    def __post_init__(self):
        if any(type(n) is not int or n<0 for n in (self.max_inflight_requests,self.max_inflight_tokens)):
            raise ValueError('invalid admission limit')
        if self.task not in TASK_MODELS or min(self.max_batch, self.max_context) <= 0:
            raise ValueError('invalid text task or capacity')
        if self.device not in ('cpu', 'cuda') or self.mode not in ('eager', 'native', 'save', 'load'):
            raise ValueError('invalid device or execution mode')
        if self.device == 'cpu' and self.mode != 'eager':
            raise ValueError('CPU text tasks require eager mode')
        if self.mode in ('save', 'load') and not self.archive:
            raise ValueError('missing task archive')
        if self.context_bucket and (self.task!='hybrid' or not 0 < self.context_bucket < self.max_context):
            raise ValueError('short context bucket must be below the hybrid context limit')
        require_task(TASK_MODELS[self.task],self.task,tp=self.tp_size)
        if self.tp_size!=1 and self.device!='cuda':
            raise ValueError('hybrid TP requires CUDA')
        if self.vision_placement not in ('owner','replicate') or (
                self.vision_placement=='replicate' and (self.tp_size==1 or self.vision_cache_mib is None)):
            raise ValueError('replication needs a distributed vision deployment')
        if self.task_sampling and self.task!='hybrid':
            raise ValueError('task sampling needs hybrid execution')
        if self.mtp and self.task != 'hybrid':
            raise ValueError('MTP requires hybrid text')
        if self.vision_token_budget is not None and (self.vision_cache_mib is None or
                type(self.vision_token_budget) is not int or self.vision_token_budget<1):
            raise ValueError('positive visual token budget requires a vision deployment')
        if self.vision_cache_mib is not None and (self.task!='hybrid' or self.vision_cache_mib<0):
            raise ValueError('visual cache requires hybrid text and a nonnegative size')
        if self.task == 'hybrid' and (min(self.block_size, self.chunk_size) < 1 or self.checkpoints < 0
                or (self.num_blocks-1)*self.block_size < self.max_context):
            raise ValueError('invalid hybrid cache or chunk capacity')


class TextCodec:
    def __init__(self, config):
        root = Path(config.model)
        self.name, self.task, self.limit = root.name, config.task, config.max_context
        raw = json.loads((root/'config.json').read_text())
        self.cfg = raw.get('text_config', {}) if config.task == 'hybrid' else raw
        require_task(self.cfg.get('model_type'),self.task,tp=config.tp_size)
        if self.limit > self.cfg['max_position_embeddings']:
            raise ValueError('model type or context incompatible with task')
        if config.tp_size>1:
            from ember.weights.projection import head_partition
            head_partition(self.cfg['num_attention_heads'],self.cfg['num_key_value_heads'],config.tp_size)
        if config.tp_size>1 and any(self.cfg[k]%config.tp_size for k in (
                'linear_num_key_heads',
                'linear_num_value_heads','intermediate_size')):
            raise ValueError('hybrid heads and intermediate width must divide across ranks')
        self.eos_token_id = self.cfg.get('eos_token_id')
        self.labels = None
        self.deferred = False
        if config.mode=='load' and config.tp_size>1:
            from .startup import StartupPlan
            self.deferred = StartupPlan.overlap_tokenizer(self.task=='hybrid')
        if not self.deferred:
            self.materialize(root)

    def materialize(self,root):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        if self.task == 'rerank':
            self.prefix = self.encode(_PREFIX, False)
            self.suffix = self.encode(_SUFFIX, False)
            self.labels = [self.tokenizer.token_to_id(x) for x in ('no', 'yes')]
            if None in self.labels or len(set(self.labels)) != 2:
                raise ValueError('reranker requires no/yes vocabulary rows')

    def encode(self, text, add_special_tokens=True):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, *args, **kwargs):
        raise ValueError('hybrid text generation accepts a formatted prompt at /v1/completions')

    def ids(self, item):
        if isinstance(item, str) and item:
            item = self.encode(item)
        if not isinstance(item, (list, tuple)) or not 0 < len(item) <= self.limit or any(
                type(i) is not int or not 0 <= i < self.cfg['vocab_size'] for i in item):
            raise ValueError('invalid token IDs, empty input or context exceeded')
        return tuple(item)

    def pair(self, instruction, query, document, truncate):
        body = f'<Instruct>: {instruction}\n<Query>: {query}\n<Document>: '
        ids = self.encode(body+document)
        capacity = self.limit-len(self.prefix)-len(self.suffix)
        if len(ids) > capacity:
            if not truncate or capacity <= len(self.encode(body.rstrip())):
                raise ValueError('rerank pair exceeds context')
            ids = ids[:capacity]
        return tuple(self.prefix+ids+self.suffix)

    def prepare(self, body):
        if not isinstance(body, dict):
            raise ValueError('expected a JSON object')
        if body.get('model', self.name) != self.name:
            raise LookupError('unknown model')
        if self.task == 'embed':
            if body.keys()-{'model', 'input', 'encoding_format', 'user'} or body.get('encoding_format', 'float') != 'float':
                raise ValueError('expected float embedding output')
            values = body.get('input')
            if isinstance(values, str) or (isinstance(values, list) and values and type(values[0]) is int):
                values = [values]
            if not isinstance(values, list) or not values or not (all(isinstance(v, str) for v in values)
                    or all(isinstance(v, list) for v in values)):
                raise ValueError('expected text or token inputs of a single type')
            return [self.ids(v) for v in values]
        if self.task != 'rerank' or body.keys()-{'model','query','documents','instruction','top_n','truncate','return_documents'}:
            raise ValueError('unsupported rerank options')
        docs, query = body.get('documents'), body.get('query')
        instruction = body.get('instruction', _DEFAULT)
        if not isinstance(docs, list) or not docs or not all(isinstance(v, str) and v for v in [query, instruction, *docs]):
            raise ValueError('expected a query and nonempty document strings')
        n = body.get('top_n', len(docs))
        if type(n) is not int or not 1 <= n <= len(docs) or any(
                type(body.get(k, False)) is not bool for k in ('return_documents','truncate')):
            raise ValueError('invalid top_n, return_documents or truncate')
        return [self.pair(instruction, query, d, body.get('truncate', True)) for d in docs]

    def finish(self, body, rows, results):
        total = sum(map(len, rows))
        usage = dict(prompt_tokens=total, total_tokens=total)
        if self.task == 'embed':
            data = [dict(object='embedding', index=i, embedding=v) for i, v in enumerate(results)]
            return dict(object='list', model=self.name, data=data, usage=usage)
        # Identical token rows can land in GEMMs of different sizes. Break ties
        # by the original document index, including duplicates after truncation.
        first = {}
        results = [first.setdefault(row, score) for row, score in zip(rows, results, strict=True)]
        order = sorted(range(len(results)), key=results.__getitem__, reverse=True)
        items = []
        for i in order[:body.get('top_n', len(order))]:
            item = dict(index=i, relevance_score=results[i])
            if body.get('return_documents'):
                item['document'] = dict(text=body['documents'][i])
            items.append(item)
        return dict(model=self.name, results=items, usage=usage)


def respond_task(handler, engine):
    from ember.serving import send, error, wait_result
    record=handler.record
    future=None
    if handler.path != engine.endpoint:
        record.outcome='error'
        return error(handler, 404, 'task not served by this deployment')
    try:
        length = int(handler.headers.get('Content-Length', 0))
        if not 0 < length <= 1_000_000:
            raise ValueError('invalid request length')
        future = engine.submit_task(json.loads(handler.rfile.read(length)))
        result = wait_result(handler, future)
        record.prompt = result.get('usage',{}).get('prompt_tokens',0)
        send(handler,200,result)
    except ConnectionError as exc:
        record.fail(exc)
    except Exception as exc:
        record.fail(exc)
        code = (504 if isinstance(exc,TimeoutError) else 429 if isinstance(exc,BlockingIOError)
                else 400 if isinstance(exc,(TypeError,ValueError)) else 404 if isinstance(exc,LookupError) else 500)
        error(handler,code,str(exc))
    finally:
        if hasattr(future,'queue_seconds'):
            record.metrics.observe('queue_seconds',future.queue_seconds)
            if future.waited:
                record.blocked('pool_batch')
