"""Text completions and chat. Loaded only when constructing the HTTP server."""
from ember.stream_output import Metrics, StreamBuffer, Observation, IncrementalText, RequestRecord
import json
from pathlib import Path
from queue import Empty
from select import select
from socket import MSG_PEEK
import time
import uuid


def model_info(engine):
    return dict(id=Path(engine.config.model).name,object='model',created=0,owned_by='ember')


def send(handler, code, data, mime='application/json'):
    body = data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
    handler.send_response(code)
    handler.send_header('Content-Type',mime)
    handler.send_header('Content-Length',str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def error(handler,code,message):
    send(handler,code,dict(error=dict(message=message,type='invalid_request_error' if code<500 else 'server_error',
                                      param=None,code=code)))


def make_input(tokenizer,payload,chat):
    if not chat:
        prompt = payload['prompt']
        if isinstance(prompt,str):
            return tokenizer.encode(prompt,add_special_tokens=True)
        if isinstance(prompt,list) and all(type(x) is int for x in prompt):
            return prompt
        raise ValueError('supply one string or token ID list')
    messages = payload['messages']
    if not isinstance(messages,list) or not messages:
        raise ValueError('messages must be a nonempty list')
    conversation = []
    for m in messages:
        if not isinstance(m,dict) or m.get('role') not in ('system','user','assistant','tool','developer'):
            raise ValueError('invalid message role')
        entry = m.copy()
        content = m.get('content')
        if isinstance(content,list):
            if any(part.get('type')!='text' for part in content):
                raise ValueError('use /generate with images for image inputs')
            entry['content'] = ''.join(p['text'] for p in content)
        elif not isinstance(content,str) and not m.get('tool_calls'):
            raise ValueError('missing message content')
        if m.get('tool_calls'):
            entry['tool_calls'] = []
            for call in m['tool_calls']:
                fn = call['function'].copy()
                if isinstance(fn['arguments'],str):
                    fn['arguments'] = json.loads(fn['arguments'])
                entry['tool_calls'].append(dict(type='function',function=fn))
        conversation.append(entry)
    return tokenizer.apply_chat_template(conversation,tokenize=True,add_generation_prompt=True,
        return_dict=False,tools=payload.get('tools'),enable_thinking=payload.get('enable_thinking',False))


def options(payload,chat):
    keys = ('temperature','top_p','top_k','presence_penalty','frequency_penalty','repetition_penalty',
            'timeout_ms','priority','adapter','cache_salt','sampling_backend','seed','logit_bias','stop_token_ids','stop','min_tokens','regex','grammar','speculative_tokens')
    allowed = set(keys).union(('model','max_tokens','max_completion_tokens','n','stream','stream_options',
                               'user','logprobs','response_format'))
    allowed.update(('messages','tools','tool_choice','enable_thinking','top_logprobs') if chat else ('prompt',))
    unknown = payload.keys()-allowed
    if unknown or payload.get('n',1)!=1:
        raise ValueError('unsupported options or n != 1: '+', '.join(sorted(unknown)))
    opts = {k:payload[k] for k in keys if payload.get(k) is not None}
    if opts.get('temperature')==0:
        opts.pop('temperature')
    if chat and payload.get('logprobs'):
        opts['logprobs'] = payload.get('top_logprobs',0)
    elif not chat and payload.get('logprobs') is not None:
        opts['logprobs'] = payload['logprobs']
    fmt = (payload.get('response_format') or {'type':'text'})
    if fmt['type']=='json_schema':
        opts['json_schema'] = fmt['json_schema']['schema']
    elif fmt['type']=='json_object':
        opts['json_schema'] = {'type':'object'}
    elif fmt['type']!='text':
        raise ValueError('unsupported response format')
    if payload.get('tools') and payload.get('tool_choice')!='none':
        opts.update(tools=payload['tools'],tool_choice=payload.get('tool_choice','auto'))
    return opts


def probabilities(tokenizer, records, chat):
    if records is None:
        return None
    def token(r):
        text = tokenizer.decode([r['token_id']])
        return dict(token=text,logprob=r['logprob'],bytes=list(text.encode()))
    if chat:
        return dict(content=[dict(**token(r),top_logprobs=[token(x) for x in r['top_logprobs']])
                             for r in records])
    tokens, offsets, top = [], [], []
    size = 0
    for r in records:
        offsets.append(size)
        tokens.append(token(r)['token'])
        size += len(tokens[-1])
        top.append({token(x)['token']:x['logprob'] for x in r['top_logprobs']})
    return dict(tokens=tokens,text_offset=offsets,token_logprobs=[r['logprob'] for r in records],
                top_logprobs=top)


class Completion:
    def __init__(self, engine, payload, chat):
        self.chat = chat
        self.model = model_info(engine)['id']
        if payload.get('model',self.model)!=self.model:
            raise LookupError('unknown model')
        self.stream = payload.get('stream',False)
        if type(self.stream) is not bool:
            raise ValueError('stream must be boolean')
        self.include_usage = bool((payload.get('stream_options') or {}).get('include_usage'))
        self.opts = options(payload,chat)
        self.limit = payload.get('max_completion_tokens',payload.get('max_tokens',32))
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError('max_tokens must be positive')
        self.replica = engine.replicas[0] if hasattr(engine,'replicas') else engine
        self.tokenizer = self.replica.tokenizer
        self.visual = None
        if chat and getattr(engine.config,'task',None)=='hybrid':
            from ember.execution.hybrid_chat import render
            prompt,images = render(engine.config.model,payload)
            if images:
                if engine._vision is None or self.opts.keys()-{'timeout_ms','priority','cache_salt'}:
                    raise ValueError('image chat requires a vision deployment and greedy generation')
                self.visual = engine._vision.plan(prompt,images,self.limit)
                self.ids = self.visual.ids
            else:
                self.ids = self.tokenizer.ids(prompt)
        else:
            self.ids = make_input(self.tokenizer,payload,chat)
        size = self.replica.identity['model']['vocab_size']
        if (not self.ids or len(self.ids)+self.limit-1 > engine.config.max_context or
                any(i<0 or i>=size for i in self.ids)):
            raise ValueError('invalid token IDs or context length')
        self.header = dict(id=('chatcmpl-' if chat else 'cmpl-')+uuid.uuid4().hex,model=self.model,
                           created=int(time.time()),object=('chat.completion.chunk' if self.stream
                               else 'chat.completion') if chat else 'text_completion')

    def choice(self,text,reason=None,logs=None,tools=None,initial=False):
        c = dict(index=0,finish_reason=reason,logprobs=logs)
        if self.chat:
            msg = {}
            if initial or not self.stream:
                msg['role'] = 'assistant'
            if text or not self.stream or initial:
                msg['content'] = None if tools else text
            if tools:
                msg['tool_calls'] = ([dict(v,index=i) for i,v in enumerate(tools)]
                                     if self.stream else tools)
            c['delta' if self.stream else 'message'] = msg
        else:
            c['text'] = text
        return dict(**self.header,choices=[c])

    def finish(self,answer):
        ids = answer['token_ids']
        eos = self.replica.stop_tokens.resolve(self.tokenizer.eos_token_id)
        reason = answer.get('finish_reason','stop' if ids and ids[-1] in eos else 'length')
        usage = dict(prompt_tokens=len(self.ids),completion_tokens=len(ids),total_tokens=len(self.ids)+len(ids))
        return reason,usage,probabilities(self.tokenizer,answer.get('logprobs'),self.chat)


def _check_peer(handler):
    conn = handler.connection
    if select([conn], [], [], 0)[0] and not conn.recv(1, MSG_PEEK):
        raise ConnectionResetError('client disconnected')


def wait_result(handler, future):
    """Only the HTTP handler polls. A quiet client can leave before first token."""
    try:
        while not future.done():
            try:
                return future.result(timeout=.1)
            except TimeoutError:
                if not future.done():
                    _check_peer(handler)
        return future.result()
    finally:
        if not future.done():
            future.abort()


def stream_items(handler, read):
    # Some streams buffer output for stop strings, logprobs or tool validation.
    check = time.monotonic() + .1
    while True:
        try:
            item = read(timeout=.1)
        except Empty:
            _check_peer(handler)
            continue
        except StopIteration:
            return
        if item is None:
            return
        if time.monotonic() >= check:
            _check_peer(handler)
            check = time.monotonic() + .1
        yield item


def respond(handler, engine, metrics):
    record = handler.record
    started = record.started
    sent = False
    future = queue = None
    try:
        length = int(handler.headers.get('Content-Length',0))
        if not 0 < length <= (16_000_000 if getattr(engine,'_vision',None) else 1_000_000):
            raise ValueError('invalid request length')
        body = json.loads(handler.rfile.read(length))
        if not isinstance(body,dict):
            raise ValueError('expected a JSON object')
        c = Completion(engine,body,handler.path=='/v1/chat/completions')
        if c.visual:
            record.task = 'vision'
        queue = StreamBuffer(metrics) if c.stream else None
        sink = Observation(metrics,started,queue,record)
        future = (engine.submit_visual(c.visual,c.limit,sink,**c.opts) if c.visual else
                  engine.submit_generation(c.ids,c.limit,sink=sink,**c.opts))
        future.add_done_callback(sink.done)
        def event(data):
            begin = time.monotonic()
            handler.wfile.write(b'data: '+json.dumps(data,ensure_ascii=False,allow_nan=False).encode()+b'\n\n')
            handler.wfile.flush()
            metrics.observe('stream_write_seconds',time.monotonic()-begin)
        emitted = ''
        if c.stream:
            handler.connection.settimeout(5.)
            decoder = IncrementalText(c.tokenizer,metrics)
            handler.send_response(200)
            handler.send_header('Content-Type','text/event-stream; charset=utf-8')
            handler.send_header('Cache-Control','no-cache')
            handler.send_header('Connection','close')
            handler.end_headers()
            sent = True
            if c.chat:
                event(c.choice('',initial=True))
            # Only publish stable text. Tool arguments are emitted after schema validation.
            stops = c.opts.get('stop',())
            stops = [stops] if isinstance(stops,str) else stops
            hold = max(map(len,stops),default=0)
            for ids in stream_items(handler, queue.get):
                if 'tools' in c.opts or 'logprobs' in c.opts or c.opts.get('stop_token_ids'):
                    continue
                text = decoder.update(ids)
                cut = min((text.index(s) for s in stops if s in text),default=max(0,len(text)-hold))
                stable = text[:cut]
                if stable.startswith(emitted) and len(stable)>len(emitted):
                    event(c.choice(stable[len(emitted):]))
                    emitted = stable
        answer = future.result() if c.stream else wait_result(handler, future)
        reason,usage,logs = c.finish(answer)
        record.prompt,record.output = usage['prompt_tokens'],usage['completion_tokens']
        tools = answer.get('tool_calls')
        text = '' if tools else answer['text']
        if not c.stream:
            send(handler,200,dict(c.choice(text,reason,logs,tools),usage=usage))
        else:
            if not text.startswith(emitted):
                raise ValueError('non-monotonic tokenizer output')
            if text!=emitted or tools or logs:
                event(c.choice(text[len(emitted):],logs=logs,tools=tools))
            event(c.choice('',reason))
            if c.include_usage:
                event(dict(**c.header,choices=[],usage=usage))
            handler.wfile.write(b'data: [DONE]\n\n')
            handler.wfile.flush()
    except BlockingIOError as exc:
        record.fail(exc)
        error(handler,429,str(exc))
    except ConnectionError as exc:
        record.fail(exc)
    except Exception as exc:
        record.fail(exc)
        if sent and isinstance(exc,TimeoutError) and (not future.done() or future.exception() is not exc):
            metrics.add(write_timeouts_total=1)
            return
        if sent:
            event({'error':dict(message=str(exc),type='generation_error')})
            handler.wfile.write(b'data: [DONE]\n\n')
        elif isinstance(exc, TimeoutError):
            error(handler,504,str(exc))
        else:
            code = 404 if type(exc) is LookupError else 400 if isinstance(exc,(
                KeyError,ValueError,TypeError,AttributeError,OverflowError)) else 500
            error(handler,code,str(exc) if code<500 else 'generation failed')
    finally:
        if queue is not None:
            queue.discard()
        if future is not None and not future.done():
            future.abort()
