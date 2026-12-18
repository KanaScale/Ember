"""Request-local grammar matching. No compiler or tokenizer scans at engine startup."""
import json
import threading

import numpy as np

_lock = threading.Lock()


def tool_schema(tools, choice):
    if not isinstance(tools,list) or not tools:
        raise ValueError('expected a nonempty list of function tools')
    if isinstance(choice,dict):
        choice = choice['function']['name']
    branches, names = [], set()
    for item in tools:
        if item.get('type') != 'function':
            raise ValueError('expected a function tool')
        fn = item['function']
        name = fn['name']
        if not isinstance(name,str) or not name or name in names:
            raise ValueError('invalid or duplicate tool name')
        names.add(name)
        if choice not in (name, 'required', 'auto'):
            continue
        params = fn.get('parameters',dict(type='object',properties={}))
        if params.get('type') != 'object':
            raise ValueError('tool arguments must be an object')
        branches.append(dict(type='object', properties=dict(name=dict(const=name),arguments=params),
                             required=['name','arguments'],additionalProperties=False))
    if not branches:
        raise ValueError('no matching tool')
    if choice == 'auto':
        branches.append(dict(type='object',properties=dict(content=dict(type='string')),
                             required=['content'],additionalProperties=False))
    return branches[0] if len(branches)==1 else dict(anyOf=branches)


def compiler(engine,vocab):
    import xgrammar as xgr
    with _lock:
        if getattr(engine,'_grammar_compiler',None) is None:
            info = xgr.TokenizerInfo.from_huggingface(engine.tokenizer,vocab_size=vocab,
                stop_token_ids=list(engine.stop_tokens.ids) or None)
            engine._grammar_compiler = xgr.GrammarCompiler(info,max_threads=2,cache_limit_bytes=32<<20)
    return engine._grammar_compiler


class Constraint:
    def __init__(self,engine,vocab,*,regex=None,grammar=None,json_schema=None,tools=None,
                 tool_choice='required'):
        if sum(x is not None for x in (regex,grammar,json_schema,tools)) != 1:
            raise ValueError('supply exactly one constraint')
        self.tool = tools is not None
        if self.tool:
            json_schema = tool_schema(tools,tool_choice)
        self.validator = None
        if json_schema is not None:
            from jsonschema import Draft202012Validator
            # Never resolve external schemas from untrusted requests.
            def check(obj):
                if isinstance(obj,dict):
                    for k,v in obj.items():
                        if k in ('$ref','$dynamicRef','$recursiveRef') and not str(v).startswith('#'):
                            raise ValueError('only local schema references are supported')
                        check(v)
                elif isinstance(obj,list):
                    for v in obj:
                        check(v)
            check(json_schema)
            Draft202012Validator.check_schema(json_schema)
            self.validator = Draft202012Validator(json_schema)
        import xgrammar as xgr
        c = compiler(engine,vocab)
        if regex is not None:
            compiled = c.compile_regex(regex)
        elif grammar is not None:
            compiled = c.compile_grammar(grammar)
        else:
            compiled = c.compile_json_schema(json_schema,any_whitespace=False,strict_mode=False)
        self.matcher = xgr.GrammarMatcher(compiled)
        self.mask = np.empty((1,(vocab+31)//32),dtype=np.int32)
        self.vocab = vocab

    def packed(self):
        """Publish just this step's legal tokens. XGrammar reuses its mask storage."""
        if not self.matcher.fill_next_token_bitmask(self.mask):
            return None
        words = self.mask[0]
        used = np.flatnonzero(words)
        if len(used)*32 < len(words):
            bits = np.unpackbits(words[used].view(np.uint8),bitorder='little')
            active = np.flatnonzero(bits)
            ids = used[active//32]*32+active%32
            return True,ids[ids<self.vocab].astype(np.int32).tobytes()
        return False,words.tobytes()

    def apply(self,scores):
        if self.matcher.fill_next_token_bitmask(self.mask):
            bits = np.unpackbits(self.mask.view(np.uint8),bitorder='little')[:self.vocab]
            scores[bits==0] = -np.inf

    def advance(self,token):
        if not self.matcher.accept_token(token):
            raise ValueError('grammar rejected selected token')
        return self.matcher.is_terminated()

    def finish(self,result):
        complete = self.matcher.is_completed() or self.matcher.is_terminated()
        result['complete'] = complete
        if not complete:
            return result
        if self.validator:
            data = json.loads(result['text'])
            self.validator.validate(data)
            if self.tool:
                if 'name' in data:
                    result['tool_calls'] = [dict(id='call_'+result['request_id'],type='function',
                        function=dict(name=data['name'],arguments=json.dumps(data['arguments'],ensure_ascii=False)))]
                    result['finish_reason'] = 'tool_calls'
                else:
                    result['text'] = data['content']
        return result
