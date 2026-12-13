"""Minimal greedy Completions contract for the native benchmark facade."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CompletionRequest:
    model: str
    prompt: str
    max_tokens: int
    stream: bool
    include_usage: bool
    ignore_eos: bool
    continuous_usage_stats: bool = False


def parse_completion(body, model, max_context=4096):
    if not isinstance(body, dict) or body.get('model') != model:
        raise ValueError('Unknown model')
    allowed = {'model', 'prompt', 'max_tokens', 'stream', 'stream_options', 'ignore_eos',
               'n', 'temperature', 'top_p', 'stop', 'logprobs', 'echo', 'seed', 'user'}
    if set(body) - allowed:
        raise ValueError('Unsupported completion parameters: ' + ', '.join(sorted(set(body) - allowed)))
    prompt = body.get('prompt')
    if not isinstance(prompt, str) or not prompt:
        raise ValueError('prompt must be a nonempty string')
    count = body.get('max_tokens', 32)
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= max_context:
        raise ValueError('max_tokens must be a positive integer within the context bound')
    if isinstance(body.get('n', 1), bool) or body.get('n', 1) != 1 or body.get('temperature', 0) != 0 or body.get('top_p', 1) != 1:
        raise ValueError('This first protocol contract supports greedy n=1 only')
    if body.get('stop') is not None or body.get('logprobs') is not None or body.get('echo', False):
        raise ValueError('stop/logprobs/echo are not implemented')
    for name in ('stream', 'ignore_eos'):
        if not isinstance(body.get(name, False), bool):
            raise ValueError(f'{name} must be a boolean')
    options = body.get('stream_options', {})
    if not isinstance(options, dict) or not isinstance(options.get('include_usage', False), bool):
        raise ValueError('Invalid stream_options')
    continuous = options.get('continuous_usage_stats', False)
    if not isinstance(continuous, bool) or (continuous and not options.get('include_usage')):
        raise ValueError('continuous_usage_stats requires include_usage')
    if set(options) - {'include_usage', 'continuous_usage_stats'}:
        raise ValueError('Unsupported stream_options')
    return CompletionRequest(model, prompt, count, body.get('stream', False),
                             options.get('include_usage', False), body.get('ignore_eos', False), continuous)


def response(request_id, model, text, *, finish_reason=None, usage=None):
    return {'id': request_id, 'object': 'text_completion', 'created': 1, 'model': model,
            'choices': [{'text': text, 'index': 0, 'logprobs': None, 'finish_reason': finish_reason}],
            **({'usage': usage} if usage is not None else {})}
