"""Embedding and reranking HTTP endpoints."""
import json

from .http import send, error, wait_result


def respond_task(handler, engine):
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
