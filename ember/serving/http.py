"""Response encoding, disconnect detection and cancellable waits."""
import json
from queue import Empty
from select import select
from socket import MSG_PEEK
import time


def send(handler, code, data, mime='application/json'):
    body = data if isinstance(data, bytes) else (
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode() + b'\n'
    )
    handler.send_response(code)
    handler.send_header('Content-Type',mime)
    handler.send_header('Content-Length',str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def error(handler,code,message):
    send(handler,code,dict(error=dict(message=message,type='invalid_request_error' if code<500 else 'server_error',
                                      param=None,code=code)))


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
