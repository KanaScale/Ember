"""Image encoder process and request-scoped visual slots."""
from .encoder import preprocess, encode_pixels, load_encoder


def _initialize(model, desc, threads):
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(min(threads, len(os.sched_getaffinity(0))))
    global _encoder
    _encoder = load_encoder(model, desc)


def _encode(images):
    import torch
    settings, weights = _encoder
    size = settings['vision']['image_size']
    with torch.inference_mode():
        batch = torch.stack([preprocess(image, settings['processor'], size) for image in images])
        values = encode_pixels(batch, settings, weights)
        if not torch.isfinite(values).all():
            raise ValueError('non-finite vision features')
        return values.contiguous().numpy().tobytes()


class ImageSlots:
    """Own contiguous image rows until the request completes, including preemption."""
    def __init__(self, capacity):
        from threading import Lock
        self._lock = Lock()
        self._used = bytearray(capacity)

    def reserve(self, count, future):
        if not 1 <= count <= len(self._used):
            raise ValueError('image count outside configured capacity')
        with self._lock:
            first = self._used.find(bytes(count))
            if first < 0:
                raise BlockingIOError('no contiguous image slots available')
            self._used[first:first + count] = b'\x01' * count

        def release(_):
            with self._lock:
                self._used[first:first + count] = bytes(count)
        future.add_done_callback(release)
        return first


def expand(tokenizer, prompt, count, vocab, desc, *, first=0):
    parts = prompt.split('<image>')
    if first < 0 or not 1 <= count <= desc['max_images'] - first or len(parts) != count + 1:
        raise ValueError('provide one <image> marker per image within the configured capacity')
    result = []
    for i, part in enumerate(parts):
        if i:
            start = vocab + (first + i - 1) * desc['patches']
            result.extend(range(start, start + desc['patches']))
        text = tokenizer.encode(part, add_special_tokens=i == 0)
        if any(t < 0 or t >= vocab for t in text):
            raise ValueError('text token outside decoder vocabulary')
        result.extend(text)
    return result


class ImageSession:
    """One lazy encoder per controller with bounded rows shared by active requests."""
    def __init__(self, model, desc):
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        import os
        threads = int(os.environ.get('EMBER_VISION_THREADS', '4'))
        if threads < 1:
            raise ValueError('EMBER_VISION_THREADS must be positive')
        self.pool = ProcessPoolExecutor(1, mp_context=get_context('spawn'),
                                        initializer=_initialize, initargs=(model, desc, threads))

    def encode(self, images):
        return self.pool.submit(_encode, images).result()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def stream_images(engine, prompt, images, count, *, timeout_ms=None):
    from queue import SimpleQueue
    sink = SimpleQueue()
    future = engine.submit_images(prompt, images, count, sink=sink, timeout_ms=timeout_ms)
    from ember.scheduling.generation import TokenStream
    return TokenStream(future, sink)
