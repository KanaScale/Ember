"""Request stop semantics, separate from graph/execution identity."""
import json
from pathlib import Path


def token_tuple(value):
    return () if value is None else (value,) if isinstance(value, int) else tuple(value)


class TokenStream:
    """A closeable iterator, even before the first read."""
    def __init__(self, future, sink):
        self.future, self.sink = future, sink
        future.add_done_callback(lambda _: sink.put(None))

    def __iter__(self):
        return self

    def __next__(self):
        return self.read()

    def read(self, timeout=None):
        if self.sink is None:
            raise StopIteration
        tokens = self.sink.get(timeout=timeout)
        if tokens is None:
            self.sink = None
            self.future.result()
            raise StopIteration
        return list(tokens)

    def close(self):
        self.sink = None
        if not self.future.done():
            self.future.abort()


class StopTokens:
    def __init__(self, directory, tokenizer_eos):
        self.tokenizer_eos = tokenizer_eos
        self.ids = token_tuple(tokenizer_eos)
        # Generation config overrides model defaults, including an explicit null.
        for name in ('config.json', 'generation_config.json'):
            path = Path(directory) / name
            if path.exists():
                config = json.loads(path.read_text(encoding='utf-8'))
                if 'eos_token_id' in config:
                    self.ids = token_tuple(config['eos_token_id'])

    def resolve(self, tokenizer_eos):
        # Existing benchmark API: a changed tokenizer EOS overrides stops;
        # None requests fixed-length output. Normal serving uses all IDs.
        return self.ids if tokenizer_eos == self.tokenizer_eos else token_tuple(tokenizer_eos)
