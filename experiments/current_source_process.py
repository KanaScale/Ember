"""Own one lightweight CPU subprocess and its source-result reader thread."""
from concurrent.futures import Future
import os
import pickle
import subprocess
import sys
from threading import Thread
from types import MappingProxyType


class SourceProcess:
    def __init__(self, root, indices, specs):
        self.futures = {index: Future() for index in indices}
        self.closed = False
        self.error = None
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''
        env.pop('LD_PRELOAD', None)
        self.process = subprocess.Popen(
            [sys.executable, '-m', 'experiments.current_source_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env)
        try:
            pickle.dump((root, tuple(indices), specs), self.process.stdin, protocol=5)
            self.process.stdin.close()
        except BaseException:
            self.process.kill(); self.process.wait()
            raise
        self.reader = Thread(target=self._receive, name='ember-source-reader', daemon=True)
        self.reader.start()

    def _receive(self):
        from experiments.current_source_prefetch import PreparedSources
        try:
            for index, future in tuple(self.futures.items()):
                data = pickle.load(self.process.stdout)
                if data['index'] != index:
                    raise ValueError('CPU source process returned wrong graph order')
                data['files'] = MappingProxyType(data['files'])
                data['hashes'] = MappingProxyType(data['hashes'])
                future.set_result(PreparedSources(**data))
            code = self.process.wait()
            if code:
                raise RuntimeError(f'CPU source worker exited {code}')
        except BaseException as error:
            if isinstance(error, EOFError):
                code = self.process.wait()
                detail = self.process.stderr.read().decode(errors='replace')[-4000:]
                error = RuntimeError(f'CPU source worker ended before publication ({code}): {detail}')
            self.error = error
            for future in self.futures.values():
                if not future.done(): future.set_exception(error)

    def close(self):
        if self.closed: return
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=10)
        self.reader.join(timeout=10)
        if self.reader.is_alive(): raise RuntimeError('CPU source reader failed to close')
        self.process.stdout.close()
        self.process.stderr.close()
        self.futures.clear()
