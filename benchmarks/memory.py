"""Host-side NVML sampling aligned to the client's same-host perf_counter clock."""
import json
import threading
import time


class MemorySampler:
    def __init__(self, gpus, interval=.02):
        import pynvml
        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handles = {str(g): pynvml.nvmlDeviceGetHandleByIndex(g) for g in gpus}
        self.interval = interval
        self.rows = []
        self.errors = []
        self.event = threading.Event()
        self.thread = None

    def sample(self):
        begin = time.perf_counter_ns()
        devices = {}
        for gpu, handle in self.handles.items():
            info = self.nvml.nvmlDeviceGetMemoryInfo(handle)
            processes = self.nvml.nvmlDeviceGetComputeRunningProcesses(handle)
            devices[gpu] = {'used_bytes': int(info.used), 'total_bytes': int(info.total),
                            'compute_pids': [int(p.pid) for p in processes]}
        end = time.perf_counter_ns()
        return {'perf_ns': (begin + end)//2, 'query_begin_ns': begin, 'query_end_ns': end,
                'devices': devices}

    def start(self):
        def collect():
            try:
                while not self.event.is_set():
                    begin = time.perf_counter()
                    self.rows.append(self.sample())
                    self.event.wait(max(0, self.interval-(time.perf_counter()-begin)))
            except Exception as exc:
                self.errors.append(repr(exc))
        self.thread = threading.Thread(target=collect, daemon=True)
        self.thread.start()

    def stop(self, path):
        self.event.set()
        if self.thread is not None:
            self.thread.join()
        path.write_text(''.join(json.dumps(r)+'\n' for r in self.rows), encoding='utf-8')
        self.nvml.nvmlShutdown()


def summarize_memory(rows, raw, before, ready):
    start = min(r['start_perf_ns'] for r in raw)
    end = max(r['responses'][-1]['perf_ns'] for r in raw)
    active = [r for r in rows if start <= r['perf_ns'] <= end]
    if not active or rows[0]['perf_ns'] > start or rows[-1]['perf_ns'] < end+3_000_000_000:
        raise ValueError('Memory samples do not cover the request and post-request windows')
    after = {str(seconds): next(r for r in rows if r['perf_ns'] >= end+seconds*1_000_000_000)
             for seconds in (1, 3)}
    gaps = [(b['perf_ns']-a['perf_ns'])/1e6 for a,b in zip(active, active[1:])]
    per_gpu = {}
    for gpu in ready['devices']:
        peak = max(active, key=lambda r:r['devices'][gpu]['used_bytes'])
        per_gpu[gpu] = {'before_server_bytes': before['devices'][gpu]['used_bytes'],
                        'ready_bytes': ready['devices'][gpu]['used_bytes'],
                        'request_peak_bytes': peak['devices'][gpu]['used_bytes'],
                        'peak_perf_ns': peak['perf_ns'],
                        'after_1s_bytes': after['1']['devices'][gpu]['used_bytes'],
                        'after_3s_bytes': after['3']['devices'][gpu]['used_bytes']}
    return {'scope': 'NVML whole-device used memory; exclusive allocated GPUs; no trim or empty_cache',
            'requested_sample_interval_ms': 20, 'request_start_perf_ns': start, 'request_end_perf_ns': end,
            'request_samples': len(active), 'max_request_sample_gap_ms': max(gaps, default=0),
            'max_query_duration_ms': max((r['query_end_ns']-r['query_begin_ns'])/1e6 for r in active),
            'ready': ready, 'before_server': before, 'after_snapshots': after,
            'after_delays_seconds': {k:(v['perf_ns']-end)/1e9 for k,v in after.items()},
            'per_gpu': per_gpu,
            'request_peak_simultaneous_total_bytes': max(sum(d['used_bytes'] for d in r['devices'].values()) for r in active)}
