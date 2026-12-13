"""Freeze the qualified tree and add tracing to a separate experiment copy."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile


def main():
    root = Path(sys.argv[1]).resolve()
    repo = Path(__file__).resolve().parents[1]
    baseline, diagnostic = root/'baseline', root/'diagnostic'
    baseline.mkdir()
    for p in sorted((repo/'ember').rglob('*.py')):
        out = baseline/p.relative_to(repo)
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))
    (baseline/'experiments').mkdir()
    for name in ('three_way_metrics.py','three_way_metrics_server.py','decode_timeline.py','run_decode_timeline.py'):
        p=repo/'experiments'/name
        (baseline/'experiments'/name).write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))
    shutil.copytree(baseline,diagnostic)
    def patch(name, old, new):
        p=diagnostic/name;s=p.read_text(encoding="utf-8")
        assert s.count(old)==1,(name,old,s.count(old))
        p.write_text(s.replace(old,new),encoding='utf-8',newline='\n')
    patch('ember/distributed/engine.py','import uuid\n','import uuid\nfrom experiments import decode_timeline as timeline\n')
    patch('ember/distributed/engine.py',"if items.get('op') != 'kv_memory':", "if items.get('op') not in ('kv_memory','timeline_start','timeline_stop'):")
    patch('ember/distributed/engine.py','        sink = queue.SimpleQueue()\n','        sink = queue.SimpleQueue()\n        timeline.bind_sink(sink, prompt)\n')
    patch('ember/distributed/engine.py','                yield list(tokens)\n','                timeline.sink_get(sink, tokens)\n                yield list(tokens)\n')
    patch('ember/distributed/worker.py', 'import json\n', 'import json\nimport os\n')
    patch('ember/distributed/worker.py', '    def reply(payload):\n',
          '    from experiments import decode_timeline as timeline\n'
          '    connection = timeline.install_worker(graphs, preparation, pipeline, token_relay, connection)\n'
          '    def reply(payload):\n')
    patch('ember/distributed/worker.py', '        if command["op"] == "close":\n',
          '        if command["op"] == "timeline_start":\n'
          '            timeline.start_worker(collective.stream)\n'
          '            reply({"ok": True})\n'
          '            continue\n'
          '        if command["op"] == "timeline_stop":\n'
          '            reply(timeline.stop_worker(Path(os.environ["DECODE_TIMELINE_OUTPUT"])/f"timeline-rank-{rank}.json"))\n'
          '            continue\n'
          '        if command["op"] == "close":\n')
    patch('ember/cli.py', 'import socket\n', 'import socket\nimport os\nfrom pathlib import Path\nfrom experiments import decode_timeline as timeline\n')
    patch('ember/cli.py', '            if self.path == "/health":\n',
          '            if self.path == "/timeline/start":\n'
          '                engine._diagnostic("timeline_start")\n'
          '                timeline.start_engine()\n'
          '                payload = {"ok": True}\n'
          '            elif self.path == "/timeline/stop":\n'
          '                result = engine._diagnostic("timeline_stop")\n'
          '                timeline.stop_engine(Path(os.environ["DECODE_TIMELINE_OUTPUT"])/"timeline-host.json")\n'
          '                payload = {"ok": True, "workers": result}\n'
          '            elif self.path == "/health":\n')
    patch('ember/cli.py', '                    for token_ids in events:\n',
          '                    for token_ids in events:\n                        timeline_start = timeline.http_begin()\n')
    patch('ember/cli.py','                        self.wfile.flush()\n                    self.wfile.write(b"data: [DONE]\\n\\n")',
          '                        self.wfile.flush()\n                        timeline.http_end(timeline_start, token_ids)\n                    self.wfile.write(b"data: [DONE]\\n\\n")')
    patch('experiments/three_way_metrics_server.py',
          '    engine.tokenizer.eos_token_id = None',
          '    from experiments import decode_timeline as timeline\n    timeline.install_engine(engine)\n    engine.tokenizer.eos_token_id = None')
    identity={}
    for mode in ('baseline','diagnostic'):
        identity[mode]={}
        for p in sorted((root/mode).rglob('*.py')):
            ast.parse(p.read_text(encoding="utf-8"))
            identity[mode][p.relative_to(root/mode).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    changed=[p for p,h in identity['baseline'].items() if identity['diagnostic'][p]!=h]
    assert changed==['ember/cli.py','ember/distributed/engine.py','ember/distributed/worker.py','experiments/three_way_metrics_server.py'],changed
    (root/'identity.json').write_text(json.dumps({'files':identity,'changed':changed,'commit':'7d187b7'},indent=2))
    with tarfile.open(root/'source.tar.gz','w:gz') as archive:
        for mode in ('baseline','diagnostic'):
            archive.add(root/mode,arcname=mode)
        archive.add(root/'identity.json',arcname='identity.json')
    print(hashlib.sha256((root/'source.tar.gz').read_bytes()).hexdigest())


if __name__=='__main__':main()
