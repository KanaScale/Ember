"""LLaVA real-weight color and shape probes. C4 includes host encoding and decoder work."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys

from experiments.startup_fairness import read, write, clock

COLORS = ('red', 'blue', 'green', 'yellow')
SHAPES = ('circle', 'square', 'triangle', 'circle')


def fixtures(folder):
    from PIL import Image, ImageDraw
    folder.mkdir()
    for color, shape in zip(COLORS, SHAPES):
        img = Image.new('RGB', (336, 336), 'white')
        pen = ImageDraw.Draw(img)
        if shape == 'circle':
            pen.ellipse((42,42,294,294), fill=color)
        elif shape == 'square':
            pen.rectangle((42,42,294,294), fill=color)
        else:
            pen.polygon([(168,34),(22,294),(314,294)], fill=color)
        img.save(folder/(color+'.png'))


def ask(engine, images, index, question, n):
    color = COLORS[index]
    prompt = 'USER: <image>\n' + question + ' Answer with one word. ASSISTANT:'
    stamps = []
    class Sink:
        def put(self, ids):
            stamps.append(clock())
    begin = clock()
    future = engine.submit_images(prompt, [images[color]], n, sink=Sink())
    accepted = clock()
    reply = future.result()
    end = clock()
    assert len(stamps) == len(reply['token_ids']) == n
    return dict(color=color, question=question, text=reply['text'], tokens=reply['token_ids'],
                start=begin, encoded=accepted, stamps=stamps, end=end)


def choice(text, labels):
    match = re.search(r'\b('+'|'.join(labels)+r')\b', text.lower())
    return match[1] if match else None


def semantic(engine, images, folder):
    rows = []
    for question, labels in [('What color is the shape?', COLORS),
                             ('What geometric shape is shown?', SHAPES)]:
        for i in range(4+int(labels is COLORS)):
            row = ask(engine, images, i%4, question, 12)
            row.update(gold=labels[i%4], pred=choice(row['text'],labels))
            rows.append(row)
            write(folder/'vision.json',rows)
    assert rows[0]['tokens'] == rows[4]['tokens']
    return rows


def steady(engine, images, folder):
    def one(i):
        return ask(engine,images,i%4,'What color is the shape?',256)
    with ThreadPoolExecutor(4) as pool:
        warm = list(pool.map(one, range(4)))
        begin = clock()
        rows = list(pool.map(one, range(16)))
        elapsed = clock()-begin
    write(folder/'concurrent.json',dict(warm=warm, rows=rows, start=begin, elapsed=elapsed))
    times = sorted(t for r in rows for t in r['stamps'])
    lo, hi = times[1023], times[3071]
    def active(key):
        return sum(max(0, min(hi,r['end']) - max(lo,r[key])) for r in rows)/(hi-lo)
    def correct(r):
        return choice(r['text'],COLORS) == r['color']
    result = dict(begin=lo,end=hi,steady_tokens=2048,steady_tps=2048e9/(hi-lo),
                  wall_tps=len(times)*1e9/elapsed, inflight=active('start'), post_encode=active('encoded'),
                  correct=sum(map(correct,rows)), warm_correct=sum(map(correct,warm)))
    write(folder/'vision-steady.json',result)


def main(folder, timed):
    from ember.distributed.config import ParallelConfig
    from ember.distributed.engine import DistributedEngine
    cfg = ParallelConfig(**read(folder/'config.json'))
    images = {c:(folder.parent/'pictures'/(c+'.png')).read_bytes() for c in COLORS}
    engine = DistributedEngine(cfg)
    try:
        write(folder/'marks.json',dict(ready=clock()))
        engine.tokenizer.eos_token_id = None
        if timed:
            steady(engine, images, folder)
        else:
            checks = engine.validate_graphs()
            assert len(checks)==4 and all(len(r['graphs'])==10 for r in checks)
            write(folder/'checks.json',checks)
            semantic(engine,images,folder)
    finally:
        engine.close()
        write(folder/'engine.json',engine.execution_stats())


if __name__ == '__main__':
    if sys.argv[1] == 'fixtures':
        fixtures(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[2]), sys.argv[1]=='images')
