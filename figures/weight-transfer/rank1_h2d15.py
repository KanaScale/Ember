"""Draw the 15th H2D submission for Qwen3-32B BF16 TP4, rank 1.

Run python -B rank1_h2d15.py [rank_1/weight-transfer.bin]. Without the archive,
use the two decoded PlannedRead records below. Both h20 archives contain the
same rank_1/weight-transfer.bin under experiments/runs:
  weight-transfer-20261215/archive
  service-20261217/archive-p17a
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

from build import Figure, INK, NOTE, LINE, BLUE, TEAL, PALETTE, MIB
from ember.weights.weight_transfer import READ, SLOT_BYTES, compile_reads


STEM = 'qwen3-32b-tp4-rank1-h2d15'
SHA = 'b2f8246488d70772dfa53a3bec9ff6c564112ffb38184d7e28cc862a9aa9e0ee'
NAME = 'model.layers.2.mlp.gate_up_proj.weight'
BASE = 923_772_416
HALF = 6_400 * 5_120 * 2
# dst, bytes, width, pitch, zero-based file, source offset, partner, gate, copy_bytes
ROWS = [(939_514_368, 49_794_048, 1, 1, 0, 3_587_499_408, 0, 0, 0),
        (989_308_416, 17_314_816, 1, 1, 1,   327_695_312, 0, 0, 67_108_864)]
LABELS = ('Gate tail', 'Up head')
GREY, EDGE = '#EDF1F4', '#8DA0AE'


def verify():
    if len(sys.argv) > 1:
        raw = Path(sys.argv[1]).read_bytes()
        assert sha256(raw).hexdigest() == SHA
        header, _, body = raw.partition(b'\n')
        version, rank, tp, src, views, slot, _ = json.loads(header)
        assert (version, rank, tp, slot) == (1, 1, 4, SLOT_BYTES)
        assert views[NAME]['offset'] == BASE and views[NAME]['shape'] == [12800, 5120]
        assert len(src['shards']) == 17
        copies, pending = [], []
        for row in READ.iter_unpack(body):
            pending.append(row)
            if row[-1]:
                copies.append(pending)
                pending = []
        assert not pending and len(copies) == 245 and copies[14] == ROWS
    assert [tuple(r) for r in compile_reads([r[:-1] for r in ROWS], SLOT_BYTES)] == ROWS
    assert ROWS[0][0] + ROWS[0][1] == ROWS[1][0] == BASE + HALF
    assert sum(r[1] for r in ROWS) == SLOT_BYTES == 64*MIB
    assert 2*HALF == 125*MIB


def plan(f):
    f.svg.append('<g id="save-plan">')
    f.text(8, 16, 'Two checkpoint files, one GPU copy', 12.7, INK, True, 'start')
    f.text(516, 16, 'Qwen3-32B BF16   /   TP4   /   Rank 1   /   H2D #15', 10, NOTE, True, 'end')
    f.line(8, 24, 516, 24, NOTE, .95)
    f.text(8, 46, 'SAVE', 11.2, BLUE, True, 'start')
    f.text(8, 60, 'Transfer plan', 9.3, NOTE, True, 'start')
    f.line(77, 31, 77, 78, LINE)
    f.text(87, 37, 'Source range', 9, NOTE, True, 'start')
    cols = [253, 335, 421, 509]
    for x, title in zip(cols, ['File offset (B)', 'Length (B)', 'GPU offset (B)', 'H2D copy (B)']):
        f.text(x, 37, title, 9, NOTE, True, 'end')
    f.line(85, 42, 516, 42)
    for i, (dst, n, _, _, _, off, _, _, copy) in enumerate(ROWS):
        y = 55+i*18
        color = PALETTE[i][0]
        f.rect(87, y-7.6, 3, 9, color)
        f.text(95, y, LABELS[i], 9.5, color, True, 'start')
        if copy:
            f.rect(441, y-11.6, 75, 16.5, '#E5EDF4')
        for col, value in zip(cols, (off, n, dst, copy)):
            strong = col == cols[-1] and copy != 0
            f.text(col, y, f'{value:,}', 9.45, INK, strong, 'end')
    f.line(85, 60.5, 516, 60.5, '#CFDBE2', .5)
    f.line(8, 85, 516, 85, NOTE, .9)
    f.svg.append('</g>')


def flow(f):
    # Show both rank-local weight slices at the same scale as the destination.
    # Each source strip is a crop of a separate checkpoint file.
    x0, half, gap = 104, 388/2, 22
    mid = x0+half
    a = mid-ROWS[0][1]*half/HALF
    b = mid+ROWS[1][1]*half/HALF
    center = (a+b)/2
    f.svg.append('<g id="load">')
    f.text(8, 103, 'LOAD', 11.2, TEAL, True, 'start')
    f.text(8, 119, 'File ranges', 9.3, NOTE, True, 'start')
    for i, (left, right, dx) in enumerate(((a, mid, -gap), (mid, b, gap))):
        color, tint = PALETTE[i]
        file = ROWS[i][4]+1
        x = x0+i*half+dx
        f.text(x+half/2, 101, f'model-{file:05d}-of-00017.safetensors', 9.5, INK, True)
        f.rect(x, 107, half, 20, GREY, EDGE, .7)
        f.rect(left+dx, 107, right-left, 20, tint, color, .9)
        m = (left+right)/2
        f.text(m+dx, 120.5, LABELS[i], 9.7, color, True)
        # The two distinct reads fill adjacent slices of the same pinned slot.
        f.path([('M',m+dx,127.6), ('C',m+dx,138,m,138,m,148)], color, 1.5)
        f.tip(m, 153, color, 6, 6)
        f.text(m+dx/2+(-11 if i==0 else 11),143, 'pread', 9.3, color,
               False, 'end' if i==0 else 'start')
        f.rect(left, 155, right-left, 21, tint, color, .95)
        f.text(m, 169, f'{ROWS[i][1]/MIB:.2f} MiB', 9.5, color, True)
    f.text(8, 169, 'Pinned host buffer', 9.55, INK, True, 'start')
    f.rect(395, 161.5, 13, 8, GREY, EDGE, .7)
    f.text(414, 169, 'Outside this transfer', 9.3, NOTE, False, 'start')
    f.path([('M',a,179),('L',a,183),('L',b,183),('L',b,179)], INK, 1)
    f.line(center, 183, center, 201, INK, 2.5)
    f.tip(center, 209, INK, 9.5, 9)
    f.text(center-10, 199.5, 'One 64 MiB H2D copy', 10.3, INK, True, 'end')
    f.text(center+10, 199.5, 'cudaMemcpyAsync', 9.6, NOTE, False, 'start')
    f.text(8, 218.5, 'Fused GPU weight', 9.55, INK, True, 'start')
    f.text(8, 230.5, 'Layer 2 MLP', 9.3, NOTE, False, 'start')
    f.rect(x0, 211, 2*half, 22, GREY, EDGE, .75)
    for i, (left, right) in enumerate(((a, mid), (mid, b))):
        color, tint = PALETTE[i]
        f.rect(left, 211, right-left, 22, tint, color, .95)
        f.text((left+right)/2, 225.5, LABELS[i], 9.65, color, True)
        x = x0+half*i
        f.path([('M',x+.4,236),('L',x+.4,240),('L',x+half-.4,240),('L',x+half-.4,236)], NOTE, .75)
        f.text(x+half/2, 252, ('Gate' if i == 0 else 'Up')+' (62.5 MiB)', 9.5, NOTE, True)
    f.svg.append('</g>')


if __name__ == '__main__':
    verify()
    drawing = Figure(stem=STEM, height=260, title='Ember weight transfer plan for Qwen3-32B TP4, rank 1, H2D 15',
                     desc='Layer 2. The CPU reads the last 49,794,048 bytes of the local Gate slice from '
                          'file 1 and the first 17,314,816 bytes of Up from file 2 into a pinned buffer. '
                          'A single 64 MiB transfer writes both ranges to the fused GPU weight.')
    plan(drawing)
    flow(drawing)
    drawing.save()
