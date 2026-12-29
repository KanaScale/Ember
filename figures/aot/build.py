"""Rebuild the two AOT figures from the original local measurements.

Requires Python 3.10+, ReportLab, Arial (or DejaVu Sans), and pdftoppm.
Run from any directory. No model or GPU is needed.
"""
import csv
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOGS = ROOT / 'experiments/results'
TRACE = LOGS / 'vllm-foundry-fork-20261224' / 'Ffork-3'
CF = LOGS / 'startup-counterfactual-20261214' / 'analysis.json'
TIMELINE = ROOT / 'figures/timeline/stages.csv'
CF_CSV = ROOT / 'docs/figures/2026-12-14-startup-counterfactual.csv'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(name, columns, lines):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as stream:
        out = csv.writer(stream)
        out.writerow(columns)
        out.writerows(lines)


source = {(r['引擎'], r['阶段或事件']): r for r in rows(TIMELINE)}
specs = {
    'vLLM': [
        ('Model construction', '构造模型对象'),
        ('Memory profiling', '探测模型运行开销'),
        ('KV cache setup', '初始化 KV Cache'),
        ('Warm-up (3 stages)', '算子预热与调优', '模型执行预热', 'KV 容量探测预热'),
        ('Graph capture', 'CUDA Graph 捕获')],
    'SGLang': [
        ('Model construction', '构造模型对象'),
        ('Cache pool setup', '初始化缓存池'),
        ('Attention setup', '初始化注意力后端'),
        ('Prefill graph capture', 'Prefill 图捕获'),
        ('Decode graph capture', 'Decode 图捕获')]}
stages = {}
raw = []
for engine, groups in specs.items():
    previous = 0
    stages[engine] = {}
    for title, *names in groups:
        total = 0
        for name in names:
            item = source[engine, name]
            a, b, elapsed = [float(item[k]) for k in ('开始 (s)', '结束 (s)', '窗口 (s)')]
            assert previous <= a < b and abs(b - a - elapsed) < 1e-7
            raw.append([engine, title, item['计时来源'], a, b, elapsed])
            previous, total = b, total + elapsed
        stages[engine][title] = round(total, 7)
save_csv('cached-stages.csv', ['engine','plot_label','probe','start_s','end_s','window_s'], raw)

# Use monotonic event clocks. The time of request submission differs from Ready.
summary = read(TRACE/'summary.json')
config = read(TRACE/'spec.json')['kwargs']
env = read(TRACE/'command.json')['env']
assert config['tensor_parallel_size'] == 4 and config['compilation_config']['cudagraph_num_of_warmups'] == 0
assert env['VLLM_WORKER_MULTIPROC_METHOD'] == 'fork' and env['FOUNDRY_LOAD_ALLOW_COMPILE'] == '1'
assert summary['graph_ids'] == [list('0123456')]*4 and summary['skip_kv']
assert not summary['native_token_misses'] and not summary['native_text_misses']
assert read(TRACE/'cache.json')['all_resident']
events = read(TRACE/'first.json')
start = read(TRACE/'clock.json')['start']
ready = (read(TRACE/'marks.json')['ready']-start)/1e9
submit = (events['sent']-start)/1e9
token = (events['times'][0]-start)/1e9
ttft = (events['times'][0]-events['sent'])/1e9
assert 0 < ready < submit < token and abs(ttft*1000-summary['ttft_ms']) < 1e-6
assert abs(summary['ready']-ready)<1e-8 and abs(summary['first']-token)<1e-8
log = (TRACE/'server.log').read_text(encoding='utf-8',errors='replace')
after = log.split('ENGINE READY',1)[1]
assert log.count('Directly load AOT compilation') == after.count('Directly load AOT compilation') == 4
assert 'JIT compilation during inference: _compute_slot_mapping_kernel' in after
compile_time = float(re.search(r'torch\.compile took ([0-9.]+) s in total', after).group(1))
workers = [p.read_text() for p in TRACE.glob('p*.tsv')]
assert not any('CUDAGraph.capture_begin' in p for p in workers)
assert sum(p.count('restored@') == 7 for p in workers) == 4
save_csv('foundry-load.csv',['metric','seconds','basis'],[
    ['Engine ready',ready,'process launch'],['Request submitted',submit,'process launch'],
    ['First token',token,'process launch'],['First request TTFT',ttft,'request submission'],
    ['torch.compile',compile_time,'rank 0 log, includes AOT loading, not additive']])

records = read(CF)
ref = {r['run']:r for r in rows(CF_CSV)}
groups = [('warm','Full warm-up'), ('short','Reduced warm-up'), ('full','Ember InitPlan')]
ablation = []
for key, label in groups:
    r = records[key]
    m = r['measurements']
    assert r['evidence']['archive_digest']==records['warm']['evidence']['archive_digest']
    assert len(r['ranks']) == 4 and m['n'] == 133 and len(r['stages']['buckets']) == 10
    assert all(abs(m[f]-float(ref[key][f]))<1e-6 for f in ('ready','first','done'))
    warm = max(a['warmup'] or 0 for a in r['ranks'])
    assert abs(warm-r['stages']['warmup'])<1e-6
    ablation.append([label,key,warm,m['ready'],m['first'],m['done'],float(ref[key]['steady_tps']),float(ref[key]['request_mib'])])
save_csv('warmup-control.csv',['policy','source_key','warmup_max_rank_s','ready_s','first_token_s',
         'complete_32_tokens_s','steady_tokens_per_s','peak_request_MiB_per_GPU'],ablation)

fonts = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
for key, fname, fallback in (('R','arial','DejaVuSans'), ('B','arialbd','DejaVuSans-Bold')):
    path = fonts/(fname+'.ttf')
    if not path.exists():
        path = Path('/usr/share/fonts/truetype/dejavu')/(fallback+'.ttf')
    pdfmetrics.registerFont(TTFont(key,str(path)))

INK, NOTE, GRID = '#162a3e', '#455b70', '#d5dfe6'
TEAL, RUST, BLUE = '#087975', '#b44b16', '#285787'
W = 1220


class Figure:
    """One drawing in typographic coordinates, exported to vector PDF and SVG."""
    def __init__(self, stem, h, title):
        self.stem, self.h = stem,h
        scale = 7.15*72/W
        self.c = Canvas(str(HERE/(stem+'.pdf')),pagesize=(W*scale,h*scale))
        self.c.setTitle(title)
        self.c.setAuthor('Ember')
        self.c.scale(scale,scale)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img"><title>{escape(title)}</title>']
        self.box(0,0,W,h,'#ffffff')

    def box(self,x,y,w,h,color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x,self.h-y-h,w,h,stroke=0,fill=1)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def rule(self,x,y,u,v,color=GRID,width=1.3):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x,self.h-y,u,self.h-v)
        self.svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{color}" stroke-width="{width}"/>')

    def dot(self,x,y,r,color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x,self.h-y,r,stroke=0,fill=1)
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def label(self,x,y,s,size=20,color=INK,weight='R',align='start'):
        width = pdfmetrics.stringWidth(s,weight,size)
        left = x-width*{'start':0,'middle':.5,'end':1}[align]
        assert left>=0 and left+width<=W and 0<y<self.h,(s,left,width)
        self.c.setFillColor(HexColor(color))
        self.c.setFont(weight,size)
        self.c.drawString(left,self.h-y,s)
        bold = '700' if weight=='B' else '400'
        self.svg.append(f'<text x="{x}" y="{y}" font-family="Arial, DejaVu Sans, sans-serif" font-weight="{bold}" font-size="{size}" text-anchor="{align}" fill="{color}">{escape(s)}</text>')

    def save(self):
        self.c.showPage()
        self.c.save()
        (HERE/(self.stem+'.svg')).write_text('\n'.join(self.svg+['</svg>']),encoding='utf-8')
        for name, dpi in ((self.stem,335), (self.stem+'-preview',166)):
            subprocess.run(['pdftoppm','-r',str(dpi),'-singlefile','-png',str(HERE/(self.stem+'.pdf')),str(HERE/name)],check=True)


def stages_panel(fig, top):
    for left,engine,heading in [(24,'vLLM','(a)  vLLM 0.35.0 with cached AOT artifacts'),
                                 (636,'SGLang','(b)  SGLang 1.0.1 with a warm JIT cache')]:
        fig.label(left,top+32,heading,23,INK,'B')
        zero, length = left+217,246
        fig.label(left,top+69,'Selected stages',18,NOTE)
        fig.label(left+556,top+69,'Time (s)',18,NOTE,'R','end')
        for tick in range(0,13,3):
            x = zero+length*tick/12
            fig.rule(x,top+82,x,top+276,GRID if tick else '#96adbd',1.2)
            fig.label(x,top+69,str(tick),17,NOTE,'R','middle')
        for i,(title,val) in enumerate(stages[engine].items()):
            y = top+99+i*40
            color = RUST if 'capture' in title else TEAL
            end = zero+length*val/12
            fig.label(left,y+7,title,19)
            fig.rule(zero,y,end,y,color,4)
            fig.dot(end,y,6.7,color)
            fig.label(left+556,y+7,f'{val:.3f}',20,color,'B','end')
    fig.rule(607,top+10,607,top+277)


def main_chart():
    f = Figure('aot-gap',582,'Online work with warm compilation caches and restored graphs')
    stages_panel(f,0)
    f.rule(24,296,1194,296,'#aebdc9',1.6)
    f.label(24,337,'(c)  vLLM + Foundry (fork)',23,INK,'B')
    f.label(1193,337,'7 decode graphs restored per GPU, no new captures',20,NOTE,'R','end')
    x0,x1=32,1186
    xr=x0+(x1-x0)*ready/token
    xs=x0+(x1-x0)*submit/token
    f.label(x0,383,'Launch',19,NOTE)
    f.label(xr,383,f'Engine ready   {ready:.3f} s',20,BLUE,'B','end')
    f.label(x1,383,f'First token   {token:.3f} s',20,INK,'B','end')
    f.box(x0,400,xr-x0,49,BLUE)
    f.box(xs,400,x1-xs,49,RUST)
    f.label((x0+xr)/2,432,'Engine initialization',21,'#ffffff','B','middle')
    f.label((xs+x1)/2,432,f'First request TTFT   {ttft:.3f} s',19,'#ffffff','B','middle')
    f.rule(xr,390,xr,452,INK,2)
    f.rule(x1,390,x1,452,INK,2)
    f.rule(xs,452,xs,469,RUST,1.5)
    f.label(xs+10,476,f'Request sent at {submit:.3f} s',18,NOTE)
    f.label(24,510,'After Ready, all four ranks loaded cached AOT artifacts. The log also recorded a Triton JIT compilation.',20,INK)
    f.rule(24,531,1194,531)
    f.label(24,561,'Qwen3-32B BF16, TP4 on H20. Separate warm-cache launches. Panels (a) and (b) exclude weight loading.',18,NOTE)
    f.save()


def control_chart():
    f = Figure('warmup-control',416,'Online warm-up with the same 32 restored graphs per GPU')
    f.label(24,34,'Same graph archive, different online initialization',25,INK,'B')
    f.label(24,68,'Ember on Qwen3-32B BF16, TP4. Each GPU restored 10 decode and 22 prefill graphs. No online capture.',19,NOTE)
    x0,x1=267,784
    f.label(24,121,'LOAD policy',19,NOTE,'B')
    f.label(x0,121,'Time to first correct 32-token response (s)',19,NOTE,'B')
    f.label(1169,121,'Model warm-up (s)',19,NOTE,'B','end')
    for tick in range(0,9,2):
        x=x0+(x1-x0)*tick/8
        f.rule(x,142,x,309,GRID if tick else '#96adbd')
        f.label(x,335,str(tick),17,NOTE,'R','middle')
    for i,(label,_,warm,_,_,done,*rest) in enumerate(ablation):
        y=168+i*58
        color = [BLUE,BLUE,TEAL][i]
        f.label(24,y+7,label,21,INK,'B' if i==2 else 'R')
        x=x0+(x1-x0)*done/8
        f.box(x0,y-14,x-x0,28,color)
        f.label(x+11,y+7,f'{done:.3f}',21,color,'B')
        f.label(1169,y+7,f'{warm:.3f}',21,color,'B','end')
    f.rule(937,100,937,310)
    f.rule(24,355,1194,355)
    f.label(24,390,'Warm-up is the maximum across ranks. It can overlap other work and is included in response time.',19,NOTE)
    f.save()


if __name__ == '__main__':
    main_chart()
    control_chart()
    print(stages)
    print('Ready / submit / first / TTFT',ready,submit,token,ttft)
    print(ablation)
