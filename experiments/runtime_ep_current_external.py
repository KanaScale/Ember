from pathlib import Path
import subprocess,json,sys
import runtime_ep_three_framework_comparison as measure
ROOT=Path('/home/kanascale/Ember')
OUT=ROOT/'experiments/runs/ep-current-external-20261211'
OUT.mkdir(exist_ok=True)
measure.GPUS=('0','1','2','3');measure.LEASE='r_5c67800633b14b2aacd8f1140f173c4b'
measure.ARCHIVE=ROOT/'experiments/runs/ep-next-route-20261211/archive-route-logits'
versions={}
for name,python in [('sglang',measure.SG_PYTHON),('vllm',measure.VLLM_PYTHON)]:
 code="import importlib.metadata as m,json; print(json.dumps({k:m.version(k) for k in "+repr([name,'torch','flashinfer-python','transformers'])+"}))"
 versions[name]=json.loads(subprocess.check_output([python,'-c',code],text=True))
measure.write(OUT/'versions.json',versions)
assert versions['sglang']['sglang']=='1.0.0' and versions['vllm']['vllm']=='0.35.0'
before=measure.identity();measure.write(OUT/'identity-before.json',before)
(OUT/'dirty.patch').write_bytes(subprocess.check_output(['git','diff','--binary','HEAD'],cwd=ROOT))
for arm in ['sglang','vllm']:
 measure.run_arm(arm,OUT/arm)
 assert measure.identity()==before
measure.write(OUT/'identity-after.json',measure.identity())
