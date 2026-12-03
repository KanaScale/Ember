"""Relink the qualified native objects with only the host memset validator changed."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

root, destination, source = map(Path, sys.argv[1:])
destination.mkdir(parents=True, exist_ok=False)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
expected = 'f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f'
log = (root / 'ember-native-owner-dedupe-build.log').read_text()
link = shlex.split(next(line for line in reversed(log.splitlines())
                        if line.startswith('c++ ') and ' -shared ' in line))
output_index = link.index('-o') + 1
baseline = destination / 'baseline.so'
link[output_index] = str(baseline)
subprocess.run(link, cwd=root, check=True)
if sha(baseline) != expected:
    raise ValueError('existing native objects no longer reproduce qualified baseline')
build = root / 'build/temp.linux-x86_64-cpython-312'
commands = subprocess.check_output(['ninja', '-C', str(build), '-t', 'commands'], text=True)
compile_cmd = shlex.split(next(line for line in commands.splitlines()
                              if 'current_v2_native_host_preflight.cpp' in line))
old_object = compile_cmd[compile_cmd.index('-o') + 1]
new_object = destination / 'current_v2_native_host_preflight.o'
compile_cmd = [str(source) if x.endswith('/csrc/current_v2_native_host_preflight.cpp')
               else str(new_object) if x == old_object
               else str(new_object) + '.d' if x == old_object + '.d'
               else x for x in compile_cmd]
subprocess.run(compile_cmd, cwd=root, check=True)
overlay = destination / 'overlay'
shutil.copytree(root / 'overlay-lookup-owner', overlay)
binary = overlay / 'foundry/ops.cpython-312-x86_64-linux-gnu.so'
link = [str(new_object) if x == old_object else x for x in link]
link[output_index] = str(binary)
subprocess.run(link, cwd=root, check=True)
receipt = dict(baseline_sha256=sha(baseline), binary_sha256=sha(binary),
               source_sha256=sha(source), compile=compile_cmd, link=link,
               objects={x: sha(x) for x in link if x.endswith('.o')},
               hook_sha256=sha(overlay / 'foundry/libcuda_hook.so'))
(destination / 'build-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
