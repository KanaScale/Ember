"""CPU-only provenance checks before and after the isolated stock comparison."""
import base64
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
label = sys.argv[2]
runs = root.parent
stock = runs/'stock-load-20261204'
identity = json.loads((stock/'stock-identity.json').read_text())
for folder, hashes in ((stock/'sglang-original', identity['sglang_source_files']),
                       (stock/'stock-runtime', identity['foundry_original_files'])):
    for name, digest in hashes.items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest, name
count = 0
for name, digest, size in csv.reader((stock/'foundry-original-RECORD.csv').read_text().splitlines()):
    if name.startswith('foundry/') and digest.startswith('sha256='):
        data = (stock/'stock-runtime'/name).read_bytes()
        actual = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        assert actual == digest.split('=', 1)[1] and len(data) == int(size), name
        count += 1
source = runs/'weight-layout-20261206/source-v2'
ember = json.loads((runs/'weight-layout-20261206/identity-v2.json').read_text())
assert all(hashlib.sha256((source/n).read_bytes()).hexdigest() == h for n,h in ember['production'].items())
dist = importlib.metadata.distribution('flashinfer-python')
shared_count = 0
for entry in dist.files:
    if entry.hash is not None and entry.hash.mode == 'sha256':
        data = dist.locate_file(entry).read_bytes()
        assert base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=') == entry.hash.value, str(entry)
        shared_count += 1
runtime = runs/'restore-native-pipeline-20261204/runtime-v4/foundry'
libraries = [runtime/'libfoundry_ops.so', runtime/'libcuda_hook.so',
    runs/'blas-workspace-20261206/native-v2/ember_blas_workspace.so']
result = {'stock_source_and_wheel_match': True, 'stock_wheel_files': count,
    'ember_production_files': len(ember['production']), 'ember_source_sha256': ember['source_sha256'],
    'flashinfer_version': dist.version, 'flashinfer_record_files': shared_count,
    'ember_libraries': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in libraries}}
(root/(label+'.json')).write_text(json.dumps(result, indent=2))
(root/'stock-identity.json').write_text(json.dumps(identity, indent=2))
print(json.dumps(result, indent=2))
