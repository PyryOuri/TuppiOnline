"""Copy a minimal lite AI package after the full builder qualification passed."""
import hashlib
import json
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
ai = root / 'ai'
out = root / 'lite-ai'
qualification = json.loads((root / 'qualification/result.json').read_text())
assert qualification['passed'] and qualification['bot']['level'] == 'full'
assert [item['worlds'] for item in qualification['references']] == [128, 1024]
manifest = json.loads((ai / 'models/hosted-models.json').read_text())
model = 'vrpo3_final.lite.npz'
# Nelli 1.1 (tuppi_ai_lite_c1h_v2) plays the new base network's lite file; the server's
# lite manifest must list and verify it (tuppi_server.hosted._verified_model_manifest); so does
# Nelli 1.5 (tuppi_ai_lite_c1h_v3) with the suit-symmetric network's lite file, and Nelli 1.6
# (tuppi_ai_nelli16_sym64_v1) also with its look-ahead's small network, and Nelli 1.7
# (tuppi_ai_nelli17_p4sym64_v1) and Nelli 1.8 (tuppi_ai_nelli18_p4sym2_v1, Nelli 1.7 + Sym2) with P4's lite file.
models = (model, 'vrpo4_final.lite.npz', 'vrpo4sym_v1.lite.npz', 'vrpo4sym_small_v1.lite.npz', 'vrpo4sym_p4.lite.npz')
for name in models:
    assert hashlib.sha256((ai / 'models' / name).read_bytes()).hexdigest() == manifest[name], name
out.mkdir(exist_ok=False)
(out / 'tuppi_ai').mkdir()
# suitsym.py: Nelli 1.8's root-only Sym2 (tuppi_ai.lite imports it; numpy only).
for name in ('__init__.py', 'native.py', 'bridge.py', 'lite.py', 'compact.py', 'dan.py', 'suitsym.py'):
    shutil.copyfile(ai / 'tuppi_ai' / name, out / 'tuppi_ai' / name)
(out / 'native').mkdir()
shutil.copyfile(ai / 'native/libtuppi.so', out / 'native/libtuppi.so')
for name in ('tuppi_dan.c', 'tuppi_dan.h'):
    shutil.copyfile(ai / 'native' / name, out / 'native' / name)
(out / 'models').mkdir()
for name in models:
    shutil.copyfile(ai / 'models' / name, out / 'models' / name)
equity = 'equity_incumbent.json'
assert hashlib.sha256((ai / 'models' / equity).read_bytes()).hexdigest() == manifest[equity]
shutil.copyfile(ai / 'models' / equity, out / 'models' / equity)
(out / 'models/hosted-models.lite.json').write_text(json.dumps({name: manifest[name] for name in (*models, equity)}, indent=2) + '\n')
shutil.copytree(ai / 'models/compact', out / 'models/compact')
# Heidi 1.5 (compact controller mode 5) reads its own directory.
shutil.copytree(ai / 'models/compact_sym', out / 'models/compact_sym')
# The browser's Nelli 1.7 and 1.8 (mode 8 on P4; 1.8 with Sym2), checked natively in the final image (qualify_compact.py).
shutil.copytree(ai / 'models/compact_nelli17', out / 'models/compact_nelli17')
print(json.dumps({'lite_package': str(out), 'model_sha256': manifest[model], 'models': {name: manifest[name] for name in models}}))
