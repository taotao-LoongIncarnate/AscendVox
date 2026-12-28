"""Trusted R37 source closure and the two immutable parent archives. No data or scoring."""
import hashlib, io, json, sys, tarfile, tempfile
from pathlib import Path, PurePosixPath
from types import ModuleType

sys.dont_write_bytecode = True
D = Path(__file__).resolve().parent
ROOT = D.parent
R37 = ROOT / 'offdeploy37'
ARC = ROOT / 'offline34/p34.tgz'
SRC = 'engine/l20_ready/app/asr_adaptation'
PINS = {
    'ingest37': 'e8a9fca64c2d0c5811a483b03182657775ad027712240eb41138fa305fa169ae',
    'native37': '740a88655cb2b8a581ecc69d0872bd2c3a851dafc52d1f55bf5d7d4abdc32cdb',
    'resident37': '87cb775c113e4fc5af35e00f23ddeae916694c5c3627367d1636e54a4779f293',
    'run37': 'bee31bd2343f64683036ed160d32b46acaf613316e234a2411d4dfdc9982ecf0',
}

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')

for module, expected in PINS.items():
    path = R37 / (module + '.py')
    check(file_sha(path) == expected, 'R37 changed ' + module)
    if module in sys.modules:
        check(Path(sys.modules[module].__file__).resolve() == path, 'R37 module shadow')
sys.path.insert(0, str(R37))
from ingest37 import MODEL, P34, CROSS, PCM_LIMIT, EVIDENCE
from native37 import parent, PIN, SOURCE
from resident37 import FC1, DIRECTIONS, WIDTHS

def p34():
    blob = ARC.read_bytes()
    check(sha(blob) == P34, 'P34 archive changed')
    files = {}
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for obj in tar:
            if obj.isdir():
                continue
            name = obj.name.removeprefix('p34/')
            p = PurePosixPath(name)
            check(obj.isfile() and obj.name == 'p34/' + name and str(p) == name
                  and not p.is_absolute() and '..' not in p.parts and not set('\\:') & set(name)
                  and name not in files, 'P34 invalid member')
            files[name] = tar.extractfile(obj).read()
    parent()
    import registry22
    registry22.table(files, 'release.sha256')
    registry22.table(files, 'engine/SHA256.txt', 'engine/')
    registry22.npy(files['directions19.npy'], '<f4', (8,3,20,64,32), DIRECTIONS)
    check(files['directions19.sha256'].decode().strip() == DIRECTIONS, 'directions digest')
    for k,(old,new) in {'engine/b2_serve/serve.py': ('248dde7ce55df2810ed3dc3f8b952db1a8fd5ebda7851fbca7a99f4f2a8eb9fe', '72f7fb166906616e08eb8ed986c773ca4f4624c31631bd450f085e8ce1abc8d8'), 'engine/b2_fast/b2_fast.py': ('d054ea7252ed5bee47e8579997a788ed8ff55cf2df20c2e6fea69a7b12985d7c', 'c6bccf0fe43c04df6b6b09146e4c7c6b3c546937bf37acc1a7b985af62d131ad'), 'engine/b2_fast/adaptive/adaptive.py': ('613aa254128639a66270b09ac80a33ae696894f1e67c1c46980945a68e8f4ad9', 'bbbd94987b35a86c5a200295f1502cb17fdabb2371697a1d927604e22b5d19f2'), 'engine/b2_round2/v11/sawrapper.py': ('764b272276b18c6d5d2d478ff174120a521059ee8cfb599cdcfa9a94265d4d82', '1f42854f6c9e9d0898e20f979647f23dace032f8acdced96ef05e1db30ded899'), 'engine/b2_round2/v11/npu_mel.py': ('1323694e2c8de2e6aa101502821e02f67893cdecbbb5a74be489d50f0e5e253b', '1d8a3067fc7720c07d96b0314d5dcb03510e5c7a6a57a20f8373f80fda3e9200'), 'engine/l20_ready/app/asr_adaptation/whisper_backend.py': ('2ed5eca56236e13b1f64bfa713ca6d9b313a0686c327f9cdfc320599835e289c', 'ee33081b6f8c4f4c197c3e9d5cc93db06c5f98f813899588fcb49d928114d94f'), 'prefill_opt.py': ('69edee55960d68af6739ac9df30541ca31bbd730da1d9901f4fe9fb7aa0a1c11', '8848f83a64d71f273a10f69b9dc139c95995e0f1d19674621093c941df866770'), 'engine/b2_round2/r2/flat40.cmd': ('3d5d70a4c39dd7401c7adbd5f84ea32d57672530658afe41417bb822c3d49516', 'fa6996397a146356cc78a5b028ce888f10c0575710d9733f78d330e707955d49')}.items():
        check(sha(files[k]) == old, k)
        files[k]=files[k].replace(b'910B2',b'910B3')
        check(sha(files[k]) == new, k)
    return files

def write_new(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as output:
        output.write(raw)

def native_files():
    files = parent().unpack('rank19')
    for name in ('whisper_backend.py', 'runner.py', 'whisper_models/snapshots.py', 'whisper_models/models.lock.json'):
        check(SRC + '/' + name in files, 'incomplete backend')
    return files

def verify_model(files, model_dir):
    """Run the actual upstream file lock and safetensors header verifier, not torch inference."""
    key = SRC + '/whisper_models/'
    with tempfile.TemporaryDirectory(dir=D) as prefix:
        dest = Path(prefix) / 'whisper_models'
        for name in ('snapshots.py', 'models.lock.json'):
            write_new(dest/name, files[key + name])
        mod = ModuleType('verified_snapshots39')
        mod.__file__ = str(dest/'snapshots.py')
        exec(compile(files[key+'snapshots.py'], mod.__file__, 'exec'), vars(mod))
        status = mod.verify_snapshot('naijavox', Path(model_dir).resolve(strict=True))
    check(status['weights_sha256'] == MODEL and status['encoder_layers'] == status['decoder_layers'] == 32
          and status['mel_bins'] == 128, 'wrong model geometry')
    return status
