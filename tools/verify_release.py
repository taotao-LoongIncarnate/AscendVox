#!/usr/bin/env python3
"""Offline verification using Python 3.10+ and the standard library, without extraction."""
import argparse
import gzip
import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

# Keep this verifier standalone on customer hosts. The build gate checks that
# the ordered CANN descriptors and ARM64 dependency pin still agree with it.
BASE = "sha256:5f3e719edaf03382efb679a7917f921108ed8cf1f8cf749b9d2bd8823fa61e58"
BASE_LAYERS_PIN = "4405c0db9c108aff1ec8baae6b8c14543df3efb5fed6370194addf3ae5e9baab"
ARM_DIFF_ID = "c0ca26554a2452b882f3294ecada183d92bfe473fc1ec3efe2ee49b4a087a323"
ARTIFACTS = frozenset(("app.sha256", "app.tgz", "ascendvox-arm64.tar", "dependencies.json", "deploy.sh",
                       "examples/short_client.py", "examples/transcribe_local.py", "image.json",
                       "requirements.lock", "verify_container.sh", "verify_release.py"))


def base_layers_pin(layers):
    rows = [[x["digest"], x["size"]] for x in layers]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def record(raw):
    def distinct(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate metadata key")
        return result

    def invalid(_):
        raise ValueError("nonfinite metadata")

    return json.loads(raw, object_pairs_hook=distinct, parse_constant=invalid)


def release_files(root, expected=None):
    """Bind all files, including the host scripts. Local checksums alone cannot prove origin."""
    listing = root / "SHA256SUMS"
    require(listing.is_file() and not listing.is_symlink() and 0 < listing.stat().st_size <= 8192,
            "missing or invalid release SHA256SUMS")
    raw = listing.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(expected is None or expected == digest, "release SHA256SUMS differs from the trusted digest")
    files = {}
    for line in raw.decode("ascii").splitlines():
        key, name = line.split("  ", 1)
        require(name in ARTIFACTS and name not in files and re.fullmatch("[a-f0-9]{64}", key),
                "unexpected, duplicate or invalid release entry")
        files[name] = key
    require(set(files) == ARTIFACTS, "missing release entry")
    for name in sorted(files, key=lambda k: k.endswith(".tar")):
        p = root / name
        require(p.is_file() and p.resolve(strict=True) == p and pin(p) == files[name],
                "missing, linked or modified artifact: " + name)
    return digest, files


class Meter:
    """Hash the entire uncompressed tar, including final padding, during one streaming scan."""
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data

    def finish(self):
        while self.read(1 << 20):
            pass
        return self.digest.hexdigest()


def dependencies(stream, root, proof):
    """Verify installed distribution layout and lock documents without loading any code."""
    meter = Meter(stream)
    inventory = (root / "dependencies.json").read_bytes()
    pins = record(inventory)
    require(len(pins) == proof["packages"] == 38, "expected 38 dependencies")
    locks = "".join(f"{name}=={item['version']} --hash=sha256:{item['sha256']}\n"
                    for name, item in sorted(pins.items())).encode()
    require(locks == (root / "requirements.lock").read_bytes(), "dependency locks disagree")
    expected = {"opt/whisper/dependencies.json": inventory,
                "opt/whisper/requirements.lock": locks}
    metadata = {"opt/whisper/site/" + pin["base"] + "/METADATA" for pin in pins.values()}
    require(len(metadata) == 38, "duplicate dependency base path")
    names = set()
    elf = 0
    with tarfile.open(fileobj=meter, mode="r|", bufsize=1 << 20) as layer:
        for m in layer:
            check_name(m.name)
            require(m.isfile() and m.name not in names and m.mode in (0o644, 0o755),
                    "invalid installed member " + m.name)
            names.add(m.name)
            if m.name.endswith(".dist-info/METADATA"):
                require(m.name in metadata, "unexpected installed distribution")
                metadata.remove(m.name)
            f = layer.extractfile(m)
            if m.name in expected:
                raw = expected.pop(m.name)
                require(m.size == len(raw) and f.read() == raw, "installed lock differs from release")
            elif f.read(4) == b"\x7fELF":
                header = f.read(16)
                require(header[:2] == b"\x02\x01" and header[14:] == b"\xb7\x00" and m.mode == 0o755,
                        "expected executable ARM64 ELF")
                elf += 1
    require(not expected and not metadata and elf == proof["arm64_elf"] and len(names) == proof["files"],
            "installed dependency coverage differs from metadata")
    require("opt/whisper/site/_ascend/torch_npu/__init__.py" in names and
            "opt/whisper/site/torch_npu/__init__.py" not in names and
            "usr/local/python3.11.14/lib/python3.11/site-packages/ascendvox.pth" in names,
            "missing CPU and NPU package isolation")
    return meter.finish()

def require(test, message):
    if not test:
        raise ValueError(message)

def sha(f):
    h=hashlib.sha256()
    while True:
        chunk=f.read(2**20)
        if not chunk: return h.hexdigest()
        h.update(chunk)

def pin(p):
    with p.open('rb') as f:
        return sha(f)

def check_name(name):
    p=PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in name
            and str(p)==name and name not in ('','.','..'), 'unsafe path '+name)

def files(archive):
    result={}
    for m in archive:
        check_name(m.name)
        require(m.isfile() and m.name not in result,'invalid or duplicate member '+m.name)
        result[m.name]=m
    return result

def image(root,deep,expected_manifest_sha256=None):
    root=root.resolve(strict=True)
    manifest_sha256,artifacts=release_files(root,expected_manifest_sha256)
    data=record((root/'image.json').read_bytes())
    name=data['archive']
    require(name=='ascendvox-arm64.tar','unexpected image name')
    bundle=root/name
    app=root/'app.tgz'
    require(bundle.stat().st_size==data['bytes'],'truncated image')
    app_pin=(artifacts['app.tgz']+'  app.tgz\n').encode()
    require(artifacts['app.tgz']==data['app_sha256'] and (root/'app.sha256').read_bytes()==app_pin,'wrong app')
    require(artifacts[name]==data['archive_sha256'],'image file digest mismatch')
    require(data['base']==BASE and data['architecture']=='linux/arm64','wrong base or architecture')
    print('Archive file verified',flush=True)
    expected={}
    with tarfile.open(app,'r:gz') as a:
        for k,m in files(a).items():
            require(m.mode==(0o755 if k.endswith('.sh') else 0o644),'application file permissions differ')
            require(not k.lower().endswith(('.safetensors','.wav','.pcm','.dpapi','.pem','.ckpt','.pt')), 'unexpected material '+k)
            expected[k]=(sha(a.extractfile(m)),m.mode)
        listing=a.extractfile('SHA256SUMS').read().decode('ascii').splitlines()
        entries={}
        for line in listing:
            key,rel=line.split('  ',1)
            require(rel not in entries and expected[rel][0]==key, 'app file mismatch '+rel)
            entries[rel]=key
        require(set(expected)==set(entries)|{'SHA256SUMS'} and entries
                and len(expected)==data['app_layer']['files'],'missing inventory or file count mismatch')
    with tarfile.open(bundle,'r:') as archive:
        table=files(archive)
        checked={'manifest.json','index.json','oci-layout'}
        def doc(k):
            require(table[k].size<2**20,'unexpected JSON length')
            return record(archive.extractfile(k).read())
        def blob(d):
            full=d['digest']
            require(re.fullmatch('sha256:[a-f0-9]{64}',full),'invalid digest')
            key='blobs/sha256/'+full[7:]
            require(table[key].size==d['size'] and full[7:]==sha(archive.extractfile(key)), 'wrong blob '+key)
            checked.add(key)
            return key
        require(doc('oci-layout')['imageLayoutVersion']=='1.0.0','bad OCI layout')
        [ref]=doc('index.json')['manifests']
        require(ref['platform']==dict(architecture='arm64',os='linux')
                and ref['annotations']['org.opencontainers.image.ref.name']==data['tag'],
                'OCI deployment target differs')
        [legacy]=doc('manifest.json')
        image=doc(blob(ref))
        config_key=blob(image['config'])
        config=doc(config_key)
        require(config['os']=='linux' and config['architecture']=='arm64' and
                config['config']['Entrypoint']==['/opt/whisper/bin/whisper-entry'],'architecture/entrypoint')
        require(data['manifest']==ref['digest'] and data['config']==image['config']['digest'] and
                data['tag']=='ascendvox:registered-arm64','image identity')
        require(data['app_sha256']==config['config']['Labels']['io.whisper.app.sha256'],'app identity')
        require(config['config']['Labels']['org.opencontainers.image.base.digest']==BASE
                and config['config']['Labels']['org.opencontainers.image.base.name']==data['gallery']
                and base_layers_pin(image['layers'][:6])==BASE_LAYERS_PIN,'CANN source mismatch')
        environment=config['config']['Env']
        for key,value in dict(WHISPER_INVENTORY=expected['SHA256SUMS'][0], WHISPER_REGISTRY='/state/models',
                              HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                              PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1').items():
            require([v for v in environment if v.startswith(key+'=')]==[key+'='+value],
                    'missing or conflicting environment setting '+key)
        require(len(image['layers'])==len(config['rootfs']['diff_ids'])==8,'layer count')
        require(sum(not s.get('empty_layer',False) for s in config['history'])==8,'history size')
        paths=[]
        for i,(layer,diff) in enumerate(zip(image['layers'],config['rootfs']['diff_ids'])):
            item=blob(layer)
            require(re.fullmatch('sha256:[a-f0-9]{64}',diff),'invalid rootfs digest')
            if i>=6:
                proof=data['requirements_layer' if i==6 else 'app_layer']
                require(layer['size']==proof['bytes'] and layer['digest']=='sha256:'+proof['sha256']
                        and diff=='sha256:'+proof['diff_id'],'layer metadata differs from OCI manifest')
                if i==6:
                    require(proof['diff_id']==ARM_DIFF_ID and proof['packages']==38,
                            'unapproved ARM64 dependency layer')
            if deep or i==7:
                with gzip.GzipFile(fileobj=archive.extractfile(item)) as f:
                    actual=dependencies(f,root,proof) if i==6 else sha(f)
                    require('sha256:'+actual==diff,'decompressed layer mismatch')
            paths.append(item)
            print('Layer',i+1,'OK',flush=True)
        require(checked==table.keys(),'unexpected image content')
        require(legacy==dict(Config=config_key,Layers=paths,RepoTags=[data['tag']]),'Docker and OCI details differ')
        actual={}
        with tarfile.open(fileobj=archive.extractfile(paths[-1]),mode='r:gz')as layer:
            runtime=files(layer)
            require({'opt/whisper/bin/whisper-entry','opt/whisper/app.sha256'}<=runtime.keys(),
                    'missing entry point or application pin')
            for k,m in runtime.items():
                if k=='opt/whisper/bin/whisper-entry':
                    require(m.mode==0o755 and sha(layer.extractfile(m))==data['app_layer']['entrypoint_sha256'],
                            'entry permissions or content')
                elif k=='opt/whisper/app.sha256':
                    require(m.mode==0o644 and layer.extractfile(m).read()==app_pin,'app pin')
                else:
                    require(k.startswith('opt/whisper/app/'),'unexpected runtime path')
                    actual[k[16:]]=(sha(layer.extractfile(m)),m.mode)
        require(expected==actual,'app source/permissions differ in container')
    sh=(root/'deploy.sh').read_text('utf-8')
    for key,value in dict(want=data['config'],digest=data['archive_sha256'],tag=data['tag']).items():
        require([s for s in sh.splitlines() if s.startswith(key+'=')]==[key+"='"+value+"'"],'deployment '+key)
    require('ascendvox-'+data['config'][7:23]+'-card-' in sh,'deployment volume ID')
    return dict(ok=True,files=len(expected),image=data['config'],application=data['app_sha256'],
                deep=deep,architecture=data['architecture'],layers=len(paths),release_sha256=manifest_sha256,
                external_digest_checked=expected_manifest_sha256 is not None,artifacts=len(artifacts),
                arm64_packages_checked=38 if deep else None)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--deep',action='store_true',help='also decompress and verify all layer diff IDs')
    p.add_argument('--expected-manifest-sha256',help='trusted digest of the complete release SHA256SUMS')
    opts=p.parse_args()
    try:
        print(json.dumps(image(opts.directory,opts.deep,opts.expected_manifest_sha256)))
    except (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, tarfile.TarError) as exc:
        p.exit(1,'Release verification failed: '+str(exc)+'\n')
