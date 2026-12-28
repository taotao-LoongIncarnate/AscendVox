"""Build miniature OCI and legacy layouts in memory. Never run a daemon or image."""
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import verify_release as verify


def encoded(value):
    return json.dumps(value, sort_keys=True).encode()


def digest(raw):
    return sha256(raw).hexdigest()


def tar(members, compressed=True):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w') as archive:
        for k, raw in members.items():
            entry = tarfile.TarInfo(k)
            entry.size = len(raw)
            entry.mode = 0o755 if k.endswith(('.sh', 'whisper-entry', '.so')) else 0o644
            archive.addfile(entry, io.BytesIO(raw))
    raw = stream.getvalue()
    return gzip.compress(raw, mtime=0) if compressed else raw


def packages(fault):
    pins = {f'package-{i:02}': dict(version='1', sha256=digest(str(i).encode()),
                                  base=f'wheel_{i:02}-1.dist-info') for i in range(38)}
    locks = ''.join(f"{k}==1 --hash=sha256:{v['sha256']}\n" for k, v in pins.items()).encode()
    members = {'opt/whisper/site/' + item['base'] + '/METADATA': b'private fixture' for item in pins.values()}
    members['opt/whisper/requirements.lock'] = b'other' if fault == 'inner_lock' else locks
    members['opt/whisper/dependencies.json'] = encoded(pins)
    members['opt/whisper/site/_ascend/torch_npu/__init__.py'] = b''
    members['usr/local/python3.11.14/lib/python3.11/site-packages/ascendvox.pth'] = b''
    members['opt/whisper/site/lib.so'] = b'\x7fELF\x02\x01' + b'\0' * 12 + bytes((62 if fault == 'elf' else 183, 0))
    if fault == 'cpu':
        members['opt/whisper/site/torch_npu/__init__.py'] = b''
    if fault == 'metadata':
        members.pop(next(iter(members)))
    return members, {'dependencies.json': encoded(pins), 'requirements.lock': locks}


def fixture(root, fault=''):
    """No supplied bytes or real image data enter the synthetic layer pins."""
    app = {'start.sh': b'fixture'}
    app['SHA256SUMS'] = (digest(app['start.sh']) + '  start.sh\n').encode()
    frozen = tar(app)
    stamp = (digest(frozen) + '  app.tgz\n').encode()
    files = {'app.tgz': frozen, 'app.sha256': stamp}
    content = {'opt/whisper/app/' + k: v for k, v in app.items()}
    entry = b'fixture'
    if fault != 'missing_entry':
        content['opt/whisper/bin/whisper-entry'] = entry
    if fault != 'missing_stamp':
        content['opt/whisper/app.sha256'] = stamp
    deps, locks = packages(fault)
    files.update(locks)
    layers = [tar({f'base/{i}': b''}) for i in range(6)] + [tar(deps), tar(content)]
    index = {}
    def descriptor(raw):
        pin = digest(raw)
        index['blobs/sha256/' + pin] = raw
        return dict(digest='sha256:' + pin, size=len(raw))
    descriptors = [descriptor(blob) for blob in layers]
    base_pin = verify.base_layers_pin(descriptors[:6])
    diffs = ['sha256:' + digest(gzip.decompress(blob)) for blob in layers]
    env = ['WHISPER_INVENTORY=' + digest(app['SHA256SUMS']), 'WHISPER_REGISTRY=/state/models',
           'TRANSFORMERS_OFFLINE=1', 'HF_HUB_OFFLINE=1', 'HF_HUB_DISABLE_TELEMETRY=1',
           'PYTHONNOUSERSITE=1', 'PYTHONDONTWRITEBYTECODE=1']
    if fault == 'inventory':
        env[0] = 'WHISPER_INVENTORY=' + '0' * 64
    if fault == 'duplicate_env':
        env.append(env[2])
    labels = {'io.whisper.app.sha256': digest(frozen), 'org.opencontainers.image.base.digest': verify.BASE,
              'org.opencontainers.image.base.name': 'local'}
    cfg = dict(os='linux', architecture='arm64', rootfs=dict(diff_ids=diffs), history=[{}] * 8,
               config=dict(Entrypoint=['/opt/whisper/bin/whisper-entry'], Labels=labels, Env=env))
    config = descriptor(encoded(cfg))
    manifest = descriptor(encoded(dict(config=config, layers=descriptors)))
    tag = 'ascendvox:registered-arm64'
    manifest.update(platform=dict(os='linux', architecture='arm64'),
                    annotations={'org.opencontainers.image.ref.name': tag})
    index['index.json'] = encoded(dict(manifests=[manifest]))
    index['oci-layout'] = encoded(dict(imageLayoutVersion='1.0.0'))
    index['manifest.json'] = encoded([dict(Config='blobs/sha256/' + config['digest'][7:], RepoTags=[tag],
                                            Layers=['blobs/sha256/' + x['digest'][7:] for x in descriptors])])
    archive = tar(index, compressed=False)
    def proof(i, **kwargs):
        return dict(sha256=digest(layers[i]), diff_id=diffs[i][7:], bytes=len(layers[i]), **kwargs)
    application = proof(7, files=len(app), entrypoint_sha256=digest(entry))
    requirements = proof(6, files=len(deps), packages=38, arm64_elf=1)
    if fault == 'app':
        application['entrypoint_sha256'] = '0' * 64
    if fault == 'layer':
        requirements['bytes'] += 1
    meta = dict(base=verify.BASE, archive='ascendvox-arm64.tar', tag=tag, architecture='linux/arm64',
                gallery='local', config=config['digest'], manifest=manifest['digest'], archive_sha256=digest(archive),
                bytes=len(archive), app_sha256=digest(frozen), requirements_layer=requirements, app_layer=application)
    if fault == 'architecture':
        meta['architecture'] = 'linux/amd64'
    template = (ROOT / 'deployment/image/deploy-template.sh').read_text()
    template = template.replace('__IMAGE_ID__', config['digest'][7:]).replace('__TAR_SHA__', digest(archive))
    template = template.replace('__SHORT_ID__', config['digest'][7:23])
    if fault == 'deployment':
        template = template.replace("want='sha256:", "previous='sha256:")
    files.update({'image.json': encoded(meta), meta['archive']: archive, 'deploy.sh': template.encode()})
    (root / 'examples').mkdir(exist_ok=True)
    sums = []
    for name in sorted(verify.ARTIFACTS):
        raw = files.get(name, b'fixture')
        path = root / name
        path.write_bytes(raw)
        sums.append(digest(raw) + '  ' + name + '\n')
    listing = ''.join(sums).encode()
    (root / 'SHA256SUMS').write_bytes(listing)
    return base_pin, diffs[6][7:], digest(listing)


class Image(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.root = Path(place.name).resolve()

    def check(self, fault='', *, deep=True, stale_base=False, stale_arm=False):
        base, arm, manifest = fixture(self.root, fault)
        # Only this generated in-memory image gets fixture pins.
        with patch.object(verify, 'BASE_LAYERS_PIN', '0' * 64 if stale_base else base), \
                patch.object(verify, 'ARM_DIFF_ID', '0' * 64 if stale_arm else arm), redirect_stdout(io.StringIO()):
            return verify.image(self.root, deep, manifest)

    def test_complete_local_oci_and_docker(self):
        result = self.check()
        self.assertTrue(result['external_digest_checked'])
        self.assertEqual(result['release_sha256'], digest((self.root / 'SHA256SUMS').read_bytes()))
        self.assertEqual(result['artifacts'], 11)
        self.assertEqual(result['arm64_packages_checked'], 38)
        shallow = self.check(deep=False)
        self.assertIsNone(shallow['arm64_packages_checked'])
        self.assertEqual(shallow['release_sha256'], digest((self.root / 'SHA256SUMS').read_bytes()))

    def test_release_digest_without_external_pin_is_not_a_trust_claim(self):
        base, arm, manifest = fixture(self.root)
        with patch.object(verify, 'BASE_LAYERS_PIN', base), patch.object(verify, 'ARM_DIFF_ID', arm), \
                redirect_stdout(io.StringIO()):
            result = verify.image(self.root, True)
        self.assertFalse(result['external_digest_checked'])
        self.assertEqual(result['release_sha256'], manifest)

    def test_sealed_payloads_must_still_match_policies(self):
        for fault in ('missing_entry', 'missing_stamp', 'app', 'deployment', 'architecture',
                      'inventory', 'duplicate_env', 'layer', 'metadata', 'inner_lock', 'cpu', 'elf'):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.check(fault)
        for opts in (dict(stale_arm=True), dict(stale_base=True)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.check(**opts)

    def test_manifest_paths_and_pins(self):
        _, _, pin = fixture(self.root)
        manifest = self.root / 'SHA256SUMS'
        raw = manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, 'trusted digest'):
            verify.release_files(self.root, '0' * 64)
        for changed in (raw + raw, raw.split(b'\n', 1)[1], raw.replace(b'deploy.sh', b'../deploy.sh')):
            manifest.write_bytes(changed)
            with self.assertRaises(ValueError):
                verify.release_files(self.root)
        manifest.write_bytes(raw)
        script = self.root / 'verify_container.sh'
        script.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'modified artifact'):
            verify.release_files(self.root, pin)
        if hasattr(Path, 'symlink_to') and sys.platform != 'win32':
            script.unlink()
            script.symlink_to(self.root / 'verify_release.py')
            with self.assertRaisesRegex(ValueError, 'linked'):
                verify.release_files(self.root, pin)

    def test_reject_ambiguous_configuration(self):
        for raw in (b'{"name":"duplicate","name":"duplicate"}', b'{"value":NaN}'):
            with self.assertRaises(ValueError):
                verify.record(raw)


if __name__ == '__main__':
    unittest.main(verbosity=2)
