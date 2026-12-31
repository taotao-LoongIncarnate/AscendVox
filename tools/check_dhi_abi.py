"""Test registered DHI host libraries and optionally a local Ascend C build. No device allocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

DIRECT = "AscendVox-Direct-2026.12.27-rc3"
INSTALLER = "5bbda0e79bdcecaa5c913552ce66c6835ea8329e3090cc07e9135ad8bedc9b3a"
VECTOR = '0c1c4bfd790adfb90db4956a36d61d1ef0fbea0d44206e848370e1fd0bdf91c3'
SYMBOLS = {"bucket8.so": "compact8_launch", "sa.so": "decode_launch", "libsmallln.so": "smallln_launch"}
RELEASE = {
    "bucket8.so": "a91e45b809de777ba692b5325ad72d43faa9f888f951f8a3947594642c1fd8ee",
    "sa.so": "f4e4f1efa517f745adf673c79f82fe2192ca2910d6c94db7f2319e081ed879bc",
    "libsmallln.so": "10fa6d3c22497ef355f35d19f36240517f65e1fba6c6e2ef30e8a4fa71da9f0b",
}
FOCAL = {
    "bucket8.so": "b92f459a66e5fcb586e07ccf99de25703dfa2ed785ec77c4c27636307c111f1f",
    "sa.so": "971d5f3a4b3e125801eed8beb470a3dd6a74e70317210d29b07b8f50a60ee38b",
    "libsmallln.so": "c79d4ba8c5ff9f3193ca49ca280c79122ee11d41631ebc340874481c8a3d9ecc",
}
PROBE = """
import ctypes, json, os, platform, sys
root, symbols = sys.argv[1], json.loads(sys.argv[2])
result = dict(platform=sys.platform, machine=platform.machine(), python=platform.python_version(),
              glibc=os.confstr('CS_GNU_LIBC_VERSION') if sys.platform=='linux' else None, checks=[])
for name, symbol in symbols.items():
    row = dict(library=name, symbol=symbol)
    try:
        if sys.platform != 'linux' or platform.machine() != 'aarch64':
            raise OSError('Linux aarch64 required')
        obj = ctypes.CDLL(os.path.join(root, name), mode=os.RTLD_NOW | os.RTLD_LOCAL)
        getattr(obj, symbol)
    except (OSError, AttributeError) as exc:
        row['error'] = str(exc).replace(root + os.sep, '')
    result['checks'].append(row)
print(json.dumps(result))
"""


def installed(kit, *, vector=False):
    """Read named files from authenticated nested archives without running their installers."""
    path = kit / 'Direct' / (DIRECT + '.run')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != INSTALLER:
            raise ValueError('Wrong dev2 Direct installer. Re-run prepare.py in a fresh kit.')
        stream.seek(3312)
        with tarfile.open(fileobj=stream, mode='r:') as outer:
            blob = outer.extractfile(DIRECT + '/DirectKit.tar')
            with tarfile.open(fileobj=blob, mode='r:') as inner:
                pyz = inner.extractfile('DirectKit/AscendVox-910B3-ARM64.pyz')
                with zipfile.ZipFile(pyz) as app, app.open('app/addon752.tgz') as addon:
                    if vector:
                        return app.read('app/kernels/attention/decode64.asc')
                    with tarfile.open(fileobj=addon, mode='r:gz') as arc:
                        return {k: arc.extractfile('rank752/transfer/' + k).read() for k in SYMBOLS}



def probe_folder(path, symbols, *, python=None):
    cmd = [python or os.environ.get('ASCENDVOX_PYTHON') or sys.executable,
           '-IBS', '-c', PROBE, str(path), json.dumps(symbols)]
    proc = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=45)
    if proc.returncode:
        raise ValueError(f'Loader probe exited {proc.returncode}. {proc.stderr.strip()[-900:]}')
    reply = json.loads(proc.stdout)
    expected = sorted(symbols.items())
    checks = reply.get('checks', [])
    if sorted((r.get('library'), r.get('symbol')) for r in checks) != expected:
        raise ValueError('Incomplete dynamic load result')
    reply['ok'] = all('error' not in r for r in checks)
    return reply


def vector_probe(kit, *, python=None):
    """Compile the actual fixed-decoder probe in a private directory, then dlopen on the target Python."""
    home = os.environ.get('ASCEND_HOME_PATH')
    if not home:
        raise ValueError('Load the CANN 8.5.1 set_env.sh before checking the compiler.')
    source = installed(kit, vector=True)
    if hashlib.sha256(source).hexdigest() != VECTOR:
        raise ValueError('Unexpected vector probe source')
    with tempfile.TemporaryDirectory(prefix='ascendvox-vector-') as tmp:
        work = Path(tmp).resolve()
        src = work/'decode64.asc'
        out = work/'decode64.so'
        src.write_bytes(source)
        command = ['bisheng', str(src), '--npu-arch=dav-2201', '-O2', '-fPIC', '-shared', '-o',
                   str(out), '-L'+str(Path(home).resolve()/'lib64'), '-lascendcl', '-lruntime', '-lstdc++']
        run = subprocess.run(command, cwd=work, capture_output=True, text=True,
                             stdin=subprocess.DEVNULL, timeout=240)
        if run.returncode:
            raise ValueError(f'bisheng failed ({run.returncode}). {(run.stderr or run.stdout)[-600:]}')
        report = probe_folder(work, {out.name: 'av_self64'}, python=python)
        report.update(kind='jit', device_verified=False, source_sha256=VECTOR,
                      sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        return report


def vector_error(report):
    failed = [r['library']+' '+r['error'] for r in report['checks'] if 'error' in r]
    if not failed:
        return ''
    return ('The local Ascend C build failed to load with '+str(report['glibc'])+'. '
            +' | '.join(failed)+'. Check that bisheng targets the same glibc and libstdc++ '
            'as the Python process. Use one matched ARM64 build and runtime image or a matching '
            'compiler sysroot. The DHI prebuilt libraries are checked separately.')



def check(*, kit=None, portable=None, python=None):
    if (kit is None) == (portable is None):
        raise ValueError('Supply either the dev2 kit or the compatible DHI library directory.')
    blobs = installed(kit) if kit else {k: (portable / k).read_bytes() for k in SYMBOLS}
    pins = RELEASE if kit else FOCAL
    with tempfile.TemporaryDirectory(prefix='dhi-load-') as name:
        for lib, data in blobs.items():
            if hashlib.sha256(data).hexdigest() != pins[lib]:
                raise ValueError('Unexpected DHI library digest for ' + lib)
            (Path(name) / lib).write_bytes(data)
        report = probe_folder(Path(name), SYMBOLS, python=python)
    report.update(kind='dev2' if kit else 'focal', sha256=pins, device_verified=False,
                  required=['GLIBC_2.34', 'GLIBCXX_3.4.29'] if kit else ['GLIBC_2.17', 'GLIBCXX_3.4.20'])
    return report


def explain(result):
    failed = [r['library'] + ' ' + r['error'] for r in result['checks'] if 'error' in r]
    if not failed:
        return ''
    return (f"DHI unavailable on {result['machine']} with Python {result['python']} and {result['glibc']}. "
            f"These libraries require {' and '.join(result['required'])}. " + ' | '.join(failed) +
            '. Use a compatible ARM64 image or verified compatible DHI build. Check CANN set_env.sh and '
            'the selected interpreter. Retry with a fresh --work directory. This probe covers DHI only.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--kit', type=Path, help='prepared dev2 whisper/kit')
    choice.add_argument('--portable', type=Path, help='verified compatible DHI library directory')
    parser.add_argument('--check-compiler', type=Path, metavar='KIT',
                        help='also build and load the registered vector decoder from this verified kit')
    parser.add_argument('--python', type=Path, help='absolute CPython 3.11 executable used by Direct')
    opts = parser.parse_args()
    if opts.python and not opts.python.is_absolute():
        parser.error('pass the absolute path to the deployment interpreter')
    try:
        report = check(kit=opts.kit, portable=opts.portable, python=opts.python)
        if opts.check_compiler:
            report['compiler'] = vector_probe(opts.check_compiler, python=opts.python)
            report['ok'] = report['ok'] and report['compiler']['ok']
    except (ValueError, OSError, subprocess.SubprocessError, tarfile.TarError, zipfile.BadZipFile) as e:
        parser.error(str(e))
    print(json.dumps(report, sort_keys=True))
    if not report['ok']:
        for message in (explain(report), vector_error(report['compiler']) if 'compiler' in report else ''):
            if message:
                print(message, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
