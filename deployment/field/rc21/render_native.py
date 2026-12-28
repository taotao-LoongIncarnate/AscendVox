"""Build the three standalone native tools for the reviewed DirectKit.

Usage: python3.11 -IBS render_native.py /path/to/DirectKit.tar /new/dir
The original RC2.1 source files remain byte-for-byte reproducible.
"""
from pathlib import Path
import hashlib
import os
import sys
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
TEMPLATES = {
    'native_dhi.py': '526b398db289b6572d3f69b804ce9a34c2cdde28133de49bae8840b552da8e70',
    'native_dhi_queue.py': 'ac82e6289a77741a3166bdbc8dec1e4c963539795751a57039b80dc23719ec85',
    'native_short144.py': '5d4141c02fa32c22189daad1b6563826a60d2e35456be9023d59a9f99e171731',
}
RELEASE = '2026.12.27-rc3'
ARCHIVE = '56c53d719bc7200195e1e744f9618861259c5a1824485007c49705b1755594f8'
DIRECT = '0654b539f271df7124ead3a71c456e509915496f55f0ee58a8f688086d335c3f'
APP = '22ce72d1692e70885f53a4e78716232f779f068cf09a664e2c15e3395c5bcdaa'
VALIDATION = 'b45d05fa942f15eee4c807b703c2adc0a83aa198fbc90bb94d7a489d21585dba'
OLD_APP = 'ee5a06221b86c1ad5958473de37f17712c769d4de3680a13f8bf8ef344438fb6'
OLD_DIRECT = '8e33804a100414143b174cabf282f49a492235c960ce23966f254bf745ff1194'
OLD_VALIDATION = 'a4888ea85e2f219954d2d815a40ae73d7d0d2e5b1b9b6b76f6ee7cf1a9788f16'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(kit):
    with kit.open('rb') as data:
        if hashlib.file_digest(data, 'sha256').hexdigest() != ARCHIVE:
            raise ValueError('Unreviewed DirectKit')
        data.seek(0)
        with tarfile.open(fileobj=data, mode='r:') as t, zipfile.ZipFile(
                t.extractfile('DirectKit/AscendVox-910B3-ARM64.pyz')) as z:
            observed = (digest(t.extractfile('DirectKit/SHA256SUMS').read()),
                        digest(z.read('app/SHA256SUMS')), digest(z.read('validation/SHA256SUMS')))
            if observed != (DIRECT, APP, VALIDATION):
                raise ValueError('DirectKit, runtime and validation inventory must match together')


def render(name):
    src = (HERE/name).read_bytes()
    if digest(src) != TEMPLATES[name]:
        raise ValueError('Review template changes before use: ' + name)
    code = src.decode('utf-8').replace('2026.12.26-rc2.1', RELEASE).replace('RC2.1', 'RC3')
    code = code.replace(OLD_APP, APP).replace('use_rc21_direct_python', 'use_rc3_direct_python')
    if name == 'native_short144.py':
        code = code.replace(OLD_VALIDATION, VALIDATION).replace(
            'check(sha(root/"app/SHA256SUMS")==APP_PIN',
            f'check(os.environ.get("ASCENDVOX_RELEASE_SHA256")=="{DIRECT}"\n'
            '          and sha(root/"app/SHA256SUMS")==APP_PIN')
    else:
        code = code.replace(OLD_DIRECT, DIRECT).replace(
            "and sha(app/'SHA256SUMS') == APP,",
            "and sha(app/'SHA256SUMS') == APP\n"
            f"          and sha(base/'validation/SHA256SUMS') == '{VALIDATION}',")
    if any(code.count(s) != 1 for s in (DIRECT, APP, VALIDATION)):
        raise ValueError('Incomplete Direct, application or validation checks')
    compile(code, name, 'exec')
    return code.encode('utf-8')


def main(kit, dest):
    verify(kit)
    files = {name: render(name) for name in TEMPLATES}
    dest.mkdir(mode=0o700)
    for name, data in files.items():
        with (dest / name).open('xb') as f:
            f.write(data)
        print(digest(data), '  ', name, sep='')


if __name__ == '__main__':
    os.umask(0o077)
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*map(Path, sys.argv[1:]))
