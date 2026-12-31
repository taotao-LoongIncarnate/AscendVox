"""Stage the dev2 ARM64 speech archive without shadowing the standard profile module."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ARCHIVE = '39fc0389af5d2ddc7a6ac6e76dfcb1be92033f6e5af3782d99d9f1b36229be01'
RUNNER = '62de81b1fda8469385ed504171ec86622992a98c5d3f343fc95ff486e06f1a5f'
LEDGER = 'dadea42d7043afe1220c6ebc3c6ab9175fd071e73c4ef21b11246703c1db47af'


def check(path, pin):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != pin:
            raise ValueError('Unexpected digest for '+path.name)


def shadows(path):
    """Check modules and packages at the import root of the CLI."""
    names = {p.stem for p in path.glob('*.py')}
    names.update(p.parent.name for p in path.glob('*/__init__.py'))
    return sorted(names.intersection(sys.stdlib_module_names))


def stage(archive, target):
    check(archive, ARCHIVE)
    if target.exists() or target.is_symlink():
        raise ValueError('Use a fresh output directory')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        root = Path(temp)/'nvidia-speech'
        with tarfile.open(archive, mode='r:gz') as pack:
            for m in pack:
                p = Path(m.name)
                if not m.isfile() or not p.parts or p.parts[0]!='nvidia-speech' or '..' in p.parts:
                    raise ValueError('Unexpected dev2 member')
                out = Path(temp)/p
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open('xb') as dst:
                    shutil.copyfileobj(pack.extractfile(m), dst)
        ledger = root/'sources.sha256'
        check(ledger, LEDGER)
        check(root/'profile.py', RUNNER)
        old = shadows(root)
        if old != ['profile']:
            raise ValueError('Unexpected name collision')
        (root/'profile.py').rename(root/'run_profile.py')
        rows = ledger.read_text().splitlines()
        if len(rows) != 77 or shadows(root):
            raise ValueError('Unexpected source list or import collision')
        for line in rows:
            sha, path = line.split('  ',1)
            check(root/path, sha)
        subprocess.run([sys.executable,'-BS','-c',
                        'import cProfile,profile,sysconfig,pathlib; '
                        'p=pathlib.Path; '
                        'sysmod=p(sysconfig.get_path("stdlib"),"profile.py"); '
                        'raise SystemExit(0 if p(profile.__file__).samefile(sysmod) else 1)'],
                       cwd=root,check=True)
        root.rename(target)
    return dict(sources_verified=len(rows), archive=ARCHIVE, launcher=RUNNER,
                before=old, after=[], command='python run_profile.py')


if __name__=='__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('archive',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(stage(a.archive,a.output),sort_keys=True))
    except (ValueError,OSError,subprocess.SubprocessError,tarfile.TarError) as err:
        p.error(str(err))
