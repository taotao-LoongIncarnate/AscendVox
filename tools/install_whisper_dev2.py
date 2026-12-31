"""Stage a new, separately pinned copy of the dev2 Whisper runtime for Linux ARM64."""
from hashlib import file_digest
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import check_dhi_abi as abi

ARCHIVE = '2398252c8e78c473401789d8400b3e4b6507f9297d20953017aef0a9af2e59d8'
UPDATE = 'dc50a8e69d52934eaf72ddc1dc2d7c87c7f8d7926b3f57738f5c64306758b6d1'
OLD = '2026.12.29-dhi-warm'
NEW = '2026.12.31-dhi-focal'
HOST0 = '65ba4226d580d9e6c496744de026d77b5c557629770f3478d56df895ee173610'
HOST1 = 'b1198252875bb854e0926b3f67322b0126abbb53d1ee15b5e3bdc6eedac45155'


def check(path, expected):
    with path.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected digest for {path.name}')


def edit(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'Unexpected dev2 source in {path.name}')
    text = text.replace(old, new)
    if path.suffix == '.py':
        compile(text, str(path), 'exec')
    path.write_text(text)


def patch(compare, runtime):
    if runtime is not None:
        check(runtime/'dhi.pyz', UPDATE)
        check(runtime/'release.json', '8f5541ff384b4ba716822bf0fb8c158fd60bf7a06409862490ecefe42f927cd5')
        for name, pin in abi.FOCAL.items():
            check(runtime/'arm64'/name, pin)
        for name in ('dhi.pyz', 'release.json'):
            shutil.copyfile(runtime/name, compare/'dhi'/name)
        (compare/'dhi/arm64').mkdir()
        for name in abi.FOCAL:
            shutil.copyfile(runtime/'arm64'/name, compare/'dhi/arm64'/name)
        for name in ('dhi/build_host.py', 'dhi_replay.py', 'direct.py', 'profiles-runtime.json'):
            edit(compare/name, OLD, NEW)
        edit(compare/'direct.py', HOST0, HOST1)
    for file in ('check_dhi_abi.py', 'deploy_checks.py', 'customer_checks.py', 'live_review.py'):
        shutil.copyfile(ROOT/file, compare/file)
    deploy = compare/'deploy.py'
    edit(deploy, 'import argparse\n', 'import argparse\nimport deploy_checks\n')
    edit(deploy, '    p.set_defaults(study=None)', '''    p.set_defaults(study=None)
    p.add_argument("--allow-full-graph", action="store_true",
                   help="only accept an eligible locally selected full-graph fallback for a DHI request")''')
    edit(deploy, '        if not provision.prepare(a,plan):',
         '        deploy_checks.preflight(a,plan)\n        if not provision.prepare(a,plan):')
    edit(deploy, '    b.need(report["status"]=="selected","use an approved local tuning directory")',
         '''    if report.get("status") != "selected":
        raise ValueError(deploy_checks.nonselection(path, report))''')
    edit(deploy, '    plan["local_host"]=check_host(a.kit,plan)',
         '''    plan["local_host"]=check_host(a.kit,plan)
    if not a.weights:
        deploy_checks.preflight(a,plan)''')
    edit(deploy, '''        saved=b.load(a.tuning/"batch/report.json")["selection"]
        b.need(saved==report["selection"] and saved["route"]==plan["route"],"local selection differs from this point")''',
         '''        details=b.load(a.tuning/"batch/report.json")
        plan=deploy_checks.resolved(a,plan,report,details)
        saved=details["selection"]''')
    edit(deploy, '    sys.exit(main())', '''    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Deployment stopped. {error}",file=sys.stderr)
        sys.exit(2)''')
    edit(compare/'provision.py', '    subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=sys.stderr,check=True)',
         '    import deploy_checks\n    deploy_checks.launch_tuning(cmd,a.tuning)')


def extend_routes(compare, diagnostics_only):
    deploy=compare/'deploy.py'
    edit(deploy, '        saved=details["selection"]',
         '''        saved=details["selection"]
        import customer_checks
        customer_checks.require_dhi(a,plan,deploy_checks)''')
    # A customer tuning has separate selection and reuse entry points.
    module=compare/'customer.py'
    edit(module, '        print("No service launched. See the local optimization report in", a.work, file=sys.stderr)',
         '''        if batch(a):
            import deploy_checks
            print(deploy_checks.cause(tuning),file=sys.stderr)
        print("No service launched. See the local optimization report in", a.work, file=sys.stderr)''')
    edit(module,'    pick = record["recipe"]', '''    import customer_checks, deploy_checks
    pick = record["recipe"]
    customer_checks.verify(a,tuning,pick,deploy_checks)''')
    if diagnostics_only:
        return
    edit(deploy, '    p.set_defaults(study=None)', '''    p.add_argument("--stock-dhi", action="store_const", const="stock", dest="study",
                   help="request the original NaijaVox bulk host instead of the compatible DHI extension")''')
    edit(deploy,'    bundle_defaults(a,b.HERE.parent)', '''    if a.study is not None and (a.mode!="bulk" or a.samples or a.reuse):
        p.error("--stock-dhi is for packaged NaijaVox bulk deployments")
    bundle_defaults(a,b.HERE.parent)''')
    edit(deploy,'    row=best.best(key,root)', '''    if study is not None:
        b.need((key,mode,study)==("naija","bulk","stock"),
               "--stock-dhi requires NaijaVox bulk. Omit it for other models or modes.")
    row=best.best(key,root)''')
    # Only the NaijaVox registered Large-v3 model has a stock DHI bulk
    # winner. Its explicit stock path remains available for diagnostics.
    edit(deploy,'    source=row["bulk_folder"]\n',
         '''    if (root==b.HERE and key=="naija" and study is None and
            row["bulk_study"]=="stock" and row["bulk_route"]=="dhi"):
        return dict(info,source="compat/results/"+key,route="dhi",study="warm",
                    host=dhi_replay.HOST,tail=b.load(root/row["bulk_folder"]/"bulk.json")["tail"],
                    width=row["bulk_width"],pcm=row["bulk_pcm"],repeat_guard=row["bulk_guard"],
                    compatibility_transfer=True,original_study="stock",historical_performance_applies=False)
    source=row["bulk_folder"]
''')


def stage(archive, installer, out, runtime):
    legacy = runtime is None
    if out.exists() or out.is_symlink():
        raise ValueError('Choose a fresh output. No existing deployment is modified.')
    check(archive, ARCHIVE)
    check(installer, abi.INSTALLER)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tree = Path(tmp)/'whisper'
        with tarfile.open(archive, mode='r:gz') as pack:
            for m in pack:
                parts = Path(m.name).parts
                if not m.isfile() or not parts or parts[0] != 'whisper' or '..' in parts:
                    raise ValueError('Unexpected archive member')
                p = Path(tmp)/m.name
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open('xb') as f:
                    shutil.copyfileobj(pack.extractfile(m), f)
                p.chmod(m.mode & 0o700)
        kit = tree/'kit'
        direct = kit/'Direct'/(abi.DIRECT+'.run')
        shutil.copyfile(installer, direct)
        direct.chmod(0o700)
        for row in (kit/'SHA256SUMS').read_text().splitlines():
            digest, name = row.split('  ', 1)
            check(kit/name, digest)
        patch(tree/'compare', runtime)
        extend_routes(tree/'compare', legacy)
        files = ('deploy.py', 'deploy_checks.py', 'check_dhi_abi.py', 'provision.py', 'profiles-runtime.json',
                 'customer.py', 'customer_checks.py', 'live_review.py')
        modules = {}
        for name in files:
            with (tree/'compare'/name).open('rb') as f:
                modules[name] = file_digest(f, 'sha256').hexdigest()
        settings = dict(modules=modules, route_aware=True, naija_extension=not legacy,
                        dev2_sha256=ARCHIVE, direct_sha256=abi.INSTALLER, host=OLD if legacy else NEW,
                        host_sha256=HOST0 if legacy else HOST1, device_verified=False)
        (tree/'DEPLOYMENT.json').write_text(json.dumps(settings, sort_keys=True, indent=2)+'\n')
        tree.rename(out)
    return settings


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for opt in ('archive', 'installer', 'out'):
        p.add_argument('--'+opt, type=Path, required=True)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--runtime', type=Path, help='independently received, pinned DHI runtime directory')
    choice.add_argument('--diagnostics-only', action='store_true', help='keep old DHI libraries for a control run')
    a = p.parse_args()
    try:
        print(json.dumps(stage(a.archive, a.installer, a.out, a.runtime), sort_keys=True))
    except (OSError, ValueError) as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
