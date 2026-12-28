"""Idempotent native preparation before starting a single CLI command.

The launcher's own exec replaces the foreground process so SIGTERM goes to the
draining engine. Installed code is never edited. Generated libraries are kept
in the private volume for this exact release and target stack.
"""
from pathlib import Path
import argparse
from contextlib import contextmanager
import json,os,subprocess,sys,platform
from model_shape import digest,load,require,emit

APP=Path(__file__).resolve().parent

def route(args):
    if not args or {'--help','-h'}.intersection(args):return 'none'
    cmd=args[0]
    if cmd=='prepare':
        require(len(args)==2 and args[1] in ('all','general','short144'),'use prepare all, general or short144')
        return args[1]
    if cmd not in ('online','offline','select','verify-model'):return 'none'
    p=argparse.ArgumentParser(allow_abbrev=False,add_help=False)
    p.add_argument('--profile',default='general')
    p.add_argument('--device',default='910B3')
    p.add_argument('--registered',type=Path)
    p.add_argument('--engine',default='auto')
    p.add_argument('--batch-size')
    p.add_argument('--queue-capacity')
    p.add_argument('--batch-wait-ms')
    p.add_argument('--warmup',action='store_true')
    p.add_argument('--diagnose-batches',action='store_true')
    p.add_argument('--decoder-mode')
    p.add_argument('--encoder-attention')
    p.add_argument('--eos-interval')
    p.add_argument('--calibration-manifest')
    p.add_argument('--calibration-profile')
    p.add_argument('--selection',type=Path)
    p.add_argument('--selection-sha256')
    p.add_argument('--check',action='store_true')
    p.add_argument('--offline-policy',default='fast')
    p.add_argument('--model',default='naijavox')
    p.add_argument('--manifest',action='append',type=Path,default=[])
    a,_=p.parse_known_args(args[1:])
    if a.check:return 'none'
    if cmd=='online' and a.profile=='short144':return 'short144'
    if a.registered:
        from model_registry import registration_path
        registration_path(a.registered)
        if a.device=="auto":
            from device_runtime import resolve_cli
            resolve_cli(a)
        if (cmd in ('online','offline','verify-model') and a.batch_size is not None
                or cmd in ('online','offline') and (a.decoder_mode is not None or a.encoder_attention is not None)
                or cmd=='online' and (a.warmup or a.diagnose_batches or a.queue_capacity is not None or a.batch_wait_ms is not None)
                or cmd in ('online','offline') and a.eos_interval is not None):
            return 'none'
        if a.selection:
            from select_backend import read_selection
            if read_selection(a.selection,a.selection_sha256)['selected']!='direct':
                return 'none'
        if a.device=='cpu' or a.engine=='eager' or (cmd!='select' and (a.calibration_manifest or a.calibration_profile)):
            return 'none'
        from model_shape import execution_plan
        card=load(a.registered/'model.json')
        plan=execution_plan(card,'910B3',a.engine)
        if (cmd=='offline' and a.engine=='auto' and not a.selection and plan['engine']=='direct'
                and a.offline_policy!='general' and any(x=='--calibration' or x.startswith('--calibration=') for x in args)):
            from fast807 import eligible
            if eligible(a.manifest,card['model_id'],card['spec']['prompts']):return 'none'
        return 'general' if plan['engine']=='direct' else 'none'
    if cmd=='offline' and a.manifest and a.offline_policy=='fast':
        from fast807 import eligible
        if eligible(a.manifest,a.model):return 'none'
    return 'general'

@contextmanager
def build_lock():
    import fcntl
    with (APP/'.build.lock').open('a') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX)
        yield

def validate_build(created):
    metadata=load(created)
    require(metadata['sources']==digest(APP/'SHA256SUMS'), 'build is for a different release')
    require(metadata['cann']==str(Path(os.environ['ASCEND_HOME_PATH']).resolve()), 'CANN location changed')
    for rel,h in metadata['binaries'].items():
        f=APP/rel
        require(f.resolve()==f and f.is_relative_to(APP) and digest(f)==h, "rebuild required: "+rel)
    from policy730 import check_library
    check_library()
    print("GENERAL_READY",len(metadata['binaries']),flush=True)

def prepare(mode):
    from diagnostics import verify
    require(__debug__ and sys.platform.startswith('linux') and platform.machine()=='aarch64'
            and sys.version_info[:2]==(3,11), 'use the release image or matching aarch64 Linux host')
    verify()
    require(os.environ.get('ASCEND_HOME_PATH'), 'initialize CANN before using native profiles')
    with build_lock():
        if mode in ('all','general'):
            marker=APP/'result/compiled.json'
            if not marker.is_file():
                if not (APP/'result/built.ok').is_file():
                    if any((APP/k).exists() for k in ('result','build')):
                        raise RuntimeError("partial native build preserved. Review result/compile.log. "
                            "For Docker, set a fresh ASR_BUILD_SLOT and retry. For native, use a fresh installation.")
                    subprocess.run(['bash','prepare.sh','--with-direct'],cwd=APP,check=True)
                proof=load(APP/"result/proof692.json")
                from kernel_layout import installed
                require(proof["kernel_abi"]==installed(APP) and proof["library"]==digest(APP/'result/libff692.so'),
                        "native ABI or compiled kernel changed")
                files={p.relative_to(APP).as_posix():digest(p) for p in sorted(APP.rglob("*.so"))
                       if not p.is_relative_to(APP/'live812') and not p.is_symlink()}
                core=('build/libself174.so','result/libff692.so','tiles253.so')
                require(all(name in files for name in core),'incomplete native build')
                emit(marker,dict(sources=digest(APP/'SHA256SUMS'),cann=str(Path(os.environ['ASCEND_HOME_PATH']).resolve()),
                                 binaries=files))
            validate_build(marker)
        if mode in ('all','short144'):
            subprocess.run(['bash','live812/prepare812.sh'],cwd=APP,check=True)

def main(argv):
    os.umask(0o077)
    if not argv:argv=['--help']
    if argv[0]=='up':
        from start_service import online
        argv=online(argv[1:])
    elif argv[0]=='online':
        from start_service import normalize
        argv=normalize(argv)
    mode=route(argv)
    if mode!='none':prepare(mode)
    if argv[0]=='prepare':return 0
    if argv[0]=='python':
        require(len(argv)>1,'python requires a local script')
        # Only explicit local SDK users execute their own script.
        argv=[*argv[1:]]
    else:
        argv=[str(APP/'asr.py'),*argv]
    # Windows execv can release the parent before the child finishes using the runtime.
    if os.name=='nt':
        return subprocess.call([sys.executable,'-Bu',*argv])
    os.execv(sys.executable,[sys.executable,'-Bu',*argv])

if __name__=='__main__':raise SystemExit(main(sys.argv[1:]))
