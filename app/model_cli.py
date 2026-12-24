"""Commands for locally registered Whisper checkpoints."""
import argparse,os,sys,json
from pathlib import Path
from model_shape import require, execution_plan, digest
from model_registry import register,verify
ROOT=Path(__file__).resolve().parent

def cli(argv,start):
    require(__debug__ and sys.version_info>=(3,11), "run with Python 3.11+ without -O")
    os.umask(0o077)
    sys.dont_write_bytecode=True
    os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    p=argparse.ArgumentParser(prog="asr.py",allow_abbrev=False,description=__doc__)
    group=p.add_subparsers(dest='task',required=True)
    reg=group.add_parser("register",allow_abbrev=False,help="import a merged local Large-v3 checkpoint")
    reg.add_argument("--source",type=Path,required=True)
    reg.add_argument("--registry",type=Path,required=True)
    reg.add_argument("--languages",nargs="+",help="enabled short language codes (default: all in the tokenizer)")
    reg.add_argument("--expect-sha256",help="require this original single-file weight digest")
    for name in ('inspect','online','offline','calibrate'):
        c=group.add_parser(name,allow_abbrev=False)
        c.add_argument('--registered',type=Path,required=True,help="immutable model directory returned by register")
        c.add_argument('--expect-id')
        c.add_argument('--device',choices=('910B3','cpu'),default='910B3')
        c.add_argument('--engine',choices=('auto','direct','eager'),default='auto')
        if name!='inspect':
            c.add_argument('--run',type=Path,required=True)
            c.add_argument('--calibration-manifest',type=Path,required=name=='calibrate',
                           help='Calibrate FC1 and select a verified plan using a local manifest')
            c.add_argument('--validation-manifest',type=Path)
            if name!='calibrate':
                c.add_argument('--calibration-profile',type=Path,help='Load a previous calibrated directory')
                c.add_argument('--calibration-sha256')
                c.add_argument('--selection',type=Path,help='model-specific selection.json from select')
                c.add_argument('--selection-sha256')
        if name=='online': c.add_argument('--ports',type=int,nargs=2,default=[0,0])
        if name=='offline': c.add_argument('--manifest',type=Path,action='append',required=True)
    a=p.parse_args(argv)
    def answer(o):
        print(json.dumps(o,ensure_ascii=False,sort_keys=True))
        return 0
    if a.task=="register":
        require(not a.registry.resolve().is_relative_to(ROOT),"keep imported weights outside app/")
        return answer(register(a.source,a.registry,a.languages,a.expect_sha256))
    if a.task=="inspect":
        card,_=verify(a.registered,a.expect_id)
        return answer(dict(model_id=card['model_id'],format=card['format'],tensor_count=card['tensor_count'],
                           elements=card['elements'],prompts=card['spec']['prompts'],
                           plan=execution_plan(card,a.device,a.engine)))
    run=a.run.resolve()
    require(not run.exists() and not run.is_relative_to(ROOT) and not run.is_relative_to(a.registered.resolve()),
            "choose a fresh run directory outside app and the registered model")
    ports=getattr(a,'ports',[0,0])
    require(all(0<=x<=65535 for x in ports) and (not ports[0] or ports[0]!=ports[1]),'invalid ports')
    orders=[m.resolve(strict=True) for m in getattr(a,'manifest',())]
    from model_runtime import activate,execute
    expected_cache=None
    if getattr(a,'selection',None) or getattr(a,'selection_sha256',None):
        if (not a.selection or not a.selection_sha256 or a.engine!='auto' or a.calibration_manifest
                or a.validation_manifest or a.calibration_profile or a.calibration_sha256):
            p.error("supply a selection with its trusted digest, separately from manual choices")
        from select_backend import resolve
        expected_cache=resolve(a)
    train=a.calibration_manifest
    val=a.validation_manifest
    profile=getattr(a,"calibration_profile",None)
    pin=getattr(a,"calibration_sha256",None)
    if val and not train: p.error('--validation-manifest requires --calibration-manifest')
    if bool(profile)!=bool(pin) or (profile and train): p.error("use a profile and its trusted digest, or a fresh manifest")
    if train or profile:
        if a.engine=='direct': p.error("registered FC1 calibration requires the eager execution engine")
        a.engine='eager'
    ctx=activate(a.registered,run,a.device,a.engine,a.expect_id)
    ctx.tuning=dict(train=train,validation=val,profile=profile,pin=pin) if train or profile else {}
    ctx.prepare_inputs()
    if expected_cache:
        require(ctx.cache_key==expected_cache, "runtime differs from measured profile, run select on this installation")
    print('MODEL_REGISTRY',ctx.key,ctx.plan['engine'],ctx.plan['device'],ctx.cache_key,flush=True)
    return execute(ctx,a.task,orders,ports,start)
