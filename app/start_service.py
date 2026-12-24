"""Single invocation for local import, preparation, validation and serving."""
import argparse
import json
import os
import sys
from pathlib import Path

def online(args):
    parser=argparse.ArgumentParser(prog='up',description=__doc__,allow_abbrev=False)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--source',type=Path,help='a local merged HF directory, default /models/customer')
    group.add_argument('--registered',type=Path)
    group.add_argument('--weights',type=Path,help='pinned public weights')
    parser.add_argument('--profile',choices=('general','short144'),default='general')
    parser.add_argument('--model',choices=('naijavox','large-v3'))
    parser.add_argument('--expect-id')
    parser.add_argument('--expect-sha256')
    parser.add_argument('--languages',nargs='+')
    parser.add_argument('--device',choices=('cpu','910B3'),default='910B3')
    parser.add_argument('--engine',choices=('auto','direct','eager'),default='auto')
    parser.add_argument('--registry',type=Path,default=Path(os.environ.get('WHISPER_REGISTRY','/state/models')))
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--selection-sha256')
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--fallback',action='store_true')
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--ports',type=int,nargs=2,default=[18080,18081])
    a=parser.parse_args(args)
    if not all(0<p<65536 for p in a.ports) or len(set(a.ports))!=2:
        parser.error("pick two distinct TCP ports in 1..65535")
    app=Path(__file__).resolve().parent
    root=a.run.resolve()
    if root.exists() or root.is_relative_to(app):
        parser.error('use a new run directory outside the application')
    result=['online','--profile',a.profile,'--ports',*map(str,a.ports),'--run',str(root)]
    if a.profile=='short144' or a.weights or a.model:
        if (a.registered or a.source or a.languages or a.expect_id or a.expect_sha256 or a.selection
                or a.selection_sha256 or a.engine!='auto' or a.device!='910B3'):
            parser.error('use --registered or --source without --model or --weights for a custom model')
        name=a.model or 'naijavox'
        result+=['--weights',str(a.weights or Path('/models')/name/'model.safetensors')]
        if a.profile=='short144':
            if name!='naijavox':parser.error('short144 requires pinned NaijaVox weights')
            if a.calibration:result+=['--calibration',str(a.calibration)]
            if a.fallback:result+=['--fallback']
        else:
            if a.calibration or a.fallback:parser.error('only short144 accepts --calibration or --fallback')
            result+=['--model',name]
        return result
    if a.calibration or a.fallback or bool(a.selection)!=bool(a.selection_sha256) or (a.selection and a.engine!='auto'):
        parser.error("use --selection with its trusted digest, without other overrides")
    from model_registry import register,registration_path
    if a.registered:
        if a.languages or a.expect_sha256:parser.error('set languages and expected weight digest during import')
        registered=registration_path(a.registered,a.expect_id)
    else:
        from model_shape import require
        source=a.source or Path('/models/customer')
        require(not a.registry.resolve().is_relative_to(app),'keep registry outside the application')
        r=register(source,a.registry,a.languages,a.expect_sha256)
        registered=registration_path(r['root'],a.expect_id)
        print('REGISTERED',json.dumps(r,ensure_ascii=False),flush=True)
    result+=['--registered',str(registered),'--expect-id',registered.name,'--device',a.device,'--engine',a.engine]
    if a.selection:result+=['--selection',str(a.selection),'--selection-sha256',a.selection_sha256]
    return result
