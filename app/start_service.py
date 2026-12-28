"""Single invocation for local import, preparation, validation and serving."""
import argparse
import json
import os
import sys
from pathlib import Path

def normalize(argv):
    """Resolve the same registered auto-profile for the CLI and Docker launcher."""
    if {'-h','--help'}.intersection(argv):return argv
    p=argparse.ArgumentParser(allow_abbrev=False,add_help=False)
    p.add_argument('--profile',action='append')
    p.add_argument('--calibration')
    p.add_argument('--registered')
    a,_=p.parse_known_args(argv[1:])
    if a.profile and len(a.profile)>1:p.error('specify one profile')
    if a.profile==['auto'] or (not a.profile and a.registered and a.calibration):
        return online(argv[1:])
    return argv

def online(args):
    parser=argparse.ArgumentParser(prog='up',description=__doc__,allow_abbrev=False)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--source',type=Path,help='a local Whisper export or standalone weight file, default /models/customer')
    parser.add_argument('--metadata',type=Path,help='matching local metadata for standalone weights or a classic MLX Whisper directory')
    parser.add_argument('--ct2-tokenizer',type=Path,help='original tokenizer.json omitted by the CT2 converter')
    parser.add_argument('--expect-tokenizer-sha256',help='trusted file SHA256 required with --ct2-tokenizer')
    group.add_argument('--registered',type=Path)
    group.add_argument('--weights',type=Path,help='pinned public weights')
    parser.add_argument('--profile',choices=('auto','general','short144'),default='auto')
    parser.add_argument('--check',action='store_true',help='validate routing and inputs without using a device')
    parser.add_argument('--model',choices=('naijavox','large-v3'))
    parser.add_argument('--expect-id')
    parser.add_argument('--expect-sha256')
    parser.add_argument('--languages',nargs='+')
    parser.add_argument('--device',choices=('cpu','910B3','auto'),default='910B3')
    parser.add_argument('--engine',choices=('auto','direct','eager'),default='auto')
    parser.add_argument('--decoder-mode',choices=('static','graph','prefill-graph','cross-graph','step-graph','mask-graph','vector-graph'))
    parser.add_argument('--encoder-attention',choices=('fused','packed','fused-nd','packed-nd','fused-graph','packed-graph','flash','short-graph'))
    parser.add_argument('--warmup',action='store_true',help='warm each plain eager width before listening')
    parser.add_argument('--diagnose-batches',action='store_true',help='private physical batch diagnostic replay')
    parser.add_argument('--queue-capacity',type=int,help='waiting rows across both eager ports, 20..64, default 20')
    import av_paths
    from models.whisper.greedy import INTERVALS
    from models.whisper import short_window
    parser.add_argument('--short-window', action='store_true',
                        help="experimental 1-4 s eager NPU service with graded positions, K4 and warmup")
    short_window.options(parser)
    parser.add_argument('--preview-boost-ms', type=int, choices=range(1,25), metavar="1..24",
                        help='ordering offset for explicitly marked first previews on --short-window')
    parser.add_argument('--early-eos',choices=('shadow','dispatch'),
                        help='observe or return complete short-window rows before batch end')
    parser.add_argument('--short-repeat-guard', action='store_true',
                        help='optional repetition suppression for --short-window')
    parser.add_argument('--eos-interval',type=int,choices=INTERVALS)
    parser.add_argument('--batch-wait-ms',type=int,choices=range(21),metavar='0..20')
    parser.add_argument('--batch-size',help='registered eager FIFO, auto or 1..20')
    parser.add_argument('--registry',type=Path,default=Path(os.environ.get('WHISPER_REGISTRY','/state/models')))
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--selection-sha256')
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--fallback',action='store_true')
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--ports',type=int,nargs=2,default=[18080,18081])
    a=parser.parse_args(args)
    if (a.short_profile is None) != (a.short_profile_sha256 is None):
        parser.error('use --short-profile and --short-profile-sha256 together')
    if a.preview_boost_ms and (not a.short_window or a.diagnose_batches or not str(a.batch_size).isdecimal()
                               or not 2 <= int(a.batch_size) <= 20):
        parser.error('--preview-boost-ms needs --short-window, --batch-size 2..20, no batch tracing')
    if a.early_eos and (not a.short_window or a.diagnose_batches or not str(a.batch_size).isdecimal()
                        or not 2 <= int(a.batch_size) <= 20):
        parser.error('--early-eos needs --short-window, --batch-size 2..20, no batch tracing')
    if a.short_repeat_guard and not a.short_window:
        parser.error('--short-repeat-guard requires --short-window')
    if a.short_window:
        if (a.device=='cpu' or a.encoder_attention not in (None,'short-graph')
                or a.decoder_mode not in (None,'vector-graph') or a.eos_interval not in (None,4)):
            parser.error('--short-window requires 910B3, short-graph, vector-graph and EOS interval 4')
        a.device,a.encoder_attention,a.decoder_mode,a.eos_interval='910B3','short-graph','vector-graph',4
        a.warmup=True
        if a.queue_capacity is None:a.queue_capacity=48
        if a.batch_wait_ms is None:a.batch_wait_ms=0
        if a.short_profile is None and a.short_positions is None:a.short_positions='graded'
    if (a.short_positions or a.short_profile) and a.encoder_attention!='short-graph':
        parser.error('short-window position options require --short-window or --encoder-attention short-graph')
    if a.device=="auto":
        from device_runtime import resolve_cli
        resolve_cli(a,files_only=a.check)
    if a.metadata is not None:
        from model_registry import metadata_source
        if not a.source or not metadata_source(a.source):
            parser.error('--metadata requires --source with standalone weights or a classic MLX Whisper directory')
    if (a.ct2_tokenizer is not None or a.expect_tokenizer_sha256 is not None) and not a.source:
        parser.error('CT2 tokenizer options require an explicit --source')
    if (a.warmup or a.diagnose_batches or a.decoder_mode or a.encoder_attention or a.queue_capacity is not None
            or a.batch_wait_ms is not None or a.eos_interval is not None) and a.batch_size is None:
        a.batch_size="1"
    if a.batch_size is not None:
        from models.whisper.batches import batch_request
        try:
            batch_request("online",a.batch_size)
            if a.queue_capacity is not None:
                from serving.eager import checked_capacity
                checked_capacity(a.queue_capacity)
        except ValueError as exc:
            parser.error(str(exc))
        if (a.calibration or a.fallback or a.profile=='short144' or a.model or a.weights or
                a.selection or a.selection_sha256 or a.engine=="direct"):
            parser.error("--batch-size requires a registered or imported plain eager model")
        a.engine="eager"
    if not all(0<p<65536 for p in a.ports) or len(set(a.ports))!=2:
        parser.error("pick two distinct TCP ports in 1..65535")
    app=Path(__file__).resolve().parent
    root=a.run.resolve()
    if root.exists() or root.is_relative_to(app):
        parser.error('use a new run directory outside the application')
    result=['online','--profile',a.profile,'--ports',*map(str,a.ports),'--run',str(root)]
    if a.check:result.append('--check')
    if a.weights or a.model or (a.profile=='short144' and not (a.registered or a.source)):
        if (a.registered or a.source or a.languages or a.expect_id or a.expect_sha256 or a.selection
                or a.selection_sha256 or a.engine!='auto' or a.device!='910B3'):
            parser.error('use --registered or --source without --model or --weights for a custom model')
        name=a.model or 'naijavox'
        result+=['--weights',str(a.weights or Path('/models')/name/'model.safetensors')]
        if a.profile=='auto':
            a.profile=result[2]='short144' if a.calibration else 'general'
        if a.profile=='short144':
            if name!='naijavox':parser.error('short144 requires pinned NaijaVox weights')
            if a.calibration:result+=['--calibration',str(a.calibration)]
            if a.fallback:result+=['--fallback']
        else:
            if a.check:parser.error('use doctor for public general weights')
            if a.calibration or a.fallback:parser.error('only short144 accepts --calibration or --fallback')
            result+=['--model',name]
        return result
    if bool(a.selection)!=bool(a.selection_sha256) or (a.selection and a.engine!='auto'):
        parser.error("use --selection with its trusted digest, without other overrides")
    from model_registry import register,registration_path
    if a.registered:
        if a.languages or a.expect_sha256:parser.error('set languages and expected weight digest during import')
        registered=registration_path(a.registered,a.expect_id)
    else:
        from model_shape import require
        source=a.source or Path('/models/customer')
        require(not a.registry.resolve().is_relative_to(app),'keep registry outside the application')
        try:
            r=register(source,a.registry,a.languages,a.expect_sha256,metadata_root=a.metadata,expected_id=a.expect_id,
                       ct2_tokenizer=a.ct2_tokenizer,expected_tokenizer_sha256=a.expect_tokenizer_sha256)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            parser.error(f"cannot import model: {exc}")
        registered=registration_path(r['root'],a.expect_id)
        print('REGISTERED',json.dumps(r,ensure_ascii=False),flush=True)
    result+=['--registered',str(registered),'--expect-id',registered.name]
    if a.profile=='auto':
        from model_shape import load
        from models.whisper.operators import blockers
        why=blockers(load(registered/'model.json'), "short144", a.device)
        if not a.calibration:why.append('no_short_calibration')
        if a.device!='910B3' or a.engine!='auto' or a.selection:why.append('general_settings')
        result[2]='general' if why else 'short144'
        print('PROFILE',json.dumps(dict(model_id=registered.name,profile=result[2],reasons=why)),flush=True)
    if result[2]=='short144':
        if not a.calibration or a.selection or a.engine!='auto' or a.device!='910B3':
            parser.error('registered short144 requires --calibration and its dedicated 910B3 engine')
        result+=['--calibration',str(a.calibration.resolve(strict=True))]
        if a.fallback:result+=['--fallback']
        return result
    if a.fallback or (a.profile=='general' and a.calibration):
        parser.error('only short144 accepts --calibration or --fallback')
    result+=['--device',a.device,'--engine',a.engine]
    if a.decoder_mode: result+=['--decoder-mode',a.decoder_mode]
    if a.encoder_attention: result+=['--encoder-attention',a.encoder_attention]
    if a.short_window: os.environ['ASCENDVOX_EAGER_FRONTEND']='npu-dft'
    if a.short_repeat_guard: result.append('--short-repeat-guard')
    if a.preview_boost_ms:
        result += ['--preview-boost-ms', str(a.preview_boost_ms)]
    if a.early_eos: result+=['--early-eos',a.early_eos]
    if a.short_positions: result+=['--short-positions',a.short_positions]
    if a.short_profile: result+=['--short-profile',str(a.short_profile),'--short-profile-sha256',a.short_profile_sha256]
    if a.warmup: result.append('--warmup')
    if a.queue_capacity is not None:result+=['--queue-capacity',str(a.queue_capacity)]
    if a.diagnose_batches:result.append('--diagnose-batches')
    if a.batch_wait_ms is not None:result+=['--batch-wait-ms',str(a.batch_wait_ms)]
    if a.eos_interval is not None:result+=['--eos-interval',str(a.eos_interval)]
    if a.batch_size is not None:result+=['--batch-size',a.batch_size]
    if a.selection:result+=['--selection',str(a.selection),'--selection-sha256',a.selection_sha256]
    return result
