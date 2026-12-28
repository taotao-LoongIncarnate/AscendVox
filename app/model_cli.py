"""Commands for locally registered Whisper checkpoints."""
import argparse,os,sys,json
from pathlib import Path
from model_shape import require, execution_plan, digest
from model_registry import probe,register,verify,verify_import
ROOT=Path(__file__).resolve().parent

def short_samples(manifest, languages):
    """Four explicitly ordered utterances. Never inspect later evaluation rows."""
    import hashlib
    from offline.ingest import header, pcm_pin
    from models.whisper.shape import decode
    from models.whisper.short_window import check_samples
    pcm, hashes, ids = [], [], set()
    with manifest.open("rb") as stream:
        for _ in range(4):
            line = stream.readline()
            require(line, "prepare-short expects four calibration recordings")
            item = decode(line)
            require(isinstance(item, dict) and all(isinstance(item.get(k),str) and item[k]
                    for k in ("path","language","request_id")) and item["language"] in languages
                    and item["request_id"] not in ids, "expected distinct IDs and registered languages")
            ids.add(item["request_id"])
            n, data = header(manifest.parent/item["path"],True)
            check_samples(n)
            pin = hashlib.sha256(data).hexdigest()
            require(pcm_pin(item) in (None,pin) and pin not in hashes,
                    "duplicate or mismatched calibration audio")
            hashes.append(pin)
            pcm.append(data)
    return pcm, hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


def prepare_short(args,run):
    import time
    from model_runtime import activate
    from eager_backend import backend
    from models.whisper import acoustic, encoder_attention, short_window
    from models.whisper.shape import emit
    count = short_window.representatives(args.short_frames)
    ctx = activate(args.registered,run,"910B3","eager",args.expect_id)
    pcm, calibration = short_samples(args.manifest,ctx.spec["prompts"])
    os.environ["ASCENDVOX_EAGER_FRONTEND"] = "npu-dft"
    encoder_attention.bind(ctx.plan,ctx.geom,"fused-nd")
    encoder_attention.configure_process(ctx.plan)
    ctx.configure_batch("offline",4)
    ctx.prepare_inputs()
    run.mkdir(mode=0o700,parents=True,exist_ok=False)
    ctx.begin(run)
    loaded = backend(ctx)
    start = time.monotonic_ns()
    ix, weights = encoder_attention.fit_short_positions(loaded, pcm, ctx.geom, representatives=count)
    acoustic.check_plan(loaded.torch, ix, weights, representatives=count)
    ctx.same(ctx.snap)
    elapsed = time.monotonic_ns()-start
    profile = short_window.fit_record(ix.tolist(),weights.tolist(),ctx.key,calibration)
    path = run/"short-profile.json"
    emit(path,profile)
    pin = digest(path)
    short_window.load_profile(path,pin,ctx.key)
    result = dict(model_id=ctx.key, teacher_rows=4, calibration_sha256=calibration,
                  preparation_ms=elapsed/1e6, short_profile=str(path),short_profile_sha256=pin)
    emit(run/"summary.json",result)
    if args.emit_profile:
        result["profile"] = profile
    return result


def cli(argv,start):
    require(__debug__ and sys.version_info>=(3,11), "run with Python 3.11+ without -O")
    os.umask(0o077)
    sys.dont_write_bytecode=True
    os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    p=argparse.ArgumentParser(prog="asr.py",allow_abbrev=False,description=__doc__)
    group=p.add_subparsers(dest='task',required=True)
    scan=group.add_parser("probe",allow_abbrev=False,help="inspect local model structure, tokenizer and quantization without publishing")
    reg=group.add_parser("register",allow_abbrev=False,help="import Whisper safetensors (including bitsandbytes NF4/FP4/LLM.int8), CT2, GGML, MLX NPZ or torch ZIP")
    for parser in (scan,reg):
        parser.add_argument("--source",type=Path,required=True)
        parser.add_argument("--metadata",type=Path,help="local metadata for standalone weights or a classic MLX Whisper directory")
        parser.add_argument("--ct2-tokenizer",type=Path,help="original tokenizer.json omitted by the CT2 converter")
        parser.add_argument("--expect-tokenizer-sha256",help="trusted file SHA256 required with --ct2-tokenizer")
        parser.add_argument("--languages",nargs="+",help="enabled short language codes (default: all in the tokenizer)")
    reg.add_argument("--registry",type=Path,help="required for publication or checking an existing registration")
    reg.add_argument("--verify-only",action="store_true",
                     help="verify --expect-id without writing, omit --registry to verify only the source")
    reg.add_argument("--expect-sha256",help="require this original single-file weight digest")
    reg.add_argument("--expect-id",help="require this complete canonical registration ID")
    from models.whisper import short_window
    prepare=group.add_parser("prepare-short",allow_abbrev=False,
                             help="fit a short-window profile on four 1-4s clips on 910B3")
    prepare.add_argument("--short-frames", type=int, choices=tuple(short_window.FIT_SCHEMAS),
                         default=short_window.FRAMES,
                         help="physical encoder positions, 288 by default or experimental 256")
    prepare.add_argument("--registered",type=Path,required=True)
    prepare.add_argument("--expect-id",required=True)
    prepare.add_argument("--manifest",type=Path,required=True)
    prepare.add_argument("--run",type=Path,required=True)
    prepare.add_argument("--emit-profile",action="store_true",
                         help="include the fitted profile in JSON on stdout")
    for name in ('inspect','online','offline','calibrate'):
        c=group.add_parser(name,allow_abbrev=False)
        c.add_argument('--registered',type=Path,required=True,help="immutable model directory returned by register")
        c.add_argument('--expect-id')
        c.add_argument('--device',choices=('910B3','cpu','auto'),default='910B3')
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
        if name=='online':
            c.add_argument('--ports',type=int,nargs=2,default=[0,0])
            c.add_argument('--queue-capacity',type=int,help='waiting rows across both eager ports, 20..64, default 20')
            c.add_argument('--warmup',action='store_true',help='exercise each plain eager width before listening')
            c.add_argument('--preview-boost-ms', type=int, choices=range(1, 25), metavar="1..24",
                           help="prioritize explicitly marked first previews in a short-window queue")
            c.add_argument('--early-eos', choices=('shadow','dispatch'),
                           help='experimental: observe or deliver finished rows at step 8 after a 40 ms queue wait')
            c.add_argument('--diagnose-batches',action='store_true',
                           help='record physical batch positions and timings for a dedicated replay only')
            c.add_argument('--batch-size',help='registered eager FIFO, auto or 1..20')
            c.add_argument('--batch-wait-ms',type=int,choices=range(21),metavar='0..20',
                           help='max coalescing budget from oldest waiting row, default 0')
        if name in ('online','offline'):
            from models.whisper.fixed_decoder import MODES as DECODERS
            c.add_argument('--decoder-mode',choices=DECODERS,
                           help='plain eager with fixed KV, capture steps or prefill and steps on 910B3')
            c.add_argument('--check',action='store_true',help='verify registration and planned route without a device')
            short_window.options(c)
            c.add_argument("--short-repeat-guard", action="store_true",
                           help="experimental single-step suppression of short-window decoding loops")
            from models.whisper.encoder_attention import MODES
            c.add_argument('--encoder-attention',choices=MODES,
                           help='registered encoder, short-graph requires vector-graph and 1 to 4 s speech')
            from models.whisper.greedy import INTERVALS
            c.add_argument('--eos-interval',type=int,choices=INTERVALS,
                           help='check the whole greedy batch for EOS every K steps, plain eager only')
        if name=='offline':
            c.add_argument('--batch-size',help='registered eager full-window batch size, auto or 1..32')
            c.add_argument('--manifest',type=Path,action='append',required=True)
            c.add_argument('--offline-policy',choices=('auto','fast','general'),default='auto',
                           help='try DHI with calibration, require DHI, or use the general registered backend')
            c.add_argument('--calibration',type=Path,help='prepared WAV startup folder for DHI')
    a=p.parse_args(argv)
    if getattr(a,"device",None)=="auto":
        from device_runtime import resolve_cli
        resolve_cli(a,files_only=a.task=="inspect" or getattr(a,"check",False))
    def answer(o):
        print(json.dumps(o,ensure_ascii=False,sort_keys=True))
        return 0
    if a.task in ("probe","register"):
        inputs=dict(metadata_root=a.metadata,ct2_tokenizer=a.ct2_tokenizer,
                    expected_tokenizer_sha256=a.expect_tokenizer_sha256)
        if a.task=="probe":
            return answer(probe(a.source,a.languages,**inputs))
        if a.verify_only:
            if not a.expect_id: p.error("--verify-only requires --expect-id")
            return answer(verify_import(a.source,a.registry,a.languages,a.expect_sha256,expected_id=a.expect_id,**inputs))
        if a.registry is None: p.error("register requires --registry unless using --verify-only")
        require(not a.registry.resolve().is_relative_to(ROOT),"keep imported weights outside app/")
        return answer(register(a.source,a.registry,a.languages,a.expect_sha256,expected_id=a.expect_id,**inputs))
    if a.task=="inspect":
        from model_runtime import bind_eager_options
        card,_=verify(a.registered,a.expect_id)
        from model_shape import Shape
        geom=Shape(**card["spec"]["geometry"])
        from models.whisper.operators import blockers,fc1_trial
        from models.whisper.encoder_attention import MODES,trial
        profiles = ("short144", "fast")
        blocked = {name: blockers(card, name, a.device) for name in profiles}
        why = list(dict.fromkeys(reason for values in blocked.values() for reason in values))
        return answer(dict(model_id=card['model_id'],format=card['format'],tensor_count=card['tensor_count'],
                           elements=card['elements'],prompts=card['spec']['prompts'],
                           geometry=card['spec']['geometry'],geometry_family=geom.family(),
                           multilingual=card['spec'].get("multilingual",True),
                           operator_trials=[fc1_trial(geom,a.device),*(trial(geom,a.device,m) for m in MODES)],
                           performance=dict(profiles=[name for name in profiles if not blocked[name]],blocked_by=why,
                                            needs_calibration=True,device_verified=False),
                           plan=bind_eager_options(execution_plan(card,a.device,a.engine))))
    run=a.run.resolve()
    require(not run.exists() and not run.is_relative_to(ROOT) and not run.is_relative_to(a.registered.resolve()),
            "choose a fresh run directory outside app and the registered model")
    if a.task=="prepare-short":
        return answer(prepare_short(a,run))
    early=getattr(a,"early_eos",None)
    boost = getattr(a, "preview_boost_ms", None)
    if boost:
        from eager_backend import frontend_mode
        require(a.task == "online" and a.encoder_attention == "short-graph"
                and frontend_mode() == "npu-dft" and not a.diagnose_batches
                and str(a.batch_size).isdecimal() and 2 <= int(a.batch_size) <= 20,
                "preview priority needs a short-window NPU service, explicit width 2..20, no batch traces")
    if early:
        from eager_backend import frontend_mode
        require(frontend_mode()=="npu-dft", "--early-eos requires ASCENDVOX_EAGER_FRONTEND=npu-dft")
        require(a.task=="online" and a.encoder_attention=="short-graph" and a.decoder_mode=="vector-graph"
                and a.eos_interval in (2,4) and a.warmup and not a.diagnose_batches
                and str(a.batch_size).isdecimal() and 2<=int(a.batch_size)<=20,
                "early EOS needs a warmed short-window vector service, explicit width and K2/K4, without batch traces")
    if getattr(a,"short_repeat_guard",False):
        require(a.encoder_attention=="short-graph" and a.decoder_mode=="vector-graph",
                "--short-repeat-guard requires short-graph and vector-graph")
    if getattr(a,"encoder_attention",None)!="short-graph":
        short_window.selection(a,None)
    ports=getattr(a,'ports',[0,0])
    require(all(0<=x<=65535 for x in ports) and (not ports[0] or ports[0]!=ports[1]),'invalid ports')
    orders=[m.resolve(strict=True) for m in getattr(a,'manifest',())]
    width=getattr(a,'batch_size',None)
    warm=getattr(a,"warmup",False)
    decoder=getattr(a,"decoder_mode",None)
    capacity=getattr(a,"queue_capacity",None)
    wait_ms=getattr(a,"batch_wait_ms",None)
    diagnose=getattr(a,"diagnose_batches",False)
    if (warm or diagnose or decoder or capacity is not None or wait_ms is not None or getattr(a,"eos_interval",None) is not None
            or getattr(a,"encoder_attention",None)) and width is None:
        # Explicit trials use the same plain eager restrictions as a batch request.
        width=1
    if width is not None:
        from models.whisper.batches import batch_request
        try:
            width=batch_request(a.task,width)
        except ValueError as e:
            p.error(str(e))
        if (a.engine=='direct' or a.selection or a.selection_sha256 or a.calibration_manifest
                or a.validation_manifest or a.calibration_profile or a.calibration_sha256
                or getattr(a,'offline_policy',None)=='fast' or getattr(a,'calibration',None)):
            p.error('--batch-size and operator trials require plain eager without calibration, selections or native profiles')
        a.engine='eager'
    fallback=[]
    if a.task=='offline':
        from fast807 import eligible
        from performance import Performance
        from models.whisper.operators import blockers
        if a.offline_policy=='general' and a.calibration:
            p.error('general mode does not use a performance calibration folder')
        if a.offline_policy=='fast' or a.calibration:
            if (a.engine!='auto' or a.selection or a.selection_sha256 or a.calibration_manifest
                    or a.validation_manifest or a.calibration_profile or a.calibration_sha256):
                p.error('do not mix registered full-batch and general engine options')
            card,snap=verify(a.registered,a.expect_id)
            fallback=blockers(card, "fast", a.device)
            if not a.calibration:fallback.append('missing --calibration')
            if not eligible(orders,card['model_id'],card['spec']['prompts']):
                fallback.append('need WAV orders and at least one order with 10 supported rows')
            if not fallback:
                perf=Performance(card,snap,run,a.calibration,'fast')
                if a.check:
                    return answer(dict(**perf.files_only(),orders=len(orders)))
                from fast807 import run as full_batch
                return full_batch(orders,perf.key,perf.ctx.weight,run,start,'fast',registered=perf)
            if a.offline_policy=='fast':p.error('cannot use DHI: '+', '.join(fallback))
        else:
            fallback=['explicit_general' if a.offline_policy=='general' else 'no_batch_calibration']
        print('REGISTERED_OFFLINE',json.dumps(dict(profile='general',reasons=fallback)),flush=True)
    from model_runtime import activate,execute
    expected_cache=None
    if getattr(a,'selection',None) or getattr(a,'selection_sha256',None):
        if (not a.selection or not a.selection_sha256 or a.engine!='auto' or a.calibration_manifest
                or a.validation_manifest or a.calibration_profile or a.calibration_sha256):
            p.error("supply a selection with its trusted digest, separately from manual choices")
        from select_backend import resolve
        expected_cache=resolve(a)
        width=getattr(a,"selected_width",width)
        decoder=getattr(a,"decoder_mode",None)
    train=a.calibration_manifest
    val=a.validation_manifest
    profile=getattr(a,"calibration_profile",None)
    pin=getattr(a,"calibration_sha256",None)
    if val and not train: p.error('--validation-manifest requires --calibration-manifest')
    if bool(profile)!=bool(pin) or (profile and train): p.error("use a profile and its trusted digest, or a fresh manifest")
    if train or profile:
        if a.engine=='direct': p.error("registered FC1 calibration requires the eager execution engine")
        a.engine='eager'
    from models.whisper.greedy import bind_interval
    from models.whisper.encoder_attention import bind as bind_encoder
    from serving.warmup import bind as bind_warmup
    from serving.eager import bind_queue
    encoder=getattr(a,"encoder_attention",None)
    from models.whisper.fixed_decoder import bind as bind_decoder
    from models.whisper import short_window
    if encoder == "short-graph" and decoder != "vector-graph":
        p.error("short-graph requires --decoder-mode vector-graph")
    interval=getattr(a,"eos_interval",None)
    if decoder and interval is None:
        interval=1
    if getattr(a,'check',False):
        from model_runtime import bind_eager_options
        card,_=verify(a.registered,a.expect_id)
        plan=execution_plan(card,a.device,a.engine)
        if encoder == "short-graph":
            short_window.bind(plan,short_window.selection(a,card["model_id"]),repeat_guard=a.short_repeat_guard)
        if encoder:
            from model_shape import Shape
            bind_encoder(plan,Shape(**card["spec"]["geometry"]),encoder)
        if width is not None and width!='auto':
            from models.whisper.batches import bind_width
            bind_width(plan,width,width)
        bind_decoder(plan,decoder)
        bind_warmup(plan,warm)
        bind_queue(plan,capacity,wait_ms)
        if diagnose:
            from serving.batch_trace import bind
            bind(plan)
        if boost:
            plan["preview_boost_ms"] = boost
        if early:
            plan["early_eos"]=early
        bind_interval(plan,interval)
        bind_eager_options(plan)
        return answer(dict(check='files_only',model_id=card['model_id'],profile='general',
                           plan=plan,fallback=fallback,device_verified=False,batch_request=width,
                           batch_selection_deferred=width=='auto'))
    ctx=activate(a.registered,run,a.device,a.engine,a.expect_id)
    if encoder == "short-graph":
        short_window.bind(ctx.plan,short_window.selection(a,ctx.key),repeat_guard=a.short_repeat_guard)
    bind_encoder(ctx.plan,ctx.geom,encoder)
    from models.whisper.encoder_attention import configure_process
    configure_process(ctx.plan)
    if width is not None:
        chosen=ctx.configure_batch(a.task,width)
        print('EAGER_BATCH',json.dumps(dict(request=width,batch_size=chosen,**ctx.batch_decision)),flush=True)
    ctx.tuning=dict(train=train,validation=val,profile=profile,pin=pin) if train or profile else {}
    # A measured INT8 choice is an explicit execution contract. A manual
    # calibration trial can still fall back to the unmodified reference.
    ctx.require_tuned=bool(expected_cache and profile)
    bind_decoder(ctx.plan,decoder)
    bind_warmup(ctx.plan,warm)
    bind_queue(ctx.plan,capacity,wait_ms)
    if diagnose:
        from serving.batch_trace import bind
        bind(ctx.plan)
    if boost:
        ctx.plan["preview_boost_ms"] = boost
    if early:
        ctx.plan["early_eos"]=early
    bind_interval(ctx.plan,interval)
    ctx.prepare_inputs()
    if expected_cache:
        require(ctx.cache_key==expected_cache, "runtime differs from measured profile, run select on this installation")
    print('MODEL_REGISTRY',ctx.key,ctx.plan['engine'],ctx.plan['device'],ctx.cache_key,flush=True)
    return execute(ctx,a.task,orders,ports,start)
