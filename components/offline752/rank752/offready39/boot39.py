"""One fresh worker. Start from the fixed source bundle, never from a benchmark command."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
import ctypes as ct
import os, runpy, sys
from lock39 import (check, sha, write_new, canonical, file_sha, ARC, p34, MODEL,
                    EVIDENCE, CROSS, WIDTHS, SRC, verify_model)
from cal39 import (read, settings, ENV, UNSET, validate_host, HOST, LIBS, fingerprint, MIN_FREE)
from probe39 import warm
from resident37 import Resident

def validate_b3(host):
    for k,v in dict(card='910B3',name='Ascend910B3',device='npu',torch='2.9.0+cpu',torch_npu='2.9.0',
                    transformers='4.57.6').items():
        check(host.get(k)==v,'B3 stack '+k)
    check(host['python'].startswith('3.11.') and 'aarch64' in host['platform'],'platform')
    check(0 < MIN_FREE <= host['total_bytes'],'B3 memory')
    print('LIVE752',canonical({k:host.get(k) for k in HOST}).decode(),flush=True)

def check_device(host, available, count, free):
    validate_b3(host)
    check(available is True and type(count) is int and count==1,'need one visible NPU')
    check(type(free) is int and MIN_FREE<=free<=host['total_bytes'],'insufficient or unknown free memory')

def load_files(bundle, expected):
    bundle=Path(bundle).resolve(strict=True)
    cal=read(bundle/'fc39.bin',expected)
    libs={}
    for key,pin in {**LIBS,'bucket8.so':cal.extra['libs']['bucket8.so']}.items():
        value=(bundle/key).read_bytes()
        check(sha(value)==pin,'library digest mismatch '+key)
        libs[key]=value
    return cal,libs

def install(files, libs, root):
    # Do not deploy trial.py, run100.sh, calibration19.json, reference data or a replay recipe.
    needed={'host18.py','pack.py','duplex.py','rank19.py','directions19.npy','directions19.sha256',
            'bucket8.py','pipeline8.py','prefill_opt.py','prefetch34.py',
            'engine/b2_serve/local_http.py','engine/b2_serve/serve.py','engine/b2_fast/b2_fast.py',
            'engine/b2_fast/adaptive/adaptive.py','engine/b2_frontend/fast_mel.py',
            'engine/decoder_opt/decoder_opt.py','engine/b2_round2/v5/kern.py'}
    for k in files:
        if k.startswith((SRC+'/', 'engine/b2_round2/v11/')):
            needed.add(k)
    for k in sorted(needed):
        write_new(root/k,files[k])
    if libs is not None:
        for k in ('sa.so','libsmallln.so'):
            write_new(root/'engine/b2_round2/v11'/k,libs[k])
        # DMA is pinned in transfer/, never beside bucket8.py.

# All fragments below are from the exact, digest-checked P34 archive. No trial, benchmark
# or data reader is invoked. No substitute manifest, reference, recording or score is created.
def original45(source,first,last):
    import textwrap
    return textwrap.dedent('\n'.join(source.decode().splitlines()[first-1:last]))+'\n'

def one45(source,old,new):
    check(source.count(old)==1,'parent source anchor changed '+old[:64])
    return source.replace(old,new)

def trial45(files):
    import argparse, re, shlex
    line,=[x for x in files['run100.sh'].decode().splitlines() if x.startswith('job "$1" ')]
    bridge=original45(files['trial.py'],48,59)
    bridge=one45(bridge,'p.parse_args()','p.parse_args(cli)')
    ctx=dict(argparse=argparse,re=re,cli=['session',*shlex.split(line)[2:]])
    exec(compile(bridge,'<P34 trial CLI>','exec'),ctx)
    return ctx['v']

def recipe(root,model,state):
    import serve
    files=p34()
    source=files['engine/b2_serve/serve.py']
    check(file_sha(serve.__file__)==sha(source),'wrong serving recipe')
    # Use actual serve.parse and serve.recipe. Only the bench-only manifest is absent.
    # Feed the original sealed flags in memory, with no path lookup from the .cmd text.
    parser=original45(source,57,121)
    parser=one45(parser,"('--model-dir','--manifest','--run-dir')","('--model-dir','--run-dir')")
    parser=one45(parser,'a=p.parse_args(argv)','p.set_defaults(manifest=None)\n    a=p.parse_args(argv)')
    parser=one45(parser,'recipe(a.cmd) if a.cmd else {}','recipe(p34_command)')
    cmd=files['engine/b2_round2/r2/flat40.cmd']
    ctx=dict(vars(serve),p34_command=NS(read_text=lambda encoding:cmd.decode(encoding)))
    exec(compile(parser,'<P34 serve.parse>','exec'),ctx)
    call=original45(files['trial.py'],13,14)
    call=one45(call,"'--cmd',str(cmd),",'')
    call=one45(call,"str(base/'naijavox')","str(model)")
    call=one45(call,"'--manifest',str(base/'public1000/manifest.jsonl'),",'')
    args=dict(work=root/'engine',out=state,model=model,serve=NS(parse=ctx['parse']))
    exec(compile(call,'<P34 trial recipe>','exec'),args)
    spec=args['a']
    check(spec.manifest is None and spec.cmd is None and spec.model_dir==model and
          spec.run_dir==state,'invalid path binding')
    return spec

def launch_args(serve,spec):
    files=p34()
    v=trial45(files)
    sources,asr=serve.sources(spec)
    argv=serve.arguments(spec)
    i=argv.index('--manifest')
    check(spec.manifest is None and argv[i+1]=='None','unexpected replay manifest')
    del argv[i:i+2]
    # Keep serve.arguments' fresh session output. No benchmark output tree.
    trial=files['trial.py']
    ctx=dict(argv=argv,v=v,os=os)
    exec(compile(original45(trial,19,25)+original45(trial,29,30),'<P34 trial flags>','exec'),ctx)
    settings(os.environ)
    check('--manifest' not in argv and '--id' not in argv,'data binding prohibited')
    return sources,asr,argv

def engine_args(adaptive):
    # The main() prefix includes the real parser, validate(), source digest fields and all
    # runtime assertions. Replace only the benchmark file-existence condition with isolation.
    source=p34()['engine/b2_fast/adaptive/adaptive.py']
    check(file_sha(adaptive.__file__)==sha(source),'wrong adaptive source')
    init=original45(source,284,318)
    init=one45(init,'a=p.parse_args()','p.set_defaults(manifest=None)\na=p.parse_args()')
    init=one45(init,'and a.manifest.is_file()','and a.manifest is None and not a.ids')
    init=one45(init,'Local locked model and manifest required','Locked model and isolated input required')
    ctx=dict(vars(adaptive))
    exec(compile(init,'<P34 adaptive.main before benchmark IO>','exec'),ctx)
    a=ctx['a']
    check(a.card=='910B3' and a.model=='naijavox' and a.mode=='whole' and a.attention=='eager' and
          a.dtype=='float16' and a.encoder_sdpa and a.sync_stages and a.batch_size==a.concurrency==200 and
          a.threads==12 and a.decoder_slots==a.check_every==4 and a.max_tokens==256 and a.seed==1217 and
          a.decoder_mode=='graph' and a.placement=='duration' and tuple(a.buckets)==WIDTHS and
          a.decoder_check==8 and a.format_policy=='nd' and a.kv_align==16 and a.kv_write=='scatter' and
          a.cross_kernel=='eager' and a.move_mode=='rows' and a.projection=='packed' and
          not any((a.ids,a.parity_only,a.short,a.no_cache,a.graph,a.fp32_norm,a.ct2_dir,a.ct_compute,
                   a.trace,a.private_lock,a.wait_ms,a.rate)),'wrong engine arguments')
    return a

def registrations45(modules,argv,files,move):
    import inspect
    # Preserve trial.init import order and aliases. The caller supplies the original
    # compiled transfer function for issue or the pinned restored function for reload.
    v=trial45(files)
    import duplex
    import prefill_opt,pipeline8
    pipeline8.arm(prefill_opt)
    prefill_opt.arm(v.prefill)
    import bucket8
    check(tuple(bucket8.WIDE)==WIDTHS,'decoder widths changed')
    if move is None:
        # Publisher compiles inside arm() exactly as trial.py does.
        bucket=bucket8.arm(argv)
        import adaptive
        modules.transfer=inspect.getclosurevars(adaptive.AdaptiveStep.transition).nonlocals['call']
    else:
        modules.transfer=move
        old=bucket8.build
        bucket8.build=lambda: modules.transfer
        try:
            bucket=bucket8.arm(argv)
        finally:
            bucket8.build=old
    duplex.install(v.mode,'lang',None)
    import adaptive,decoder_opt,b2_fast,whisper_bench,rank19,prefetch34,enc_opt,extra
    modules.__dict__.update(ops=duplex,stage=prefetch34,rank=rank19,bucket=bucket8,
          decoder=decoder_opt,enc=enc_opt,prefill=prefill_opt)
    check_modules(files,{'enc_opt':'engine/b2_round2/v11/enc_opt.py','prefill_opt':'prefill_opt.py',
        'decoder_opt':'engine/decoder_opt/decoder_opt.py','adaptive':'engine/b2_fast/adaptive/adaptive.py',
        'bucket8':'bucket8.py','whisper_backend':SRC+'/whisper_backend.py','rank19':'rank19.py',
        'b2_fast':'engine/b2_fast/b2_fast.py','duplex':'duplex.py','prefetch34':'prefetch34.py',
        'pack':'pack.py','pipeline8':'pipeline8.py','whisper_bench':SRC+'/whisper_bench.py',
        'extra':'engine/b2_round2/v11/extra.py'})
    fn=whisper_bench.bench
    check(all(mod.bench is fn for mod in (adaptive,b2_fast,decoder_opt)) and
          fn.__globals__ is vars(duplex) and whisper_bench.replay.__globals__ is vars(duplex) and
          fn.__qualname__=='install.<locals>.benchmark','benchmark closure mismatch')
    check(inspect.getclosurevars(adaptive.AdaptiveStep.__init__).nonlocals['meta'] is bucket,
          'wrong bucket closure')
    check(__debug__ and callable(modules.transfer) and os.getenv('SINGLE8')=='1' and os.getenv('PREF8')=='off' and
          not hasattr(prefill_opt,'_pipeline8') and extra.FastStep is b2_fast.FastStep and
          extra._prefix_installed==v.prefill=='alias' and
          inspect.getclosurevars(extra.install).nonlocals['mode']==v.prefill and
          inspect.getclosurevars(adaptive.AdaptiveStep.transition).nonlocals['call'] is modules.transfer,
          'unbound runtime closures')
    args=attach_kernel(adaptive,argv)
    check(b2_fast.FastBackend.__init__.__name__=='init' and
          b2_fast.make_cache is decoder_opt.make_cache and b2_fast.make_cache.__name__=='make' and
          b2_fast.FastStep.attend.__name__=='attend','missing kern.py bindings')
    modules.parent45=(fn,bucket)
    return args

def seal45(args,bucket):
    # Compare the full parent key set and all non-path values, including runtime hashes.
    # Compare the bound bucket closure before first use, never set args.bucket8 ourselves.
    import json
    check(args.manifest is None and not args.ids and isinstance(args.model_dir,Path)
          and isinstance(args.out,Path) and not hasattr(args,'bucket8'),'unsealed path or stale slot')
    contract={k:v for k,v in vars(args).items() if k not in ('manifest','model_dir','out')}
    contract['bucket8']=bucket
    sig=sha(canonical(json.loads(json.dumps(contract,allow_nan=False))))
    check(len(contract)==62 and sig=='13b8c09a74d6c41dbf51f38c9a1ed895d04b078f3ae172e3e22e24767b55802b',
          'full parent namespace mismatch')
    return sig

def configure45(modules,eng,args,files):
    import inspect
    fn,bucket=modules.parent45
    check(eng.args is args and args.manifest is None,'unbound engine')
    # Execute the actual installed closure's complete configuration prefix. The next
    # statement in the parent replaces engine.infer for dataset warmup. Never do that.
    closure=inspect.getclosurevars(fn).nonlocals
    src=files['duplex.py']
    check(fn.__code__.co_firstlineno==461 and src.decode().splitlines()[488].strip()=='saved=engine.infer',
          'duplex boundary changed')
    ctx=dict(fn.__globals__,**closure)
    ctx.update(a=args,engine=eng)
    exec(compile(original45(src,462,488),'<P34 duplex.benchmark configuration>','exec'),ctx)
    check(args.pipeline=='serial' and args.combo=='early15' and args.encoder_batch==10 and
          args.decoder_batch==args.packing_width==200 and not args.self_splits and
          args.mass_policy['compress_from']==0 and args.pipeline_sha256==sha(src) and
          args.packing_sha256==sha(files['pack.py']) and args.r8['BUCKET8_DMA']=='1' and
          bucket['active23']=='oldx4' and bucket['root_width']==200,'parent setup mismatch')
    print('PARENT45 configured',len(vars(args)),args.pipeline,seal45(args,bucket),flush=True)

def attach_kernel(adaptive, argv):
    # Execute the exact kern.py registrations including cache update, replacing only its benchmark main.
    args=[]
    old=adaptive.main
    def construct():
        args.append(engine_args(adaptive))
        return 0
    adaptive.main=construct
    sys.argv=['kern.py',*argv]
    try:
        runpy.run_path('kern.py',run_name='__main__')
    except SystemExit as stop:
        check(stop.code==0 and len(args)==1,'kernel registration')
    finally:
        adaptive.main=old
    return args[0]

def transfer(path):
    call=ct.CDLL(str(path)).compact8_launch
    call.argtypes=[ct.c_void_p]*3+[ct.c_int]*6+[ct.c_uint64]*8
    call.restype=ct.c_int
    return call

def check_modules(files, modules):
    for name,key in modules.items():
        check(file_sha(sys.modules[name].__file__)==sha(files[key]),'shadowed runtime '+name)

# One narrowly scoped readback exception on the pinned 910B2/torch-npu stack.
# Write errors and the independent HF32 read are never intercepted.
BASE40='Cannot create tensor with interal format while allow_internel_format=False, tensor will be created with base format.'

@contextmanager
def witness40():
    # Exact native diagnostic found in O39 and all six P34 runs. Keep the original warning.
    import warnings
    seen=[]
    with warnings.catch_warnings():
        show=warnings.showwarning
        def observe(message,category,*args,**kwargs):
            if category is UserWarning and str(message).startswith(BASE40):
                seen.append(True)
            return show(message,category,*args,**kwargs)
        warnings.showwarning=observe
        yield seen

def require40(pre,post,witness):
    check(pre==post and (pre=='read_false' or (pre=='unreadable' and witness)),
          'no independent False evidence or changed getter')

def flag40(config):
    try:
        value=config.allow_internal_format
    except AttributeError as exc:
        check(type(config).__name__=='_npuConfig' and
              type(config).__setattr__ is not object.__setattr__ and
              exc.obj is config and exc.name=='allow_internal_format' and
              str(exc)=="'_npuConfig' object has no attribute 'allow_internal_format'",
              'unknown config read error')
        return 'unreadable'
    check(value is False,'internal format permitted or unknown')
    return 'read_false'

def formats40(t,tn,eng=None):
    stage='preflight' if eng is None else 'backend'
    print('FORMAT40 BEGIN '+stage,flush=True)
    if eng is None:
        # A plain attribute bag would accept an unknown option then echo our own value.
        for owner,key in ((t.npu.config,'allow_internal_format'),(t.npu.matmul,'allow_hf32')):
            check(type(owner).__setattr__ is not object.__setattr__ or
                  callable(getattr(getattr(type(owner),key,None),'__set__',None)),
                  'no option setter '+key)
        t.npu.config.allow_internal_format=False
        t.npu.matmul.allow_hf32=False
    mode=flag40(t.npu.config)
    check(t.npu.matmul.allow_hf32 is False,'HF32 enabled or unknown')
    formats=[]
    def base(x,shape,dtype):
        check(x.device.type=='npu' and x.device.index==0 and x.dtype==dtype and
              tuple(x.shape)==shape and x.is_contiguous(),'bad device, dtype or layout')
        fmt=tn.get_npu_format(x)
        # Keep the parent membership predicate on the original object. Only after
        # validation encode a plain JSON integer for the unchanged receipt verifier.
        from enum import Enum
        native=(isinstance(fmt,int) and isinstance(fmt,Enum) and
                type(fmt).__module__=='torch_npu.npu._format' and type(fmt).__qualname__=='Format')
        if not ((type(fmt) is int or native) and fmt in (0,2)):
            raise ValueError('non-base or unknown NPU format '+repr((shape,str(dtype),type(fmt),fmt)))
        formats.append(0 if fmt==0 else 2)
    with t.inference_mode():
        # P34 pack_qkv uses both matrix concatenation and a zero K bias.
        w=t.ones((16,1280),device='npu',dtype=t.float16)
        b=t.ones((1280,),device='npu',dtype=t.float16)
        base(t.cat((w,w,w),dim=0).contiguous(),(48,1280),t.float16)
        base(t.cat((b,t.zeros_like(b),b),dim=0).contiguous(),(3840,),t.float16)
        # Exact dyadic sums. Rounding 1+2^-12 to 10 fraction bits loses the low bit.
        for k,n in ((400,402),(201,128)):
            x=t.full((64,k),1+2**-12,device='npu',dtype=t.float32)
            y=t.ones((k,n),device='npu',dtype=t.float32)
            z=x@y
            base(x,(64,k),t.float32)
            base(y,(k,n),t.float32)
            base(z,(64,n),t.float32)
            expected=t.full((64,n),k*(1+2**-12),device='cpu',dtype=t.float32)
            check(t.equal(z.cpu(),expected),'FP32 frontend probe differs')
        if eng is not None:
            dft=eng.host['dft']
            check(eng.device=='npu' and eng.dtype==t.float16 and eng.args.format_policy=='nd' and
                  dft['hf32'] is False and dft['variant']=='view' and
                  dft['algorithm']=='400-point-dense-DFT' and len(eng.packed)==32 and
                  eng.packed_bytes==314818560 and len(eng.enc.layers)==32,'unexpected backend geometry')
            for weight,bias in eng.packed:
                base(weight,(3840,1280),t.float16)
                base(bias,(3840,),t.float16)
            for layer in eng.enc.layers:
                base(layer.fc1.weight,(eng.model.config.encoder_ffn_dim,1280),t.float16)
            base(eng.fe.weights,(400,402),t.float32)
            base(eng.fe.mel,(201,128),t.float32)
    record=dict(stage=stage,format_read=mode,hf32=False,fp32_checks=2,formats=formats)
    print('FORMAT40 PASS '+canonical(record).decode(),flush=True)
    return record

def verify_formats40(lines):
    import json
    proof=[]
    for line in lines:
        if line.startswith(b'FORMAT40 PASS '):
            entry=json.loads(line[14:])
            check(canonical(entry)==line[14:],'format evidence encoding')
            proof.append(entry)
    check(len(proof)==2,'missing or duplicate format evidence')
    markers=[line for line in lines if line.startswith(b'FORMAT40 ')]
    expected=[]
    for row,stage,count in zip(proof,('preflight','backend'),(8,106)):
        check(row['stage']==stage and row['format_read'] in ('read_false','unreadable')
              and row['hf32'] is False and row['fp32_checks']==2 and len(row['formats'])==count and
              all(type(fmt) is int and fmt in (0,2) for fmt in row['formats']),'format evidence invalid')
        expected.extend([b'FORMAT40 BEGIN '+stage.encode(),b'FORMAT40 PASS '+canonical(row)])
    check(expected==markers,'format stage drift')
    witness=any(b'UserWarning: '+BASE40.encode() in line for line in
                lines[lines.index(markers[0])+1:lines.index(markers[-1])])
    require40(proof[0]['format_read'],proof[1]['format_read'],witness)
    return proof

def device(modules):
    import torch, torch_npu, whisper_backend
    host=whisper_backend.check_host('910B3')
    check_device(host,torch.npu.is_available(),torch.npu.device_count(),host.get('free_bytes'))
    with witness40() as seen:
        pre=formats40(torch,torch_npu)
    modules.format40=(pre['format_read'],bool(seen))
    return host

def prepare(modules, a, files, move):
    import torch
    args=registrations45(modules,a,files,move)
    import adaptive
    pre,observed=modules.format40
    with witness40() as seen:
        eng=adaptive.AdaptiveBackend(args)
    check(eng.snapshot['weights_sha256']==MODEL and not eng.ct,'live backend differs')
    import torch_npu
    post=formats40(torch,torch_npu,eng)
    require40(pre,post['format_read'],observed or bool(seen))
    validate_b3(eng.host)
    check(eng.host['ascend_c']['sa.so']==LIBS['sa.so'] and
          eng.host['smallln']['libsmallln.so']==LIBS['libsmallln.so'],'kernel changed')
    configure45(modules,eng,args,files)
    return eng

@contextmanager
def start(model_dir, bundle, trusted_sha, state_dir, *, pairs=frozenset(), private_budget=0):
    """No request parameter. Host owns an isolated process and an unused state directory.
    On any failure discard the process. No replay in a partially initialized accelerator worker.
    """
    check(not set(sys.modules).intersection(('torch','torch_npu','whisper_backend','whisper_models',
         'runner','serve','adaptive','extra','rank19','bucket8','enc_opt','decoder_opt','local_http',
         'prefill_opt','duplex','pipeline8','prefetch34','b2_fast','pack','host18','fast_mel',
         'whisper_bench','npu_mel','sawrapper','smallln')), 'need a clean worker')
    pairs=frozenset(pairs)
    check(type(private_budget) is int and private_budget>=0 and
          all(k in CROSS and (CROSS[k],s) in EVIDENCE for k,s in pairs),'invalid capacity request')
    settings(os.environ)
    check(os.environ.get('FRONT17_MODE','stream')=='stream','need verified stream front end')
    os.environ['FRONT17_MODE']='stream'
    cal,libs=load_files(bundle,trusted_sha)
    files=p34()
    model=Path(model_dir).resolve(strict=True)
    bundle=Path(bundle).resolve(strict=True)
    verify_model(files,model)
    state=Path(state_dir).resolve()
    state.mkdir(mode=0o700,parents=False,exist_ok=False)
    root=state/'verified'
    install(files,libs,root)
    sys.path[:0]=[str(root),str(root/'engine/b2_serve')]
    import serve
    spec=recipe(root,model,state)
    sources,asr,argv=launch_args(serve,spec)
    with serve.runtime(sources,asr,state/'runtime'):
        import path46
        paths=path46.before(root,sources,asr,bundle,files,libs)
        modules=NS()
        device(modules)
        live=fingerprint(bundle)
        print('B3_FINGERPRINT',canonical(live).decode(), 'identical_to_parent',live==cal.extra,flush=True)
        write_new(state/'fingerprint.json',canonical(dict(live=live,source=cal.extra)))
        check(file_sha(bundle/'bucket8.so')==cal.extra['libs']['bucket8.so'],'staged DMA changed')
        e=prepare(modules,argv,files,transfer(bundle/'bucket8.so'))
        try:
            proof=warm(e,modules,cal)
            path46.after(root,bundle,paths)
            instance=Resident(e,modules.ops,modules.stage,modules.rank,archive=ARC,
                              pairs=pairs,private_budget=private_budget)
            write_new(state/'probes.json',canonical(dict(calibration=trusted_sha,**proof)))
            yield instance
        finally:
            e.sync()
