#!/usr/bin/env python3
"""C288 NaijaVox service for one Ascend 910B3."""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, runpy, shlex, signal, sys, tempfile, threading
from pathlib import Path
from contextlib import contextmanager
sys.dont_write_bytecode=True
from local_http import Controller,LocalServer,warm_plan

ASCEND_C={'vec':('sawrapper.py','sa.asc','sa.so'),'asc':('kvwrapper.py','kv.asc','kv.so')}
SMALL_LN=('smallln.py','smallln.asc','libsmallln.so')

def require(x,msg):
    if not x:raise ValueError(msg)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def recipe(path):
    """Parse supported flags only. Never invoke or interpret a shell command."""
    raw=path.read_text(encoding='utf-8-sig').strip()
    require(len(raw)<8192 and '\n' not in raw,'need one trusted kern.py command')
    parts=shlex.split(raw,posix=True)
    require(parts and re.fullmatch(r'python(?:3(?:\.11)?)?',Path(parts[0]).name),'expected python')
    parts=parts[1:]
    while parts and parts[0] in ('-Bu','-B','-u','-uB'):parts.pop(0)
    require(parts and Path(parts.pop(0)).name=='kern.py','expected kern.py')
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    # In particular, never use input/output paths from shell command logs.
    for k in ('model-dir','manifest','out','warmup','requests','wait-ms','min-seconds'):
        p.add_argument('--'+k)
    for k,v in [('card','910B3'),('model','naijavox'),('dtype','float16'),('attention','eager'),
                ('mode','whole'),('decoder-mode','graph'),('ia','ifa'),('update','npu'),
                ('placement','duration'),('seed','1217'),
                ('max-tokens','256'),('check-every','4')]:
        p.add_argument('--'+k,choices=[v],required=True)
    for k in ('compact','encoder-sdpa','sync-stages','ia-self'):
        p.add_argument('--'+k,action='store_true',required=True)
    for k in ('threads','batch-size','concurrency','decoder-check'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--buckets',type=int,nargs='+',required=True)
    f=p.add_mutually_exclusive_group(required=True)
    f.add_argument('--mel',action='store_true')
    f.add_argument('--dft',choices=['view','gather','framed'])
    p.add_argument('--extra',default='off')
    p.add_argument('--enc',choices=['off','flat','flatgraph'],default='off')
    p.add_argument('--decoder-slots',type=int)
    p.add_argument('--kv-bins',choices=['off','128,272','64,128,272'],default='off')
    for key,val in [('projection','packed'),('ia-prec','0'),('kv-align','16'),('kv-write','scatter'),
                    ('move-mode','rows'),('format-policy','nd'),('frames-fe','8192')]:
        p.add_argument('--'+key,choices=[val])
    v=p.parse_args(parts)
    require(v.batch_size==v.concurrency,'recipe concurrency differs from batch')
    return dict(batch_size=v.batch_size,threads=v.threads,buckets=v.buckets,decoder_check=v.decoder_check,
                frontend=v.dft or 'mel',extra=v.extra,kv_bins=v.kv_bins,enc=v.enc)

def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--engine-root',type=Path,default=Path.cwd(),help='local engine root')
    for flag in ('--kern-file','--extra-file','--npu-mel-file','--cmd','--ascendc-dir'):
        p.add_argument(flag,type=Path)
    for flag in ('--model-dir','--manifest','--run-dir'):
        p.add_argument(flag,type=Path,required=True)
    p.add_argument('--batch-size',type=int)
    p.add_argument('--threads',type=int)
    p.add_argument('--buckets',type=int,nargs='+')
    p.add_argument('--decoder-check',type=int)
    p.add_argument('--extra')
    p.add_argument('--kv-bins',choices=['off','128,272','64,128,272'])
    p.add_argument('--extra-version',choices=['v4','v6','v7','v8','v9','v10','v11','v12'],help='or use --extra-file /path/to/extra.py')
    f=p.add_mutually_exclusive_group()
    f.add_argument('--dft',dest='frontend',choices=('view','gather','framed'))
    f.add_argument('--mel',dest='frontend',action='store_const',const='mel')
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--queue-size',type=int,default=32,help='waiting requests, in addition to the executing batch')
    p.add_argument('--wait-ms',type=int,default=12,help='coalescing budget from queue admission')
    p.add_argument('--request-timeout',type=float,default=90.,help='seconds, including queue and graph execution')
    p.add_argument('--warmup-batches',type=int,default=1)
    p.add_argument('--warm-shapes','--warmup-shapes',nargs='+',type=int,default=[],
                   help='extra top-level warm widths, e.g. --max-shapes 3 --warm-shapes 3')
    p.add_argument('--max-shapes',type=int,default=2,help='top-level decoder graph roots')
    p.add_argument('--round-batch',action='store_true',help='pad up to the next prewarmed graph width')
    p.add_argument('--tail-idle',type=float,default=60.,help='release idle tail shapes after seconds, 0 disables idle reclamation')
    p.add_argument('--dry-run',action='store_true',help='validate setup and print argv without loading torch or binding a port')
    a=p.parse_args(argv)
    plan=recipe(a.cmd) if a.cmd else {}
    a.enc=plan.get('enc','off')
    for k,val in dict(batch_size=8,threads=6,extra='shared+scale+addln',frontend='mel',kv_bins='128,272').items():
        if getattr(a,k) is None:setattr(a,k,plan.get(k,val))
    a.buckets=a.buckets if a.buckets is not None else plan.get('buckets',[6,4,2])
    if a.decoder_check is None:a.decoder_check=plan.get('decoder_check',min(a.batch_size,8))
    require(1<=a.threads<=32 and 1<=a.batch_size<=40 and 1<=a.decoder_check<=max(8,a.batch_size),
            'CPU threads 1..32, batch 1..40, parity probes 1..max(8,batch)')
    require(a.buckets==sorted(set(a.buckets),reverse=True) and all(1<=b<=32 for b in a.buckets)
            and len(a.buckets)<=16,'need 1..16 distinct descending bucket sizes')
    require(1<=a.port<=65535 and 1<=a.queue_size<=128 and 0<=a.wait_ms<=1000,'invalid port, queue or coalescing budget')
    require(0<a.request_timeout<=3600 and a.request_timeout*1000>a.wait_ms and 0<=a.tail_idle<=86400,
            'check request timeout and tail idle time')
    require(1<=a.warmup_batches<=50 and 1<=a.max_shapes<=min(16,a.batch_size),'invalid warmup or shape limit')
    require(a.extra=='off' or re.fullmatch(r'[a-z]+(?:\+[a-z]+)*',a.extra),'invalid fusion variant')
    require(not (a.extra_version and a.extra_file),'specify --extra-version or --extra-file')
    require('joint' not in a.extra.split('+'),'joint layout conflicts with adaptive compaction')
    warm_plan(a)
    flags=set(a.extra.split('+'))
    kernels=flags & ASCEND_C.keys()
    require(len(kernels)<=1,'use either +vec or +asc, not both')
    a.kernel=next(iter(kernels),None)
    a.ln='tinyln' in flags
    a.pg='pg' in flags
    require(a.enc=='off' or a.pg,'flat encoder requires a PG preset')
    require(not a.pg or a.ln,'prefix graph needs fused normalization')
    require(not a.ln or a.kernel=='vec','tinyln requires the valid-prefix attention kernel')
    if a.kernel:
        require({'shared','scale'}<=flags and flags<={'shared','scale','addln','eval','inplace','combine','tinyln','pg',a.kernel},
                'use shared+scale with either +vec or +asc')
        allowed=('v10','v11','v12') if a.pg else ('v8','v9') if a.ln else ('v7',)
        require(a.extra_version is None or a.extra_version in allowed,'recipe incompatible with kernel version')
    else:require(not a.ascendc_dir,'--ascendc-dir requires +vec or +asc')
    for k in ('model_dir','manifest','run_dir','engine_root','cmd','kern_file','extra_file','npu_mel_file','ascendc_dir'):
        if getattr(a,k,None) is not None:setattr(a,k,getattr(a,k).expanduser().resolve())
    return a

def sources(a):
    root=a.engine_root
    require(root.is_dir(),'missing engine root')
    files={}
    def pick(name,*paths):
        p=next((p for p in paths if p.is_file()),None)
        require(p is not None,'missing source '+name)
        files[name]=p.resolve()
    def explicit(name,override,*paths):
        if override is not None:pick(name,override)
        else:pick(name,*paths)
    explicit('kern.py',a.kern_file,root/'kern.py',root/'b2_round2/v5/kern.py',root/'v5/kern.py')
    for f in ('decoder_opt/decoder_opt.py','b2_fast/b2_fast.py','b2_fast/adaptive/adaptive.py',
              'b2_frontend/fast_mel.py'):
        name=Path(f).name
        pick(name,root/name,root/f)
    if a.kv_bins!='off':pick('kv_bucket.py',root/'kv_bucket.py',root/'b2_bucket/kv_bucket.py')
    if a.extra!='off':
        v6=bool(set(a.extra.split('+'))&{'pack','ct','single','mm','lin'})
        version=a.extra_version or ('v11' if a.enc!='off' else 'v10' if a.pg else 'v8' if a.ln else 'v7' if a.kernel else 'v6' if v6 else 'v4')
        if a.enc!='off':
            pick('enc_opt.py',root/'b2_round2'/version/'enc_opt.py',root/version/'enc_opt.py',root/'enc_opt.py')
        paths=[root/'b2_round2'/version/'extra.py',root/version/'extra.py']
        if not a.extra_version:
            if v6:paths.append(root/'extra.py')
            else:paths.insert(0,root/'extra.py')
        elif a.kernel:paths.append(root/'extra.py')
        if a.kernel:
            wrapper=ASCEND_C[a.kernel][0][:-3]
            paths=[p for p in paths if p.is_file() and wrapper in p.read_text(encoding='utf8')]
        explicit('extra.py',a.extra_file,*paths)
        if v6:require('"pack"' in files['extra.py'].read_text(encoding='utf8'),'pass --extra-file /path/to/v6/extra.py')
        if a.kernel:
            require(wrapper in files['extra.py'].read_text(encoding='utf8'),'select v7 extra.py for +'+a.kernel)
            triple=ASCEND_C[a.kernel]+(SMALL_LN if a.ln else ())+('cube19.asc','libcube19.so','cbank19.py','cube19core.py','qnorm20.asc','gq19.asc','libqnorm20.so','libgq19.so','ffbank20.py','gqbank19.py','gain19.npy','boost20.npy','qbank21.py','q21.npy')
            from performance import active
            if active() is not None:
                triple=tuple(n for n in triple if not n.endswith('.npy'))
            # Both wrappers call Path(__file__).resolve() before loading their
            # .so. Require a single physical directory containing the full trio.
            candidates=([a.ascendc_dir] if a.ascendc_dir else
                          [files['extra.py'].parent,root,root/version,root/'b2_round2'/version])
            for base in candidates:
                if not (base/triple[0]).is_file():continue
                origin=(base/triple[0]).resolve().parent
                if all((origin/n).is_file() for n in triple):
                    for n in triple:pick(n,origin/n)
                    break
            require(triple[0] in files,'missing prebuilt v7 files together: '+', '.join(triple)+
                    ' (use --ascendc-dir). Service never compiles kernels.')
    if a.frontend!='mel':
        require('--dft' in files['kern.py'].read_text(encoding='utf8'),'select v5 kern.py for --dft')
        explicit('npu_mel.py',a.npu_mel_file,files.get('extra.py',files['kern.py']).parent/'npu_mel.py',files['kern.py'].parent/'npu_mel.py',root/'npu_mel.py',
                 root/'b2_round2/v5/npu_mel.py')
    candidates=(root/'asr_adaptation',root/'l20_ready/app/asr_adaptation',
                files['decoder_opt.py'].parent/'asr_adaptation',
                files['decoder_opt.py'].parent.parent/'l20_ready/app/asr_adaptation')
    src=next((p for p in candidates if (p/'whisper_backend.py').is_file()),None)
    require(src is not None,'missing asr_adaptation')
    for name in ('whisper_bench.py','whisper_backend.py','runner.py','whisper_models/snapshots.py',
                 'whisper_models/models.lock.json'):
        require((src/name).is_file(),'missing asr_adaptation/'+name)
    return files,src.resolve()

def kernel_hashes(a,files):
    if not a.kernel:return {}
    return {name:digest(files[name]) for name in ASCEND_C[a.kernel]}

def arguments(a):
    from performance import active
    model = active().key if active() else 'naijavox'
    extra=['--extra',a.extra] if a.extra!='off' else []
    if a.enc!='off':extra.extend(['--enc',a.enc])
    frontend=['--mel'] if a.frontend=='mel' else ['--dft',a.frontend]
    banks=['--kv-bins',a.kv_bins] if a.kv_bins!='off' else []
    args=['--card','910B3','--model',model,'--model-dir',a.model_dir,
          '--manifest',a.manifest,'--mode','whole','--dtype','float16','--attention','eager','--sync-stages',
          '--seed',1217,'--threads',a.threads,'--wait-ms',0,'--max-tokens',256,'--check-every',4,
          '--batch-size',a.batch_size,'--concurrency',a.batch_size,'--decoder-mode','graph',
          '--out',a.run_dir/'session','--encoder-sdpa','--decoder-check',a.decoder_check,
          '--decoder-slots',a.max_shapes,'--ia','ifa','--ia-self','--update','npu',
          '--compact','--buckets',*a.buckets,'--placement','duration',*banks,*frontend,*extra]
    return list(map(str,args))

@contextmanager
def runtime(files,asr,anchor=None):
    # kern.py hashes local file names relative to cwd. Link trusted exact files
    # without changing them or copying a fork. Linux deployment only.
    old_cwd=Path.cwd()
    old_path=sys.path[:]
    old_argv=sys.argv[:]
    # CANN compilation subprocesses keep the launch directory as their cwd
    # through interpreter shutdown. Retain the links in the unique run folder.
    from contextlib import nullcontext
    if anchor is not None:
        anchor.mkdir(mode=0o700,exist_ok=False)
    with (nullcontext(anchor) if anchor is not None else tempfile.TemporaryDirectory(prefix='local-asr-')) as td:
        d=Path(td)
        for name,f in files.items():(d/name).symlink_to(f)
        (d/'asr_adaptation').symlink_to(asr,target_is_directory=True)
        try:
            sys.path[:0]=[str(d),str(asr)]
            os.chdir(d)
            yield d
        finally:
            os.chdir(old_cwd)
            sys.argv[:]=old_argv
            sys.path[:]=old_path

def launch(ctrl,a,files,asr):
    from runner import read_items
    import adaptive
    require(Path(adaptive.__file__).resolve()==files['adaptive.py'],'unexpected adaptive.py import')
    require(Path(adaptive.SRC).resolve()==asr,'engine is importing a different asr_adaptation')
    expected=kernel_hashes(a,files)
    called=False
    def dispatch(args,engine):
        nonlocal called
        called=True
        require(isinstance(engine,adaptive.AdaptiveBackend) and engine.host['card']=='910B3'
                and engine.device=='npu' and not engine.original,'expected validated 910B3 AdaptiveBackend')
        require(not engine.slots,'parity slot not released')
        require(args.batch_size==a.batch_size and args.decoder_slots==a.max_shapes,'engine argument mismatch')
        if expected:
            require(engine.host.get('ascend_c')==expected,'v7 wrapper identity differs from selected Ascend C files')
        if a.ln:
            require(engine.host.get('smallln')=={k:digest(files[k]) for k in SMALL_LN},'normalization identity mismatch')
        args.out.mkdir(exist_ok=False)
        info=dict(card='910B3',model=args.model,dtype='float16',mode='whole',frontend=a.frontend,
                  extra=a.extra,kv_bins=a.kv_bins,buckets=a.buckets,ascend_c=expected,
                  weights_sha256=engine.snapshot['weights_sha256'],parity_count=args.decoder_check)
        from calibration812 import load,service_data
        require(args.seed==1217 and args.decoder_check==8 and not args.ids, 'startup parity contract')
        inputs=service_data(args.manifest)
        warm=list(inputs.warm)
        engine.audio11=list(inputs.fc1)
        info.update(parity_frames=1500,warm_count=len(warm),calibration_paired=inputs.paired,
                    calibration_inputs=inputs.digest)
        load.cache_clear()
        del inputs
        try:ctrl.run(engine,warm,info)
        finally:
            # This is a deployment lifecycle summary, deliberately outside benchmark schemas.
            result=dict(kind='local_whisper_service',state='service_stopped',run_id=ctrl.run_id,
                        final_health=ctrl.health())
            (args.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        return result
    # Preserve the original launcher, AMP, hardware, snapshot and exact decoder
    # parity checks. Only replace the finite measurement callback in this process.
    original=adaptive.bench
    adaptive.bench=dispatch
    sys.argv[:]=['kern.py',*arguments(a)]
    try:
        try:runpy.run_path(str(Path.cwd()/'kern.py'),run_name='__main__')
        except SystemExit as e:
            if e.code not in (None,0):raise
        require(called,'launcher did not enter the service callback')
    finally:adaptive.bench=original

def main():
    a=parse()
    files,asr=sources(a)
    meta=dict(kind='whisper_local_serve',listen=f'127.0.0.1:{a.port}',source_sha256={k:digest(f) for k,f in files.items()},
              recipe_sha256=digest(a.cmd) if a.cmd else None,argv=arguments(a),wait_ms=a.wait_ms,
              request_timeout_s=a.request_timeout,queue_limit=a.queue_size,tail_idle_s=a.tail_idle,
              warmup_batches=a.warmup_batches,warm_shapes=warm_plan(a),ascend_c=kernel_hashes(a,files),
              round_batch=a.round_batch,service_sha256={k:digest(Path(__file__).parent/k) for k in ('block_step.py','serve.py','local_http.py','first_visible.py','ready.py')})
    if a.dry_run:
        print(json.dumps(meta,indent=2,ensure_ascii=False))
        return
    require(sys.platform.startswith('linux') and sys.version_info>=(3,11),'use the Linux Python 3.11 NPU image')
    require(a.model_dir.is_dir() and (a.model_dir/'model.safetensors').is_file() and a.manifest.is_file(),
            'local locked checkpoint and evaluation manifest are required')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
    os.umask(0o077)
    a.run_dir.mkdir(parents=True,exist_ok=False)
    (a.run_dir/'launcher.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    ctrl=Controller(a)
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,ctrl.request_drain)
    try:
        with runtime(files,asr,a.run_dir/'runtime'),LocalServer(ctrl,a.port) as server:
            thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.1},daemon=True)
            thread.start()
            try:launch(ctrl,a,files,asr)
            finally:
                if not ctrl.stop.is_set():ctrl.close('initialization_failed')
                server.shutdown()
                thread.join(2)
    finally:
        # Engine errors also settle admitted jobs. Flush those failure replies
        # before releasing the worker process.
        ctrl.replies.drain()

if __name__=='__main__':main()
