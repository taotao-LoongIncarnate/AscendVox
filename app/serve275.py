"""One explicit service per process. All HTTP listeners use 127.0.0.1."""
import argparse,gc,hashlib,json,os,signal,sys,threading,time,traceback
from pathlib import Path
from collections import Counter
HOME=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok:raise RuntimeError(msg)

class Tally:
    """Keep counts only. Neither input nor request identity is retained."""
    __slots__=('n',)
    def __init__(self):self.n=0
    def append(self,_):self.n+=1

class StepTally:
    # Totals include priming. Separate positive request tickets from negative synthetic ones.
    def snapshot(self):
        return dict(requests_only=dict(self.pressure),busy_ns=dict(self.clock),total=dict(self.by_width))
    def __init__(self):
        self.by_width,self.pressure,self.clock=Counter(),Counter(),Counter()
    def append(self,mark):
        w=(len(mark)-2)//3
        self.by_width[w]+=1
        if mark[3]>0:
            self.pressure[w]+=1
            self.clock[w]+=mark[1]-mark[0]

def prepare_dirs(run):
    run.mkdir(mode=0o700,parents=True,exist_ok=False)
    os.chdir(run)
    os.environ['ASR_RUN_ROOT']=str(run)

def reference_config(root,run,weights,model):
    # The reference owner checks the model checksum on load, and owns its first import.
    backend=root/'fullserve143'/'backend143.py'
    plan=json.loads((backend.parent/'_full143/plan.json').read_bytes())[model]
    cfg=dict(languages=sorted(plan['prompts']),backend=str(backend),
             backend_sha256=hashlib.sha256(backend.read_bytes()).hexdigest(),mode='reference',
             options=dict(model=model,mode='reference',weights=str(weights)))
    dest=run/'reference.json'
    with dest.open('x',encoding='utf8') as f:json.dump(cfg,f)
    return dest

def drain(broker,timeout):
    deadline=time.monotonic()+timeout
    while True:
        if not broker.lock.acquire(timeout=max(0.,deadline-time.monotonic())):return False
        try:
            for o in broker.owners:o.accepting=False;o.requested=True
            if broker.failed:return False
            if not broker.taken and not any(broker.queues):return True
        finally:broker.lock.release()
        left=deadline-time.monotonic()
        if left<=0:return False
        time.sleep(min(.01,left))


def finish_workers(broker,workers,*,sockets=(),listeners=(),frozen=False,failures=None,timeout=35):
    """Attempt all teardown steps, propagating the earliest failure after cleanup.

    Draining has its own budget. HTTP server_close can wait for a handler,
    and retiring a future can call arbitrary callbacks. Bound these host-side
    operations without moving any model work off its owning thread.
    """
    if failures is None:failures=[]
    primary=sys.exception()
    if primary is not None:failures.append(primary)

    def record(where,exc):
        exc.add_note('during '+where)
        failures.append(exc)

    drained=False
    try:drained=drain(broker,timeout)
    except BaseException as exc:record('request drain',exc)
    deadline=time.monotonic()+timeout

    def join(label,thread):
        if getattr(thread,'ident',True) is None:return
        # Give every remaining close attempt a chance even if another
        # operation has exhausted most of the shared cleanup budget.
        thread.join(timeout=max(.01,deadline-time.monotonic()))
        if thread.is_alive():raise TimeoutError(label+' did not finish')

    def close(label,operation):
        errors=[]
        def run():
            try:operation()
            except BaseException as exc:errors.append(exc)
        try:
            helper=threading.Thread(target=run,daemon=True,name=label)
            helper.start()
            join(label,helper)
            if errors:record(label,errors[0])
        except BaseException as exc:record(label,exc)

    close('broker retirement',broker.retire)
    for i,worker in enumerate(workers):
        try:join(f'worker {i}',worker)
        except BaseException as exc:record(f'worker {i}',exc)
    for i,server in enumerate(sockets):
        started=i<len(listeners) and getattr(listeners[i],'ident',True) is not None
        close(f'listener {i}',server.drain if started else server.server_close)
    for i,listener in enumerate(listeners):
        try:join(f'listener thread {i}',listener)
        except BaseException as exc:record(f'listener thread {i}',exc)
    if frozen:
        try:gc.unfreeze()
        except BaseException as exc:record('GC unfreeze',exc)
    if failures:
        first=failures[0]
        for exc in failures[1:]:
            if exc is not first:first.add_note('additional shutdown failure: '+type(exc).__name__)
        if first is not primary:raise first
    return drained


_retained_owner=None


class DirectOwner:
    """Only the loading thread may close the model, after every device worker exits."""
    def __init__(self,load,workers,report,finished=None):
        self.load,self.workers,self.report=load,workers,report
        self.finished=finished

    def __enter__(self):
        if _retained_owner is not None:
            self.report.update(model_cleanup='blocked',restart_required=True)
            raise RuntimeError('previous direct owner could not close, restart the process')
        self.context=self.load()
        return self.context.__enter__()

    def __exit__(self,kind,error,trace):
        global _retained_owner
        # An interrupted join must not count as proof that lane.serve exited.
        alive=sum(thread.is_alive() or (self.finished is not None and thread.ident is not None
                                       and not self.finished[i].is_set())
                  for i,thread in enumerate(self.workers))
        if alive:
            # Do not unwind the generator that owns the model and its streams
            # while a device call is still in progress. Never recycle this process.
            _retained_owner=self.context
            self.report.update(model_cleanup='retained',restart_required=True,
                               live_workers=alive,stopped_cleanly=False)
            message='live device worker at shutdown, model retained until process restart'
            if error is None:raise TimeoutError(message)
            error.add_note(message)
            return False
        try:
            self.context.__exit__(kind,error,trace)
        except BaseException as exc:
            _retained_owner=self.context
            self.report.update(model_cleanup='failed',restart_required=True,stopped_cleanly=False)
            if error is None:raise
            if error is not exc:error.add_note('direct model cleanup failed: '+type(exc).__name__)
        else:
            self.report['model_cleanup']='closed'
        return False


def save_exit(write,path,report):
    """A secondary diagnostic write failure must not mask the owner's exception."""
    primary=sys.exception()
    if primary is not None:report.update(failure_type=type(primary).__name__,stopped_cleanly=False)
    try:write(path,report)
    except BaseException as exc:
        if primary is None:raise
        primary.add_note('could not write exit receipt: '+type(exc).__name__)


def format312():
    import torch_npu
    raw=torch_npu._C._npu_getOption('ALLOW_INTERNAL_FORMAT')
    if type(raw)is bytes:raw=raw.decode('ascii')
    check(raw in ('','disable'),'unknown format')
    return raw

def joint(web,cfg,run,load,ports,active,producer,halt,*,nd=False,prime=False):
    from router191 import Broker
    began=web.now()
    owners=[web.Owner(cfg)for _ in range(2)]
    for i,o in enumerate(owners):o.lane=i
    from overlap667 import flags,cpu
    from policy670 import evidence
    from policy730 import evidence730
    import stream753,stream762
    counters753=stream753.install(web,os.environ.get('ASR_MODE616')=='ready')
    broker=Broker(owners)
    from prime337 import prime as warm
    broker.history=Tally()
    broker.events=Tally()
    stages=[threading.Event()for _ in range(5)]
    finished=[threading.Event()for _ in range(5)]
    errors=[]
    failures=[]
    def worker(i,lane):
        try:
            with lane.serve()as live:
                check(live.metadata['mode']==cfg['mode']and set(cfg['languages'])<=set(live.metadata['languages']),'model mismatch')
                from profile616 import setup_worker
                setup_worker(live._engine)
                from profile616 import active as ready616_selected
                if ready616_selected() and cpu():
                    from ahead649 import Front
                    orig=live._engine.fe
                    live._engine.fe=Front(orig.orig)
                    if i==0:
                        broker.prep.front=orig
                        broker.prep.enabled=True
                stages[i].set()
                broker.work(i,live,web,halt)
        except BaseException as ex:
            failures.append(ex)
            errors.append(type(ex).__name__)
            traceback.print_exc()
        finally:
            halt.set()
            stages[i].set()
            finished[i].set()
    threads=[];sockets=[];listeners=[]
    policy={4:'fourth',5:'fifth'}[active]
    report={'pid':os.getpid(),'active':active,'mode':cfg['mode'],'producer':producer,
            'stopped_cleanly':False,'production':False,'bound_host':'127.0.0.1'}
    frozen=False
    try:
        with DirectOwner(load,threads,report,finished) as (lanes,diag):
            slots=[l.backend._slot for l in lanes]
            setattr(broker,'rows'+producer,slots)
            setattr(broker,'switches'+producer,[])
            for s in slots:setattr(s,'audit'+producer,Tally())
            try:
                for i,lane in enumerate(lanes):
                    t=threading.Thread(target=worker,args=(i,lane),name=f'worker{i}')
                    threads.append(t)
                    t.start()
                    check(stages[i].wait(90)and not halt.is_set(),'lane failed to prepare')
                # Five thread-owned streams are initialized. No listener is accepting yet.
                if nd:
                    import torch
                    torch.npu.synchronize()
                    check(format312()=='','initial format')
                    torch.npu.config.allow_internal_format=False
                    check(format312()=='disable','late ND')
                report['late_nd']=nd
                broker.switch('service',policy,'F')
                check(all(s.p4 is getattr(s,'prefix'+producer)['F'] for s in slots),'prefix F')
                report['startup']='slim' if 'cold451'in diag else 'batch' if diag.get('batch311') else ('compact' if 'private308' in diag else 'full')
                report.update(prefix='F',incremental_norm_widths=[1,2,3,4,5],ordered_fc2=True)
                warm_record=warm(broker,active if prime else 0)
                report['priming']=warm_record
                check(len(slots)==5 and all(not s.mix389 for s in slots),'warmup mix mode')
                for s in slots:s.mix389=True
                report['joint_prompt']='M382+C440' if os.environ.get('ASR_MODE616')=='ready' else 'M382'
                report['warm_requests']=len(warm_record['rows'])
                for i,o in enumerate(owners):
                    sockets.append(web.HTTP(o,ports[i]))
                check(gc.isenabled()and not gc.get_freeze_count(),'unexpected garbage collector state')
                gc.collect(2);gc.freeze();frozen=True
                for i,(o,h) in enumerate(zip(owners,sockets)):
                    o.accepting=True
                    t=threading.Thread(target=h.serve_forever,args=(.03,),name=f'http{i}')
                    listeners.append(t)
                    t.start()
                check(all(l.metadata.get('encoder_attention_active')==os.environ['FA253_MODE'] for l in lanes),'encoder mode')
                report.update(model=cfg['options']['model'],encoder=os.environ['FA253_MODE'],release='730',fc1_730=evidence730(lanes),features667=flags(),scratch670=evidence(lanes),first_word642=os.environ.get('ASR_MODE616')=='ready',profile616=os.environ.get('ASR_MODE616','classic'),
                              reduction=os.environ['ASR_REDUCTION'],pipeline=os.environ['ASR_PIPELINE'],
                              research_only=True,quality_approved=False,metrics='aggregate')
                report['stream762']=stream762.ready()
                report['stream753']=dict(mode=counters753.mode,scope='connection')
                import model_runtime
                if model_runtime.is_registered(cfg['options']['model']):
                    report.update(model_runtime.get(cfg['options']['model']).evidence(),release="AscendVox")
                ready=dict(report,ports=[h.server_port for h in sockets],ready_ms=(web.now()-began)/1e6,
                      languages=cfg['languages'],metadata=lanes[0].metadata,
                      first_request_includes_cold_cost=not prime)
                ready.pop('stopped_cleanly')
                web.save(run/'ready.json',ready)
                print('ASR_READY',ready['ports'],flush=True)
                while not halt.wait(.20):
                    if (run/'STOP').exists():break
            finally:
                report['errors']=errors
                emptied=finish_workers(broker,threads,sockets=sockets,listeners=listeners,
                                       frozen=frozen,failures=failures)
                report['stream762_stats']=stream762.stats()
                report['stream753_stats']=counters753.read()
                report.update(cpu_prepared=broker.prep.count,handled=broker.history.n,errors=errors,failed=broker.failed,drained=emptied,
                    by_slot=[getattr(s,'audit'+producer).n for s in slots],
                    responses=[o.stats()for o in owners])
            check(emptied and not broker.failed and not errors and not any(o.failed for o in owners),'service failed or pending work')
        web.save(run/'engine.json',diag)
        if nd:
            check(format312()=='disable','ND drift')
        report['stopped_cleanly']=True
    finally:
        save_exit(web.save,run/'exit.json',dict(report,elapsed_ms=(web.now()-began)/1e6))

def main(args):
    from profile616 import resolve
    resolve(args)
    from overlap667 import options
    options(args)
    from policy670 import configure
    configure(args)
    from policy730 import configure730
    configure730(args)
    check(sys.version_info[:2]==(3,11)and sys.platform=='linux'and __debug__,'Linux and Python 3.11 without -O required')
    run=args.run.resolve()
    weights=args.weights.resolve(strict=True)
    manifest=json.loads((HOME/'release.json').read_bytes())
    import model_runtime
    if model_runtime.is_registered(args.model):
        ctx=model_runtime.get(args.model)
        ctx.check_weight(weights)
        manifest['models'][args.model]=dict(languages=ctx.plan['languages'],revision=ctx.legacy['revision'],
                                            vocabulary=ctx.spec['vocab'],weights_sha256=ctx.legacy['weights_sha256'])
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2')
    check(weights.name=='model.safetensors' and weights.is_file(),'supply model.safetensors')
    check(all(0<=x<=65535 for x in args.ports),'invalid port')
    if args.mode=='reference':
        check(args.reduction is None and args.pipeline is None,'research kernel choices require joint mode')
        check(not args.prime_workers,'priming requires joint mode')
        check(not args.late_nd,'format option requires joint mode')
        check(args.startup is None,'startup only applies to joint')
        check(args.encoder is None,'encoder selection is for joint mode only')
        check(len(args.ports)==1,'reference takes one port')
        sys.path.insert(0,str(HOME/'reference'))
        import serve142
        prepare_dirs(run)
        return serve142.serve(reference_config(HOME/'reference',run,weights,args.model),run/'reference',args.ports[0])
    check(len(args.ports)==2 and (args.ports[0]!=args.ports[1]or args.ports[0]==0),'supply two distinct ports or 0 0')
    check((HOME/'result/built.ok').is_file(),'run bash prepare.sh first')
    check(manifest['card'] in ('Ascend910B2','Ascend910B3') and manifest['version']=='730','kit identity')
    check(args.reduction!='x20' or args.encoder=='MIX','x20 requires --encoder MIX')
    os.environ.update(ASR_PIPELINE=args.pipeline or 'standard',ASR_REDUCTION=args.reduction or 'original')
    os.environ.update(CANDIDATE184='DEXQ',TRUNK186='G',FA253_MODE=args.encoder or 'FIA0')
    sys.path[:0]=[str(HOME/'kit'),str(HOME/'kit/app')]
    import serve142 as web,test_model
    prepare_dirs(run)
    if model_runtime.is_registered(args.model): ctx.begin(run)
    test_model.package()
    test_model.configure(run/'configs',args.model,'DEXQ',weights,HOME/'build/libself174.so')
    cfgpath=run/'configs/DEXQ.json'
    raw=json.loads(cfgpath.read_bytes())
    profile=manifest['models'][args.model]
    check(raw['languages']==profile['languages']and raw['options']['model']==args.model,'model profile')
    raw['queue_capacity']=20
    raw['max_connections']=192
    web.save(run/'service.json',raw)
    cfg=web.config(run/'service.json')
    import backend183
    check(Path(backend183.__file__).resolve()==Path(cfg['backend']),'unexpected adapter')
    if args.startup in ('batch','slim'):
        from functools import partial
        import lanes308
        twins=partial(lanes308.twins,batch=args.startup in ('batch','slim'),slim=args.startup=='slim')
    else:
        raise ValueError('supply --startup slim or batch')
    stop=threading.Event()
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.set())
    joint(web,cfg,run,lambda:twins(backend183,cfg['options']),args.ports,args.active,manifest['producer'],stop,nd=args.late_nd,prime=args.prime_workers)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('naijavox','large-v3'),default='naijavox')
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--prime-workers',action='store_true')
    parser.add_argument('--prepare-queued',action='store_true',help='prepare up to two queued CPU feature tensors')
    parser.add_argument('--encoder-fc1',choices=('original','direct'),default='original')
    parser.add_argument('--encoder-scratch',choices=('original','release','reuse'),default='original')
    parser.add_argument('--reserve-next',action='store_true',help='offer one prepared prompt to an already imminent owner step')
    parser.add_argument('--late-nd',action='store_true',help='joint process only, disable internal formatting once after capture')
    parser.add_argument('--pipeline',choices=('standard','buffered'),help='ordinary graph weights, default standard')
    parser.add_argument('--reduction',choices=('original','x20'),help='maximum reduction in MIX, default original')
    parser.add_argument('--startup',choices=('slim','batch'),help='select slim startup or batch with extra diagnostic graphs')
    parser.add_argument('--encoder',choices=('FIA0','MIX'),help='joint only, default FIA0. MIX uses research attention kernels')
    parser.add_argument('--mode',choices=('joint','reference'),required=True)
    parser.add_argument('--active',type=int,choices=(4,5))
    parser.add_argument('--profile',choices=('classic','ready'),default='classic',
        help='ready enables effective Mel columns, X20, buffered T and co-ready one/two-prompt graphs in five slots')
    parser.add_argument('--ports',nargs='+',type=int,required=True)
    main(parser.parse_args())

