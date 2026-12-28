"""Embed into a trusted, separately provisioned and independently verified P34 worker.
Never runs calibration. Only one owner and one call at a time. No answer/scoring API.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib,tarfile,threading,time
from ingest37 import B,CROSS,D,MODEL,P34,PCM_LIMIT,RATE,Capability,require,digest,private_size,stream,EVIDENCE
from native37 import parent

FC1="8a5d26502115e59dbb640b897882bc7f70dec37437f821766aa7a32ac758a10b"
DIRECTIONS="d6bd9564f22eddd6bc510a81f84f2c5fbbc0b1c335f69a646afe716804dce3a1"
WIDTHS=(184,158,132,106,84,62,48,32,20,8,1)

def check_code(archive,ops,stage,rank):
    require(__debug__,"Python assertions required by frozen runtime")
    require(digest(archive)==P34,"wrong P34 archive")
    with tarfile.open(archive) as tf:
        for module,name in ((ops,"duplex"),(stage,"prefetch34"),(rank,"rank19")):
            src=tf.extractfile("p34/"+name+".py").read()
            require(Path(module.__file__).read_bytes()==src,"runtime source differs "+name)
    require(ops.MAP16==CROSS and ops.ET==10 and ops.NG==20 and ops.LOOP17=="none","wrong parent dimensions")

def validate_engine(e,ops,rank):
    """Additional live checks, never a substitute for the original warm/capture tests."""
    a=e.args
    require(e.device=="npu" and e.dtype==e.torch.float16 and e.snapshot["weights_sha256"]==MODEL,"wrong model or device")
    require(a.card=="910B3" and a.combo=="early15" and a.decoder_mode=="graph" and a.max_tokens==256 and
            a.check_every==4 and a.placement=="duration" and a.batch_size==200 and tuple(a.buckets)==WIDTHS,
            "decoder configuration")
    require(a.bucket8["active23"]=="oldx4" and a.bucket8["mode"]=="compact" and a.r8["BUCKET8_DMA"]=="1" and
            a.r8["MASS8"]=="fa_batch_900","wrong cache configuration")
    opt=e._encoder_opt
    q=opt.quant10
    require(not q.calibrating and tuple(q.ops)==("fc1",) and
            q.stats["banks"]["1500"]["calibration_sha256"]==FC1==ops.CAL18,"unverified FC1")
    front=e.front17
    require(front.depth==2 and not front.blocking and set(front.methods)==set(CROSS) and
            all(front.methods[k]=="stream" and front.ledger[k]["stream_mismatch"]==0 for k in CROSS),"front end")
    g=opt.group18
    require(g.enabled and g.phase=="measure" and all(g.valid[k]==[True]*32 and g.checks[k]["encoder_equal"]
            for k in CROSS),"grouped projections not verified")
    roots={(x.b,x.stats["frames"]):x for x in e.slots.values()}
    require(set(roots)=={(1,1500)}|{(200,n) for n in CROSS.values()} and len(e.slots)==4,"root geometry")
    for (b,n),root in roots.items():
        require(root.graph is not None,"uncaptured graph")
        if b==200:
            require(tuple(root.penc.shape)==(200,n,1280) and set(root.children)==set(WIDTHS)
                and all(y.graph is not None for y in root.children.values()),"incomplete parent or child")
    spec=rank.measure(e)
    require(spec["source"]==MODEL and spec["calibration_sha"]==DIRECTIONS and spec["decoder"]=="ifa"
        and spec["narrow_kv_projection"]=="int8" and spec["layers"]==[0,1,2,3,5,9,11,31],"rank configuration")
    require(set(spec["checks"])==set(CROSS.values()) and
        all(x["head_dim"]==32 and (x["relative_l2"]<.03 or x["max_abs"]<.005)
        for x in spec["checks"].values()),"rank check")
    require(int(front.s.npu_stream)==int(e.acc.current_stream().npu_stream),"wrong current stream")

def select(e,ops,size):
    # Same fields as duplex.install.replay.select; False is the independent singleton.
    s=size or 1500
    e.frames14=s
    o=e._encoder_opt
    o.compress_from=0
    o.keep_to,_,o.pool_stride,_=ops.LAYOUT14.get(s,(0,0,7,0))
    o.use_mass=s!=1500
    e.protect_loops=o.use_mass

def load_items(rows,job):
    require(job.end-job.start==200 and job.encoder in CROSS,"full graph batches only")
    items=[]
    for x in rows[job.start:job.end]:
        require(x.samples<=PCM_LIMIT[job.encoder],"unsupported input length")
        parts=list(stream(x,parent().chunks))
        require(len(parts)==1 and parts[0][0]==0,"never split rank input")
        items.append(NS(pcm=parts[0][1],lang=x.lang,duration=x.samples/RATE,seq=x.index))
    return items

def decode_rows(e,task,tokens,reset):
    """Keep the parent prompt and row mapping, including forced EOS followed by B1."""
    require(len(task.ps)==len(tokens)==len(task.items)==B,"decoder row count")
    pending=list(e.retry_rows)
    require(len(dict(pending))==len(pending) and all(type(j) is int and 0<=j<B and
            type(n) is int and 1<=n<=256 for j,n in pending),"invalid pending singleton")
    reset()
    out=[]
    for item,(ids,eos),pr in zip(task.items,tokens,task.ps,strict=True):
        require(len(pr)==4 and pr[1] is not None,"forced language missing")
        out.append(dict(text=e.tok.decode(ids,skip_special_tokens=True).strip(),tokens=list(ids),
                        eos=bool(eos),language_token=e.tok.id_to_token(pr[1]),retry_step=None))
    for j,n in pending:
        fixed,stats=e.infer([task.items[j]])
        e.acc.synchronize()
        require(len(fixed)==1 and stats["encoder_window_s"]==30 and not fixed[0]["auto_language"] and
                list(fixed[0]["prompt"])==list(task.ps[j]),"retry result changed prompt")
        final=fixed[0]
        out[j]=dict(text=final["text"],tokens=list(final["tokens"]),eos=bool(final["eos"]),
                    language_token=final["language_token"],retry_step=n)
    require(all(x["eos"] for x in out),"truncated rank output; no implicit segmentation or re-decode")
    return out

class Resident:
    """Binding to the owner's active device stream. Resources and source must be trusted by the caller."""
    def __init__(self,engine,ops,stage,rank,*,pairs=frozenset(),private_budget=0,archive=None):
        check_code(Path(archive) if archive else D.parent/"offline34/p34.tgz",ops,stage,rank)
        self.eng,self.ops,self.stage,self.rank=engine,ops,stage,rank
        self.thread=threading.get_ident()
        self.failed=self.busy=False
        self.pairs=frozenset(pairs)
        require(all(a in CROSS and (CROSS[a],b) in EVIDENCE for a,b in self.pairs),"unverified geometry")
        require(type(private_budget) is int and private_budget>=0,"private memory ceiling")
        self.budget=private_budget
        self.capability()

    def capability(self):
        require(not self.failed and not self.busy and self.thread==threading.get_ident(),"unavailable or wrong owner")
        validate_engine(self.eng,self.ops,self.rank)
        free=0
        if self.budget and self.pairs:
            try:free=max(0,int(self.eng.acc.mem_get_info()[0]))
            except (AttributeError,NotImplementedError):pass
        return Capability(frozenset(CROSS),self.pairs,min(self.budget,free))

    def process(self,rows,jobs,opt):
        cap=self.capability()
        require(not self.busy and not self.failed and opt.profile!="native","explicit rank runtime required")
        require(opt.max_inflight>=200 and all(x.encoder in cap.roots and x.end-x.start==200 for x in jobs),"parent capacity")
        require(all(x.end==y.start and x.lead and (x.encoder,y.encoder) in cap.pairs
                    for x,y in zip(jobs,jobs[1:])) and jobs and not jobs[-1].lead,"invalid chain")
        keys=tuple(x.encoder for x in jobs)
        ahead=len(jobs)>1
        if ahead:
            require(opt.profile=="rank19-ahead" and opt.max_inflight>=400,"no early work under strict cap")
            require(private_size(keys)<=cap.private_budget,"capacity changed before launch")
        return self._iterate(rows,jobs,keys,ahead)

    def _iterate(self,rows,jobs,keys,ahead):
        # Do not leave inference_mode enabled while client code consumes a result batch.
        require(not self.busy and not self.failed and self.thread==threading.get_ident(),"not available")
        self.busy=True
        gen=self._process(rows,jobs,keys,ahead)
        try:
            try:
                for job in jobs:
                    require(self.thread==threading.get_ident(),"iterator owner changed")
                    with self.eng.torch.inference_mode():
                        packet=next(gen)
                    yield packet
            finally:
                with self.eng.torch.inference_mode():gen.close()
        except GeneratorExit:
            raise
        except BaseException:
            self.failed=True
            raise
        finally:self.busy=False

    def _process(self,rows,jobs,keys,ahead):
        e,ops=self.eng,self.ops
        main=e.acc.current_stream()
        o=e._encoder_opt
        saved=e.frames14,e.protect_loops,o.compress_from,o.keep_to,o.pool_stride,o.use_mass
        choose=lambda key:select(e,ops,key)
        router=None
        previous=0
        current=load_items(rows,jobs[0])
        try:
            if ahead:router=self.stage.Stage(e,"B",main,choose,keys,time.perf_counter(),ops)
            for i,j in enumerate(jobs):
                outputs=[]
                choose(j.encoder)
                task=router.launch(i,current) if router else ops.pair(e,current,main,i)
                task.last.synchronize()
                require(task.bid==i and len(task.parts)==20 and any(task.hs is s.penc for s in e.slots.values()
                         if s.b==200),"wrong encoder bank")
                following=load_items(rows,jobs[i+1]) if j.lead else None
                e.lengths=[len(x.pcm) for x in current]
                tokens=router.decode(i,task.hs,task.ps,following) if router else e.decode(task.hs,task.ps)
                main.synchronize()
                advanced=len(router.pending.parts) if router and router.pending is not None else 0
                why=j.reason
                if j.lead and not advanced:
                    why=next((q["reason"] for q in router.fallbacks if q["batch"]==i),"no_complete_window")
                results=decode_rows(e,task,tokens,lambda:choose(False))
                require(len({r.seq for r in current})==B and all(r.seq==j.start+n for n,r in enumerate(current)),
                        "input permutation")
                for ix,(item,pred) in enumerate(zip(current,results,strict=True)):
                    early=ix<previous*10
                    retried=pred["retry_step"] is not None
                    outputs.append(dict(index=item.seq,lang=item.lang,path="rank19_b1_retry" if retried else
                        "rank19_prefetched" if early else "rank19_parent",primary_encoder=j.encoder,
                        primary_cross=ops.MAP16[j.encoder],primary_prefetched=early,final_encoder=1500 if retried else j.encoder,
                        final_cross=1500 if retried else ops.MAP16[j.encoder],batch_start=j.start,
                        following_tiles_issued=advanced,reason=why,segmented=False,
                        scheduling="ahead" if advanced else "parent",source=P34,
                        audio_sha256=hashlib.sha256(item.pcm).hexdigest(),**pred))
                previous=advanced
                del task,current,item
                current=following
                if i+1<len(jobs):
                    # Deliver the full completed group before admitting anything beyond its successor.
                    yield outputs
            if router:
                router.close()
                audit=router.report()
                require(audit["reclaimed"] and audit["peak_admitted"]<=400 and audit["max_outstanding"]<=1,
                        "incomplete handoff or quota")
        finally:
            try:
                if router:router.close()
            finally:
                try:e.acc.synchronize()
                finally:e.frames14,e.protect_loops,o.compress_from,o.keep_to,o.pool_stride,o.use_mass=saved
        yield outputs
