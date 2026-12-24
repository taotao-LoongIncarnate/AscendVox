"""Build five contiguous cache rows and ordinary one-row graph fallbacks, then test partial reuse."""
from pathlib import Path
from contextlib import contextmanager
from time import monotonic_ns
from relay208 import Relay

@contextmanager
def setup(holders,cfg,log):
    import torch as t,torch_npu,_body174 as d,projection185
    from _full157.engine33 import PLAN
    from cross181 import Cross
    from pair203 import Row
    import p4rows208
    from cohort208 import bind_five,verify,need,Cohort,Op,masks
    from lanes186 import memory
    import hashlib
    folder=Path(cfg['library']).parent
    params=holders[0]._slot.dynamic.op.params
    import ln206
    log['norm211_sha']=ln206.load()['binary']
    original=d.Kernel(Path(cfg['library']))

    started=monotonic_ns()
    with t.inference_mode():
        a=holders[0]._engine.acc
        h=t.zeros((1,1500,1280),device=holders[0]._engine.device,dtype=t.half)
        def fresh(owner):
            e=owner._engine
            s=d.LaterZero(e,h,4,0)
            s.tokens.zero_()
            d.mask40.install(s,enabled=True)
            return s
        ss=[fresh(v)for v in holders]
        r=bind_five(*ss)
        import cube213
        from contextlib import nullcontext
        widths=(1, 2, 3, 4, 5)
        log['cube_widths']=list(widths)
        lib=folder/'libcube19.so'
        log['cube_sha']=hashlib.sha256(lib.read_bytes()).hexdigest()
        need(log['cube_sha']=='afff0c36ddba5e25a33760e589f2a3ba309d8eeae62f129e2ce1711c871d6ff8','cube library')
        bank=cube213.prepare(ss[0],params,lib)
        from fusion249 import Residual,single_scope
        rows249=(1, 2, 3, 4, 5)
        rn249=Residual(t,torch_npu,ss[0].decoder,folder.parent/'result/proof249')
        a.synchronize()
        log['fused249']=dict(widths=rows249,bytes=sum(x.numel()*x.element_size() for x in rn249.affine))
        log['cube_bytes']=bank.bytes
        log['cols327']=dict(lib=hashlib.sha256((folder/'libcols327.so').read_bytes()).hexdigest())
        need(log['cols327']['lib']=='a017b658459bbd8d858f0b8fb57d3a86efbf3e1d86fd09bc680574d445021bab','C327 build')
        from ordered287 import FC2
        at293=monotonic_ns()
        fc=FC2(ss[0].decoder,folder.parent/'libfc287.so','a99fb8033f7970956268a3e1d64456a6f9d68a12d339272b6b719dba21e6c006',1,'B3')
        log['fc293']=dict(bytes=fc.bytes,mode=fc.mode,lib='a99fb8033f7970956268a3e1d64456a6f9d68a12d339272b6b719dba21e6c006',pack_ns=monotonic_ns()-at293)
        import attach241
        import body279
        import writer285
        import layout324
        swap324=layout324.Layout(t,torch_npu,folder/'libswap324.so')
        need(swap324.sha=='d553e91d8db351fa39c5eca7fba06078f4fe4b078e86441fb12eb6898da9ea23','P324 binary')
        import fuse349,hashlib
        lib349=folder.parent/'libcausal349.so'
        h349=fuse349.Head(t,torch_npu,lib349)
        chk349=log['p349']=dict(lib=hashlib.sha256(lib349.read_bytes()).hexdigest(),rows=[],norm_calls=0)
        log['p324']=dict(binary=swap324.sha)
        head_path=folder/'libheads285.so'
        need(hashlib.sha256(head_path.read_bytes()).hexdigest()=='3a05897a1519f97ea362b12dd9d982b411545c4f6527e51cd5d9620161f3a03c','P290 binary')
        layout290=writer285.Writer(t,torch_npu,head_path)
        extra279=log['p279']=dict(key='J',body='N',keys=('J',),rows=[],norm_calls=0,writer='3a05897a1519f97ea362b12dd9d982b411545c4f6527e51cd5d9620161f3a03c')
        begin241=monotonic_ns()
        kv241=attach241.prepare(ss[0],folder/'libp4kv241.so','b041ba850bfbe8330e869f1ffebfdf255a03067ace46d47be2d0bfdad57ee83e')
        proof241=log['p241']=dict(binary='b041ba850bfbe8330e869f1ffebfdf255a03067ace46d47be2d0bfdad57ee83e',bytes=kv241.bytes,pack_ns=monotonic_ns()-begin241,rows=[])
        from rows_op225 import Rows225
        single=Rows225(folder/'rows225.so')
        log['cross218']={'private_match':[], 'joint':{}}
        prompts=PLAN[cfg['model']]['prompts']
        langs=tuple(x for x in ('en','pcm','ha','yo','ig')if x in prompts)
        need(set(langs)==set(prompts) and {'en','ha'}<=set(langs),'prompt profile')
        # The old and new regular graphs are compared at the same real cache addresses per new slice.
        for i,s in enumerate(ss):
            h.copy_(((t.arange(h.numel(),dtype=t.int32)%257-128).float()/(256+i*16)).half().view(h.shape))
            pp=[prompts['ha' if i else 'en']]
            old=holders[i]._slot
            d.plant(s,h,pp)
            s.sealed=True
            need(s.engine.current is old,'owner before promotion')
            s.p4=p4rows208.capture(d,s,h,pp,r,ss,i,prompts)
            p4rows208.replay(s,h,pp[0])
            cross=Cross(s.decoder,torch_npu.npu_incre_flash_attention)
            with cross.select(True):s.dynamic=projection185.PackedGraph(s,Row(original,params,r,i,s))
            need(cross.calls==[4]*32,'cross capture')
            def probe(slot):
                z=p4rows208.probe(d,s,h,pp[0]) if slot is s else slot.p4(h,pp)
                x=d.digest(z,slot.p4.raw,slot.pos,slot.done,slot.input,slot.tokens[3],*d.arrays(slot,False),*d.arrays(slot,True))
                slot.dynamic.replay()
                return x,d.digest(slot.dynamic.raw,slot.dynamic.post,slot.done,slot.pos,slot.input,*d.arrays(slot,False))
            standard=probe(s)
            need(probe(old)==standard,'cold B1 check')
            priv=old.dynamic
            try:
                old.p4(h,pp)
                route=Cross(old.decoder,single.single)
                with route.select(True):
                    old.dynamic=projection185.PackedGraph(old,priv.op)
                need(route.calls==[4]*32,'private W invocation')
                w=probe(old)
            finally:
                old.dynamic=priv
            p4rows208.replay(s,h,pp[0])
            route=Cross(s.decoder,single.single)
            with route.select(True),single_scope(s.decoder,rn249),fc.bind(s.decoder,1):
                s.dynamic=cube213.row_graph(s,Row(original,params,r,i,s),bank)
            s.dynamic.fuse249=rn249
            s.dynamic.fc293=fc
            need(route.calls==[4]*32,'physical W invocation')
            need(w==probe(s),'W private vs physical')
            tick241=monotonic_ns()
            alt241=attach241.capture(kv241,d,s,h,pp,probe,w)
            s.prefix241={'T':s.p4,'O':alt241}
            proof241['rows'].append(dict(row=i,match=True,cold_ns=monotonic_ns()-tick241))
            for k290 in extra279['keys']:
                tick279=monotonic_ns()
                start279=rn249.calls
                before290=layout290.count
                if k290=='N':
                    probe279=body279.capture(d,s,h,pp,'N')
                elif k290=='J':
                    probe279=layout324.capture(d,s,h,pp,layout290,swap324)
                else:
                    probe279=writer285.capture(d,s,h,pp,'N',layout290)
                n279=rn249.calls-start279
                writes=layout290.count-before290
                need(n279==384 and writes==(128 if k290 in ('H','J')else 0) and s.p4 is s.prefix241['T'],'P290 capture')
                try:
                    s.p4=probe279
                    need(probe(s)==w,'P290 private P4/P5 mismatch')
                finally:
                    s.p4=s.prefix241['T']
                s.prefix241[k290]=probe279
                extra279['rows'].append(dict(row=i,key=k290,match=True,cold_ns=monotonic_ns()-tick279,
                                             norm=n279,writes=writes))
                extra279['norm_calls']+=n279
            need(t.isfinite(s.dynamic.raw).all().item(),'nonfinite W')
            mark349=monotonic_ns()
            before349=rn249.calls
            fast349=fuse349.capture(d,s,h,pp,h349,torch_npu)
            delta349=rn249.calls-before349
            need(delta349==384 and fast349.calls349==128,'I349 layer calls')
            try:
                s.p4=fast349
                fp349=probe(s)
                need(probe(s)==fp349 and t.isfinite(s.p4.raw).all().item() and t.isfinite(s.dynamic.raw).all().item(),'unstable F')
            finally:
                s.p4=s.prefix241['T']
            s.prefix241['F']=fast349
            chk349['norm_calls']+=delta349
            chk349['rows'].append(dict(row=i,match=fp349==w,repeat=True,ns=monotonic_ns()-mark349))
            log['cross218']['private_match'].append(dict(row=i,match=True,same_as_ifa=w==standard))
            verify(r,*ss)
        need(single.calls=={(0,):5*2*128},'W B1 coverage')
        log['p4rows208']=[s.t208_info for s in ss]
        from retire239 import Cold
        cold=Cold(a,holders,d.arrays,memory)
        for owner,s in zip(holders,ss):
            owner._slot=s
            owner._engine.current=s
        del old,priv
        log['retire239']=cold.finish(holders,ss)
        import json
        (Path(__import__('os').environ['ASR_RUN_ROOT'])/'retire239.json').write_text(json.dumps(log['retire239']))
        verify(r,*ss)
        from cohort208 import Table,Rows324,Mapped,Pointer
        tab=Table(folder/'libself231.so',ss)
        rows=Rows324(folder/'rows324.so','F')
        a.synchronize()
        t0=monotonic_ns()
        from cohort208 import Normalized249
        dynamic={}
        for n in range(2,6):
            dynamic[n]=(Normalized249 if n in rows249 else Mapped)(ss,n,r,params,tab,rows)
            if n in rows249:dynamic[n].fuse249=rn249
        def capture(g):
            # Four and five join the same W attention and same EOS loop.
            # C235 widens FP16 projections only; FC2 and W stay untouched.
            if len(g.ids) not in widths:
                g.capture()
                return
            norm=ln206.direct(g.decoder,2,g.ss[0].stream)if len(g.ids)==2 and 2 not in rows249 else nullcontext()
            with norm,cube213.direct(g,bank):
                g.capture()
            need(g.cube_calls==640 and g.cube_bank is bank,'group bank')
        for w in dynamic.values():
            with fc.bind(w.decoder,len(w.ids)):capture(w)
            w.fc293=fc
        log['cols327']['calls']=bank.calls327.copy()
        need(bank.calls327=={3840:1792,5120:1792},'C327 branches')
        need(fc.captures==[1]*5+[2,3,4,5],'FC2 dispatch')
        log['fc293']['widths']=list(fc.captures)
        need(rn249.calls-extra279['norm_calls']-chk349['norm_calls']==384*((5 if 1 in rows249 else 0)+len(set(rows249)-{1})),'N249 dispatch count')
        log['fused249']['capture_calls']=rn249.calls-extra279['norm_calls']-chk349['norm_calls']
        extra279['total_norm_calls']=rn249.calls
        a.synchronize()
        joint={ids:Pointer(dynamic[len(ids)],ids) for ids in masks()}
        need(rows.calls=={j:128 for j in range(2,6)},'cross trace')
        log['mapped240']=dict(dynamic_s=(monotonic_ns()-t0)*1e-9,calls=rows.calls,
            libs=[hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in ('libself231.so','rows324.so')])
        from exact240 import Inactive
        idle=Inactive(t,ss,d)
        def reset():
            for j,s in enumerate(ss):
                h.fill_(.0625*(1+j))
                p4rows208.replay(s,h,prompts[langs[j%len(langs)]])
                for _ in range(j):s.dynamic.replay()
                s.done.zero_()
                s.input.fill_(prompts['en'][-1])
            a.synchronize()
        log['checks208']={}
        # Each row starts from its own P4. Skipping row 1 must leave its whole state untouched.
        for ids,group in joint.items():
            reset()
            inactive=[j for j in range(5)if j not in ids]
            idle.take(inactive)
            pos=[s.pos.item()for s in ss]
            group.replay()
            a.synchronize()
            idle.verify()
            need([s.pos.item()for s in ss]==[v+(j in ids)for j,v in enumerate(pos)],'misdirected position')
            need(group.stop.cpu().tolist()==[ss[j].done.item()for j in ids] and
                 all(group.post[m].argmax().item()==ss[j].input.item()for m,j in enumerate(ids)),'stop mapping')
            need(t.isfinite(group.raw).all().item(),'invalid joint logits')
            def signature():
                return d.digest(group.raw,group.post,group.stop,*[z for j in ids for z in d.arrays(ss[j],False)])
            actual=signature()
            reset()
            group.replay()
            a.synchronize()
            need(actual==signature(),'joint repeat')
            idle.verify()
            log['cross218']['joint'][''.join(map(str,ids))]=dict(repeated=True)
            log['checks208'][''.join(map(str,ids))]=actual
        verify(r,*ss)
        tab.verify()
        log['inactive240']=idle.finish()
        del idle
        a.synchronize()
        a.empty_cache()
        def pool(graph):
            z=graph.graph.pool()
            return tuple(z)if type(z)!=int else (z,)
        log['pools']=[pool(graph)for o in holders for graph in (o._slot.p4,o._slot.dynamic)]
        log['joint_pools']=[pool(x)for x in dynamic.values()]
        need(len(set(log['pools']+log['joint_pools']))==14,'decoder pool alias')
        extra=[pool(s.prefix241['O'])for s in ss]
        need(len(set(log['pools']+log['joint_pools']+extra))==19,'P241 pool collision')
        proof241['pools']=extra
        need(swap324.count==[1280,640],'P324 view count')
        log['p324']['calls']=swap324.count.copy()
        need(h349.count==h349.reads==640 and chk349['norm_calls']==1920,'I349 graph calls')
        chk349.update(pools=[pool(s.prefix241['F']) for s in ss],self_calls=h349.count,cross_calls=h349.reads)
        extra279['pools']=[pool(s.prefix241[k])for s in ss for k in extra279['keys']]
        need(len(set(log['pools']+log['joint_pools']+extra+extra279['pools']+chk349['pools']))==29,'P290 pool collision')
        log['pair_kernel']=log['mapped240']['libs'][0]
        log['pair_setup_ms']=(monotonic_ns()-started)/1e6
        log['pair_bytes']=sum(x.numel()*x.element_size() for group in r for kv in group for x in kv)
        log['pair_memory']=memory(a)
        assert log['pair_memory']['free']>4096
    from serve275 import Tally,StepTally
    relay=Relay(ss,joint)
    relay.steps,relay.records=StepTally(),Tally()
    for i,h in enumerate(holders):
        h._engine.link205=(relay,i)
    try:
        relay.start()
        log['relay_stream']=relay.stream
        yield
    finally:
        relay.close()
        import json
        root=Path(__import__('os').environ['ASR_RUN_ROOT'])
        (root/'relay205.json').write_text(json.dumps(dict(requests=relay.records.n,by_width=relay.steps.by_width)))
        verify(r,*ss)
