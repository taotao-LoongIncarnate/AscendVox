"""Build five contiguous cache rows and ordinary one-row graph fallbacks, then test partial reuse."""
from pathlib import Path
from contextlib import contextmanager
from time import monotonic_ns
from join389 import Relay

from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
@contextmanager
def setup(holders,cfg,log,*,batch=False):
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
        h=t.zeros((1,TILE.rows,TILE.hidden),device=holders[0]._engine.device,dtype=t.half)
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
        import fuse349,hashlib
        lib349=folder.parent/'libcausal349.so'
        h349=fuse349.Head(t,torch_npu,lib349)
        chk349=log['p349']=dict(lib=hashlib.sha256(lib349.read_bytes()).hexdigest(),rows=[],norm_calls=0)
        cold451=log['cold451']=dict(only='F',prefix=5,ordinary=9,rows=[])
        begin241=monotonic_ns()
        kv241=attach241.prepare(ss[0],folder/'libp4kv241.so','b041ba850bfbe8330e869f1ffebfdf255a03067ace46d47be2d0bfdad57ee83e')
        proof241=log['p241']=dict(binary='b041ba850bfbe8330e869f1ffebfdf255a03067ace46d47be2d0bfdad57ee83e',bytes=kv241.bytes,pack_ns=monotonic_ns()-begin241,rows=[])
        from rows_op225 import Rows225
        single=Rows225(folder/'rows225.so')
        import os as _env487
        if _env487.environ['ASR_PIPELINE']=='buffered':
            from capture419 import Capture419
            bind394=Capture419(folder/'libmove419.so',bank,fc,'T')
            log['queue419']=bind394.log
        else:
            from capture394b3 import Capture394
            bind394=Capture394(folder/'libbypass394.so',bank,fc)
            log['bypass394']=bind394.log
        log['cross218']={'private_match':[], 'joint':{}}
        prompts=PLAN[cfg['model']]['prompts']
        langs=tuple(x for x in ('en','pcm','ha','yo','ig')if x in prompts)
        langs=langs+tuple(sorted(set(prompts)-set(langs)))
        need(langs and all(len(v)==4 for v in prompts.values()),'prompt profile')
        for i,s in enumerate(ss):
            h.copy_(((t.arange(h.numel(),dtype=t.int32)%257-128).float()/(256+i*16)).half().view(h.shape))
            pp=[prompts.get('ha' if i else 'en',prompts[langs[i%len(langs)]])]
            old=holders[0]._slot
            d.plant(s,h,pp)
            s.sealed=True
            need(s.engine.current is (old if i==0 else None) and old.engine.current is old and
                 holders[i]._slot is s.engine.current,'owner before promotion')
            cold_at=monotonic_ns()
            p4rows208.bind451(d,s,h,pp,r,ss,i,prompts,source=old)
            s.source451=kv241
            s.prefix241={}
            start=rn249.calls
            p4=fuse349.capture(d,s,h,pp,h349,torch_npu,prepared=(bank,rn249,fc))
            s.p4=s.prefix241['F']=p4
            norms=rn249.calls-start
            need(norms==384 and p4.calls349==128,'F layer calls')
            chk349['norm_calls']+=norms
            p4rows208.replay(s,h,pp[0])
            proof241['rows'].append(dict(row=i,used_by='F',cold_ns=monotonic_ns()-cold_at))
            route=Cross(s.decoder,single.single)
            with bind394.select(single,1),route.select(True),single_scope(s.decoder,rn249),fc.bind(s.decoder,1):
                s.dynamic=cube213.row_graph(s,Row(original,params,r,i,s),bank)
            s.dynamic.fuse249=rn249
            s.dynamic.fc293=fc
            need(route.calls==[PROMPT]*TILE.dec_depth,'physical W invocation')
            def replay451():
                z=p4rows208.probe(d,s,h,pp[0])
                x=d.digest(z,s.p4.raw,s.pos,s.done,s.input,s.tokens[3],*d.arrays(s,False),*d.arrays(s,True))
                s.dynamic.replay()
                return x,d.digest(s.dynamic.raw,s.dynamic.post,s.done,s.pos,s.input,*d.arrays(s,False))
            first=replay451()
            need(replay451()==first and t.isfinite(s.dynamic.raw).all().item() and t.isfinite(s.p4.raw).all().item(),'unstable F')
            elapsed=monotonic_ns()-cold_at
            chk349['rows'].append(dict(row=i,fingerprint451=first,repeat=True,ns=elapsed))
            cold451['rows'].append(dict(row=i,repeat=True,ns=elapsed))
            verify(r,*ss)
        need(single.calls=={(0,):5*128},'W B1 coverage')
        log['p4rows208']=[s.t208_info for s in ss]
        from retire239 import Cold
        cold=Cold(a,holders[:1],d.arrays,memory)
        need(all(x.untyped_storage().data_ptr() not in cold.addrs for z in ss for x in cold.tensors(z)),'private storage')
        log['private308'].update(row_probes=len(cold451['rows']))
        need(log['private308']['row_probes']==5,'private cold coverage')
        for owner,s in zip(holders,ss):
            owner._slot=s
            owner._engine.current=s
        del old
        log['retire239']=cold.finish(holders[:1],ss[:1])
        need(log['retire239']['slots_released']==[True] and log['retire239']['views_released']==128,
             'private cache retention')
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
            with bind394.select(rows,len(w.ids)),fc.bind(w.decoder,len(w.ids)):capture(w)
            w.fc293=fc
        log['cols327']['calls']=bank.calls327.copy()
        need(bank.calls327=={3840:1792,5120:1792},'C327 branches')
        need(fc.captures==[1]*5+[2,3,4,5],'FC2 dispatch')
        log['fc293']['widths']=list(fc.captures)
        need(rn249.calls-chk349['norm_calls']==384*((5 if 1 in rows249 else 0)+len(set(rows249)-{1})),'N249 dispatch count')
        log['fused249']['capture_calls']=rn249.calls-chk349['norm_calls']
        cold451['total_norm_calls']=rn249.calls
        a.synchronize()
        joint={ids:Pointer(dynamic[len(ids)],ids) for ids in masks()}
        need(rows.calls=={j:128 for j in range(2,6)},'cross trace')
        log['mapped240']=dict(dynamic_s=(monotonic_ns()-t0)*1e-9,calls=rows.calls,
            libs=[hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in ('libself231.so','rows324.so')])
        if batch:
            from batch311 import Inactive
            log['batch311']=True
        else:
            from exact240 import Inactive
        idle=Inactive(t,ss,d)
        for s in ss:s.p4=s.prefix241['F']
        def reset():
            for j,s in enumerate(ss):
                h.fill_(.0625*(1+j))
                p4rows208.replay(s,h,prompts[langs[j%len(langs)]])
                for _ in range(j):s.dynamic.replay()
                s.done.zero_()
                s.input.fill_(prompts.get('en',prompts[langs[0]])[-1])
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
        need(h349.count==h349.reads==640 and chk349['norm_calls']==1920,'I349 graph calls')
        chk349.update(pools=[pool(s.prefix241['F']) for s in ss],self_calls=h349.count,cross_calls=h349.reads)
        need(chk349['pools']==log['pools'][::2],'prefix pool identity')
        log['pair_kernel']=log['mapped240']['libs'][0]
        log['pair_setup_ms']=(monotonic_ns()-started)/1e6
        log['pair_bytes']=sum(x.numel()*x.element_size() for group in r for kv in group for x in kv)
        log['pair_memory']=memory(a)
        assert log['pair_memory']['free']>4096
    from serve275 import Tally,StepTally
    from profile616 import active
    if active():
        from ready616 import Relay as ReadyRelay
        relay=ReadyRelay(ss,joint)
    else:
        relay=Relay(ss,joint)
    import launch389
    with t.inference_mode():
        launch389.install(relay,ss,folder.parent,log)
        import stream762
        stream762.setup(relay.family389,folder.parent,log)
        if active():
            from pair440 import Twins
            relay.twins440=Twins(ss,relay,folder.parent/'libmixed440.so',(1,2,3))
            log['twin440']=relay.twins440.stats
            log['joins616']={'single':'O','twins':'J','solo':'T',
                'libs':{k:hashlib.sha256((folder.parent/k).read_bytes()).hexdigest() for k in
                    ('libmixed382.so','libmixed440.so','obj499/libmix499.so','obj502/libmix502.so')}}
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
        (root/'hist400.json').write_text(json.dumps(relay.steps.snapshot()))
        summary616=dict(relay.events389.snapshot(),pending=list(relay.family389.pending))
        if active():
            summary616['ready616']=info=relay.report616.snapshot()
            need(info['single']+2*info['twins']==summary616['joined'],'mixed prompt accounting')
        (root/'join389.json').write_text(json.dumps(summary616))
        (root/'relay205.json').write_text(json.dumps(dict(requests=relay.records.n,by_width=relay.steps.by_width)))
        verify(r,*ss)
