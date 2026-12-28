"""Request-free synthetic probes. No dataset reader, scoring, training or EOS control."""
from types import SimpleNamespace as NS
from lock39 import check, sha, CROSS, PCM_LIMIT, WIDTHS
from cal39 import restore_fc1, inject_gain, ENC, GAIN
from resident37 import select, validate_engine

def waves(size, np):
    # One batch has two repeats of every length per B10, different integer carrier and language.
    # Keep the original boundary, and one sample on its inner side. No captured user waveforms.
    maximum = PCM_LIMIT[size]
    lengths = (8001, 16000, 24013, 32000, 48007, 64001, 80000, 96019, maximum-1, maximum)
    out=[]
    for i,n in enumerate(lengths):
        x=np.arange(n,dtype=np.int64)
        tone=(((x*(i+7)+x//113)%127)-63)*96
        pcm=(tone*((x//1600)%4!=0)).astype('<i2').tobytes()
        out.append((pcm,sha(pcm)))
    return [NS(lang=('en','pcm','ha','ig','yo')[j%5],pcm=out[j%10][0],duration=lengths[j%10]/16000,
               audio_sha256=out[j%10][1],id='probe-%s-%s'%(size,j)) for j in range(200)]

def parity(engine, decoder, examples):
    """Run the parent's exact comparison on eight synthetic examples before fitting any bank."""
    check(engine.args.manifest is None and engine.args.ids==[] and engine.args.decoder_check==8,
          'request isolation')
    old=decoder.read_items
    def read(manifest, only_ids):
        check(manifest is None and only_ids==[], 'no development or request reader')
        return examples[:8]
    decoder.read_items=read
    try:
        status=decoder.parity(engine,engine.args)
    finally:
        decoder.read_items=old
    print('R39 parity',status['checked'],status['matched'],status.get('rows',[]),flush=True)
    check(status['checked']==status['matched']==len(status['rows'])==8 and
          all(x['exact'] and x['prompt_equal'] and x['baseline_eos'] and x['candidate_eos']
              for x in status['rows']) and any(x['replays']>0 for x in status['shapes']), 'B8 parity or EOS')
    engine.current=None
    engine.slots.clear()
    trim(engine)

def trim(e):
    import gc
    e.sync()
    gc.collect()
    e.acc.empty_cache()

def dma(root, bucket, call):
    """A transfer probe independent of the number of EOS events in a synthetic batch."""
    m=root._move8
    t=root.t
    check(root.b==200 and m.cap==112 and m.frames in CROSS.values() and
          root.addresses()==m.ptrs and len(m.bank)==128 and
          m.handle==t.npu.current_stream().npu_stream,'DMA ownership')
    take, mask=bucket.masks(200,184,[199],[0])
    # Protect the destination row until comparison, then restore in stream order.
    cells=[plane[0,:,:7 if k<64 else m.frames] for k,plane in enumerate(m.bank)]
    saved=[x.clone() for x in cells]
    try:
        rc=call(m.handle,m.table.data_ptr(),m.index.data_ptr(),200,184,1,7,m.frames,112,*mask)
        check(rc==0 and m.index[:184].cpu().tolist()==take, 'DMA row map')
        for k,x in enumerate(cells):
            y=m.bank[k][199,:,:x.size(1)]
            check(t.equal(x.view(t.int16),y.view(t.int16)), 'DMA plane '+str(k))
    finally:
        for x,old in zip(cells,saved,strict=True):
            x.copy_(old)
        m.stream.synchronize()

def audit(eng, ops, bank):
    schedule=(672,672,1056,1056,1500)
    check(tuple(ops.PLAN14)==schedule,'audit geometry')
    rows=[row for k in schedule for row in bank[k]]
    choose=lambda size: select(eng,ops,size)
    f=ops.Front17(eng,10,eng.acc.current_stream())
    checks=f.audit(rows,schedule)
    for n in CROSS:
        z=checks[n]
        check(z['chosen']=='stream' and z['stream_mismatch']==0 and z['rows']==schedule.count(n)*200
              and z['batches']==schedule.count(n)*20, 'stream equivalence')
    group=ops.Group18(eng,schedule,True)
    group.audit(eng,rows,choose,schedule)
    for n in CROSS:
        z=group.checks[n]
        check(z['encoder_equal'] and z['qkv_equal']==[[True]*3]*32 and group.valid[n]==[True]*32,
              'grouped QKV equivalence')
    eng.front17=f
    eng.sync()

def warm(e, modules, cal):
    ops=modules.ops
    check(e._encoder_opt.cfg==ENC and not e.original and not e.slots, 'cold startup expected')
    check(tuple(e.args.buckets)==WIDTHS and (ops.ET,ops.NG,ops.MAP16)==(10,20,CROSS),'widths')
    bank={n:waves(n,e.np) for n in CROSS}
    parity(e,modules.decoder,bank[1500])
    with e.torch.inference_mode():
        restore_fc1(e,modules.enc,cal)
        with inject_gain(e,modules.prefill,cal):
            for k in (1500,1056,672):
                select(e,ops,k)
                tokens=ops.warm_pair(e,bank[k])
                check(len(tokens)==200 and all(end for _,end in tokens),'warm EOS')
                root=next(x for x in e.slots.values() if x.b==200 and x.stats['frames']==CROSS[k])
                check(root.stats['shared10']['sha256']==GAIN and root.shared10 is e._full200.shared10,
                      'shared gain owner')
                dma(root,modules.bucket,modules.transfer)
                print('R39 warm',k,'root checks',root.stats['prefill_checks'],'DMA planes',len(root._move8.bank),flush=True)
                select(e,ops,False)
                trim(e)
        del e._switch200
        singleton,stats=e.infer(bank[1500][:1])
        check(len(singleton)==1 and singleton[0]['eos'] and stats['encoder_window_s']==30,'singleton EOS')
        select(e,ops,False)
        trim(e)
        check(len(e.slots)==4 and all(x.stats['prefill_checks']==133 and x.stats['prefill_calls']==1 and
              x.stats['prefix_replays']==1 and x.stats['replays']>0 for x in e.slots.values()),'four-root replays')
        audit(e,ops,bank)
        e.retry_rows=[]
        e.lengths=[]
        validate_engine(e,ops,modules.rank)
    return dict(synthetic=True,parity=8,dma_planes_per_root=128,checks_per_root=133,
                graphs=[[x.b,x.stats['frames']] for x in e.slots.values()],children=list(WIDTHS))
