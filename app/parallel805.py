"""One independent direct feeder. The original owner retains exclusive access to Rank19."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic_ns as clock

def run805(note,rank,direct):
    def send():
        note['direct_start_ns']=clock()
        try:return direct()
        finally:note['direct_done_ns']=clock()
    def issue():
        note['rank_start_ns']=clock()
        try:rank()
        finally:note['rank_done_ns']=clock()
    note['parallel']=bool(note['fast'] and note['direct'] and note['arm']=='P')
    if not note['parallel']:
        if note['fast']:issue()
        return send()
    # The extra thread calls the existing blocking feeder. The same five
    # workers still own all direct streams and decoder slots.
    with ThreadPoolExecutor(1,thread_name_prefix='offline_direct') as feeder:
        pending=feeder.submit(send)
        issue()
        trace=pending.result()
    note['concurrent_wall_s']=max(0,min(note['direct_done_ns'],note['rank_done_ns'])-
        max(note['direct_start_ns'],note['rank_start_ns']))*1e-9
    return trace

def all805(b,engine,manifest,out,idx,start_ns,notes):
    """Original all-rank control. Retain B10 blocks, compaction and B1 retry."""
    order=b.arrange
    def by_duration(tasks,by_language=True):return order(tasks,False)
    begin=clock()
    try:
        b.arrange=by_duration
        result=b.infer(engine,manifest,'trim',out,idx,start_ns)
    finally:b.arrange=order
    end=clock()
    q=engine.eng._encoder_opt.quant10
    assert not q.stats['calls'] and not q.layers
    notes.append(dict(arm='F',mode='rank19_trim',fast=result['count'],direct=0,
        rank_start_ns=begin,rank_done_ns=end,begin_ns=begin,end_ns=end,
        parallel=False,schedule=result['schedule'],batch_s=result['elapsed_s'],
        free=engine.eng.acc.mem_get_info()[0]))
    return result
