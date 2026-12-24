"""Expose committed choices from existing host reads. Only the HTTP owner decodes them."""
def attach(task,slot):
    task.notice=feed=getattr(slot.engine,'notice309',None)
    if feed is not None:
        feed.tok=slot.engine.tok

def start(task,slot):
    attach(task,slot)
    if task.notice is not None:
        if task.n!=1:raise RuntimeError('first output was not observed')
        task.notice.offer(int(slot.input.item()))

def active(tasks):
    return any(q.notice is not None and q.notice.active for q in tasks)

def push(tasks,picks,eos):
    flags=[]
    for q,k in zip(tasks,picks,strict=True):
        stopped=k==eos
        flags.append(stopped)
        if not stopped and q.notice is not None:q.notice.offer(k)
    return flags

def read_mixed(new,old,picks,eos):
    # All fresh P4 positions precede the ordinary incrementals in the mixed graph.
    if active(old) or active(new):
        if any(push(new,picks[:len(new)],eos)):raise RuntimeError('unexpected prompt EOS')
        return push(old,picks[len(new):],eos)
    return [x==eos for x in picks[len(new):]]

def read_old(tasks,group,slots):
    if not active(tasks):
        return group.stop.cpu().tolist() if group is not None else [bool(slots[tasks[0].i].done.item())]
    s=slots[tasks[0].i]
    picks=group.g.live309.cpu().tolist() if group is not None else [int(s.input.item())]
    return push(tasks,picks,s.engine.eos)
