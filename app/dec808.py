"""D808. Move full-B200 PCM I/O and checksums off the Rank19 dispatch thread.
One private CPU worker, one owner, one following job at most. No device imports.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from inspect import getsource
from textwrap import dedent
from threading import get_ident
from time import perf_counter_ns as ns
from types import MethodType

PROCESS_SHA = '11e780eca43560899c9a2b37fa581345ff971492ca25d0e047c942c6fc9acb8d'


def _read(loader, rows, job):
    start = ns()
    result = loader(rows, job)
    return result, ns()-start


def _hash(pcm):
    start = ns()
    values = tuple(sha256(buf).hexdigest() for buf in pcm)
    return values, ns()-start


class _Ticket:
    """Workers receive immutable current bytes or the original read-only WAV plan."""
    def __init__(self, cpu, current, loader, rows, next_job):
        self.pcm = tuple(x.pcm for x in current)
        if len(self.pcm) != 200 or any(type(x) is not bytes for x in self.pcm):
            raise RuntimeError('D808 full immutable batch required')
        self.load = cpu.submit(_read, loader, rows, next_job) if next_job is not None else None
        self.job = cpu.submit(_hash, self.pcm)
        self.note = dict(pcm_bytes=sum(map(len, self.pcm)), rows=len(self.pcm),
                         read_ns=0, read_wait_ns=0, ahead_read=bool(self.load))

    def following(self):
        if self.load is None:
            return None
        start = ns()
        data, elapsed = self.load.result()
        self.note.update(read_ns=elapsed, read_wait_ns=ns()-start)
        self.load = None
        return data

    def finish(self, current, notes):
        start = ns()
        values, elapsed = self.job.result()
        self.note.update(hash_ns=elapsed, hash_wait_ns=ns()-start)
        if len(values) != len(current) or any(r.pcm is not buf for r,buf in zip(current,self.pcm,strict=True)):
            raise RuntimeError('D808 PCM changed before publication')
        notes.append(self.note)
        return values


def _compile(fn):
    # Only this exact, pre-reviewed function can be adapted. No request data in the source.
    source = getsource(fn).rstrip()
    if sha256(source.encode()).hexdigest() != PROCESS_SHA:
        raise RuntimeError('D808 requires the original addon752 Resident._process')
    edits = [
        ('def _process(self,rows,jobs,keys,ahead):',
         'def _process(self,rows,jobs,keys,ahead,cpu808,notes808):'),
        ('                outputs=[]',
         '                outputs=[]\n                ticket808=_Ticket808(cpu808,current,load_items,rows,jobs[i+1] if j.lead else None)'),
        ('following=load_items(rows,jobs[i+1]) if j.lead else None',
         'following=ticket808.following()'),
        ('                for ix,(item,pred) in enumerate(zip(current,results,strict=True)):',
         '                hashes808=ticket808.finish(current,notes808)\n                del ticket808\n                for ix,(item,pred) in enumerate(zip(current,results,strict=True)):'),
        ('audio_sha256=hashlib.sha256(item.pcm).hexdigest()', 'audio_sha256=hashes808[ix]'),
    ]
    for old,new in edits:
        if source.count(old) != 1:
            raise RuntimeError('D808 unexpected control point')
        source = source.replace(old,new)
    namespace = dict(fn.__globals__, _Ticket808=_Ticket)
    exec(compile(dedent(source), '<D808 pinned Resident._process>', 'exec'), namespace)
    return namespace['_process']


class Control:
    """Install after importing batch752, before b.run. Change arms between orders only."""
    def __init__(self, b):
        self.b = b
        self.owner = get_ident()
        self.base = b.boot39.Resident._process
        self.modified = _compile(self.base)
        self.original = b.infer
        self.enabled = False
        self.busy = False
        self.records = []

    def _idle(self):
        if get_ident() != self.owner or self.busy:
            raise RuntimeError('D808 switch outside idle owner')

    def enable(self, enabled=True):
        self._idle()
        if type(enabled) is not bool:
            raise TypeError('bool required')
        self.enabled = enabled
        return self

    def disable(self):
        return self.enable(False)

    @contextmanager
    def scope(self, model):
        self._idle()
        if model.busy or model.failed or model.thread != self.owner:
            raise RuntimeError('D808 invalid resident state')
        if '_process' in vars(model) or type(model)._process is not self.base:
            raise RuntimeError('D808 incompatible resident override')
        self.busy = True
        note = dict(enabled=self.enabled, groups=[], complete=False)
        self.records.append(note)
        try:
            if not self.enabled:
                yield note
            else:
                def process(this, rows, jobs, keys, ahead):
                    # Both worker startup and drain are inside the parent's order clock.
                    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='pcm808') as pool:
                        yield from self.modified(this,rows,jobs,keys,ahead,pool,note['groups'])
                model._process = MethodType(process, model)
                try:
                    yield note
                finally:
                    del model._process
            note['complete'] = True
        finally:
            self.busy = False

    def infer(self, model, *args, **kwargs):
        with self.scope(model):
            return self.original(model, *args, **kwargs)

    def close(self):
        self._idle()
        if self.b.infer is not self.hook:
            raise RuntimeError('D808 close before wrapping infer or unwind outer wrapper first')
        self.b.infer = self.original
        del self.b._d808


def bind(b):
    """Return an initially disabled control. Never touch global decoder classes or torch."""
    if hasattr(b,'_d808'):
        raise RuntimeError('D808 already bound')
    ctl = Control(b)
    ctl.hook = ctl.infer
    b._d808 = ctl
    b.infer = ctl.hook
    return ctl


@contextmanager
def scope(model, batch, enabled=True):
    """For fast807's per-order plugin, without an extra wrapper around batch.infer."""
    if type(enabled) is not bool:
        raise TypeError('bool required')
    if not enabled:
        yield lambda: dict(enabled=False)
        return
    ctl = Control(batch).enable()
    with ctl.scope(model) as note:
        yield lambda: note
