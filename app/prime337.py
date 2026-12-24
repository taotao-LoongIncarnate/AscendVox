"""Optional one-shot synthetic request on each selected worker before accepting traffic."""
from concurrent.futures import Future
from time import monotonic_ns as now
from hashlib import sha256
from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
class Prime(Future):
    def __init__(self,i):
        super().__init__()
        self.i=i
    def execute(self,i,backend):
        try:
            if self.i!=i:raise RuntimeError('worker mismatch')
            x=backend._engine
            x.join205=x.early214=True
            x.ticket205=-1-i
            samples=bytes(32000)
            start=now()
            langs=x.snapshot.get('model')
            import model_runtime
            language='en'
            if model_runtime.is_registered(langs):
                languages=model_runtime.get(langs).plan['languages']
                language='en' if 'en' in languages else languages[0]
            out=backend.transcribe(samples,language)
            end=now()
            marks=[start,*x.host_stages184,end]
            if marks!=sorted(marks):raise RuntimeError('worker warm clock')
            self.set_result(dict(slot=i,marks=marks,pcm_sha256=sha256(samples).hexdigest(),
                                 eos=out['eos'],tokens=len(out['tokens'])))
        except BaseException as err:
            self.set_exception(err)
            raise
def prime(broker,count):
    jobs=[Prime(i) for i in range(count)]
    start=now()
    for job in jobs:broker.slots[job.i].put(job)
    rows=[job.result(timeout=90) for job in jobs]
    return dict(begin=start,end=now(),rows=rows)
