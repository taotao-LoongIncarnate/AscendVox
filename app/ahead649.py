"""Bound CPU-only feature preparation while all full-window workers are busy.

The admission lock protects the queue and credit decisions, never the feature transform.
All NPU operations stay on the original worker. No replay, labels or request history.
"""
from concurrent.futures import Future
from threading import BoundedSemaphore
from window561 import Window

class Preparation:
    def __init__(self,limit=2):
        self.capacity=BoundedSemaphore(limit)
        self.front=None
        self.enabled=False
        self.count=0

    def reserve(self,idle,promise,number,pcm):
        # Call on accepted requests only, with the same lock used for assignment.
        if not self.enabled or idle or not self.capacity.acquire(False):return None
        try:
            job=promise.ahead649=Job(self,number,pcm)
        except BaseException:
            self.capacity.release()
            raise
        self.count+=1
        return job

class Job(Future):
    def __init__(self,owner,seq,pcm):
        super().__init__()
        self.owner=owner
        self.seq=seq
        self.pcm=pcm
        self.consumed=False

    def run(self):
        try:
            fe=self.owner.front
            src=fe.orig
            with src.t.inference_mode():
                x=src.np.frombuffer(self.pcm,dtype='<i2').astype('float32')/32768
                data=fe([x],sampling_rate=16000,return_tensors='pt',padding='max_length',truncation=False)
                if data.input_features.device.type!='cpu':raise RuntimeError('expected CPU features')
            self.set_result(data)
        except BaseException as exc:
            self.set_exception(exc)

    def release(self):
        if self.consumed:raise RuntimeError('duplicate consumption')
        self.consumed=True
        self.owner.capacity.release()

    def finish(self):
        if not self.consumed:self.release()

class Front(Window):
    queued=None
    def bind(self,seq,pcm,job):
        if self.queued is not None or job.seq!=seq or job.pcm is not pcm or job.consumed:
            raise RuntimeError('feature handoff identity')
        self.queued=job

    def __call__(self,raw_speech,*,sampling_rate,return_tensors,padding,truncation):
        job=self.queued
        if job is None:return super().__call__(raw_speech,sampling_rate=sampling_rate,return_tensors=return_tensors,padding=padding,truncation=truncation)
        if (len(raw_speech)!=1 or raw_speech[0].size*2!=len(job.pcm) or
            (sampling_rate,return_tensors,padding,truncation)!=(16000,'pt','max_length',False)):
            raise RuntimeError('feature handoff shape')
        try:
            return job.result()
        finally:
            self.queued=None
            job.release()
