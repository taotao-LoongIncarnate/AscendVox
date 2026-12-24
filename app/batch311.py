"""Cold-only byte snapshots of inactive KV rows, with eight adjacent planes per comparison."""
from exact240 import Inactive as Serial,check
from time import monotonic_ns

class Inactive(Serial):
    group=8
    def _chunks(self,tensors):
        t=self.t
        chunks=[]
        for j in range(0,len(tensors),self.group):
            raw=tensors[j:j+self.group]
            check(all(x.dtype==t.float16 and x.is_contiguous() and x.numel()>0 for x in raw),'invalid KV plane')
            chunks.append([x.view(-1) for x in raw])
        check(len(chunks)>0,'no KV planes')
        return chunks
    def _copy(self,tensors,out=None):
        t=self.t
        ch=self._chunks(tensors)
        if out is None:
            return [t.cat(row) for row in ch]
        for parts,dst in zip(ch,out,strict=True):
            check(sum(x.numel()for x in parts)==dst.numel() and dst.dtype==t.float16,'cold snapshot shape')
            check(t.cat(parts,out=dst).data_ptr()==dst.data_ptr(),'snapshot output')
        return out
    def _equal(self,tensors,saved):
        t=self.t
        diff=[]
        for parts,orig in zip(self._chunks(tensors),saved,strict=True):
            now=t.cat(parts)
            check(now.shape==orig.shape and now.data_ptr()!=orig.data_ptr(),'invalid snapshot')
            diff.append(t.ne(now.view(t.int16),orig.view(t.int16)).any())
        return not t.stack(diff).any().item()
    def test(self):
        # Keep the full signed-zero and NaN payload probes, also drive the grouped path.
        super().test()
        t=self.t
        dev=self.slots[0].done.device
        x=t.arange(-32768,32768,dtype=t.int32).to(device=dev,dtype=t.int16)
        planes=[x.view(t.float16).clone()for _ in range(self.group+1)]
        saved=self._copy(planes)
        check(self._equal(planes,saved),'batch copy')
        planes[0].view(t.int16)[0]=0
        check(not self._equal(planes,saved),'lost negative zero')
        self._copy(planes,saved)
        check(self._equal(planes,saved),'batch overwrite')
        planes[-1].view(t.int16)[-1]=32766
        check(not self._equal(planes,saved),'lost NaN payload')
        self.report.update(planes_per_group=self.group,blocks=0,compared_bytes=0)
    def take(self,ids):
        start=monotonic_ns()
        check(len(ids)<=self.limit and len(set(ids))==len(ids),'inactive ids')
        self.ids=tuple(ids)
        self.ctrl=[]
        self.descriptors=[]
        for i,j in enumerate(self.ids):
            x=self.arrays(j)
            check(len(x)==128,'expected 32 self and 32 cross pairs')
            self.descriptors.append([(a.data_ptr(),a.shape) for a in x])
            count=sum(v.numel()*v.element_size()for v in x)
            if len(self.rows)==i:
                snapshots=self._copy(x)
                check(sum(v.numel()*v.element_size()for v in snapshots)==count,'snapshot size')
                self.rows.append(snapshots)
                self.report['allocated']+=count
            else:
                self._copy(x,self.rows[i])
            self.ctrl.append(self.control(j))
            self.report['bytes']+=count
            self.report['rows']+=1
        self.report['sum_ns']+=monotonic_ns()-start
    def verify(self):
        start=monotonic_ns()
        for i,j in enumerate(self.ids):
            check(self.ctrl[i]==self.control(j),'inactive controls')
            x=self.arrays(j)
            check([(a.data_ptr(),a.shape) for a in x]==self.descriptors[i],'plane address or shape changed')
            check(self._equal(x,self.rows[i]),'inactive KV bytes')
            self.report['compares']+=1
            self.report['blocks']+=len(self.rows[i])
            self.report['compared_bytes']+=sum(b.numel()*b.element_size() for b in self.rows[i])
        self.report['positions']+=1
        self.report['sum_ns']+=monotonic_ns()-start
