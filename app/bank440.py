"""Optional single/dual/triple-row capture injection. Keep I208 state, attention and FC2."""
from contextlib import contextmanager
from types import FunctionType,SimpleNamespace
from pathlib import Path
import torch as t
import _body174 as d
from stripe208 import Bank,check,native,WIDTH,bind

class Five(Bank):
    def apply(self,i,j,x):
        if x.shape==(1,1,1280):return super().apply(i,j,x)
        w,b=self.weights[i][j]
        m,n=x.shape[0],WIDTH[j]
        check(m in (8,9,10,11) and x.shape==(m,1,1280)and j<5 and w.shape[1]*16==1280 and
              x.dtype==t.half and x.device==w.device==b.device and native(self.fmt,x),'projection rows')
        y=x.new_empty((m,1,n))
        check(native(self.fmt,y)and not y.storage_offset() and y.data_ptr()!=x.data_ptr(),'destination')
        check(not self.kernel(self.acc.current_stream().npu_stream,x.data_ptr(),w.data_ptr(),b.data_ptr(),
                              None,y.data_ptr(),m,1280,n,0),'cube19 dispatch')
        return y
