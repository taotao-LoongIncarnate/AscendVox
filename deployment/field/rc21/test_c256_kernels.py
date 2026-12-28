"""Run the generated C256 indexing and vector code with CPU scalar intrinsics.

Pass a configured application copy to run these tests. Only pinned sources
are compiled. g++ with _Float16 support and NumPy are required.
"""
import argparse
import ctypes as c
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from c256_pins import PINS


def build(app,work):
    def checked(path):
        data = (app/path).read_bytes()
        if hashlib.sha256(data).hexdigest()!=PINS[path][1]:
            raise ValueError("unreviewed C256 kernel: "+path)
        return data.decode()

    # Preserve all wrappers and block counts. Only adapt the launch syntax
    # and the device header. Unchanged self-attention is outside this test.
    sa = checked("live812/c288/engine/b2_round2/v11/sa.asc")
    sa = sa[:sa.index('extern "C" __global__')] + sa[sa.index("// Fixed [B,20,1,64]"):sa.index("#undef VB")]
    texts = [checked(f"live812/attn{k}.asc") for k in (778,802)]+[sa]
    code = "\n".join(texts).replace('#include "kernel_operator.h"','#include "c256_scalar.hpp"')
    code,n = re.subn(r"(\w+)<<<(\w+),nullptr,(?:st|stream)>>>\(",r"scalar_launch(\2,\1,",code)
    if n!=12 or "<<<" in code:
        raise ValueError("unexpected C256 kernel launches")
    path = work/"kernels.cc"
    path.write_text(code)
    so = work/"kernels.so"
    subprocess.run(["g++","-std=c++17","-O2","-fno-strict-aliasing","-shared","-fPIC","-pthread",
                    "-I",str(HERE),str(path),"-o",str(so)],check=True,timeout=90)
    return c.CDLL(str(so))


def entry(lib,name,pointers,ints):
    fn = getattr(lib,name)
    fn.argtypes = [c.c_void_p]*pointers+[c.c_int]*ints
    fn.restype = c.c_int
    return fn

APP = None
HEADS = (0,19)


def pointer(x):
    if not x.flags.c_contiguous:
        raise ValueError("test tensor must be contiguous")
    return x.ctypes.data


def reference(q,k,v,bias):
    # Explicit FP32 scores. The transformed source under test uses vector
    # reductions, FP16 MIX probabilities and the actual split PSE table.
    logits = np.einsum("...ik,...jk->...ij",q.astype("f"),k.astype("f"))*.125 + bias.astype("f")
    prob = np.exp(logits-logits.max(axis=-1,keepdims=True))
    return np.einsum("...ij,...jk->...ik",prob/prob.sum(axis=-1,keepdims=True),v.astype("f"))


def log_mass():
    w = np.ones(256,dtype="f")
    w[206:-6] = np.linspace(.5,58,44)
    w[206:-6] *= 1288/w[206:-6].sum()
    return np.log(w).astype("e")


class ScalarKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if APP is None:
            raise unittest.SkipTest("pass a configured C256 app")
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.lib = build(APP,Path(work.name))

    def check_numeric(self,name,actual,expected):
        error = actual.astype("f")-expected
        peak = np.abs(error).max()
        rms = np.sqrt((error**2).sum()/(expected**2).sum())
        self.assertLess(peak,.04,name)
        self.assertLess(rms,.01,name)
        print(f"{name} max_abs={peak:.6g} relative_rms={rms:.6g}",flush=True)

    def mix(self,unit,mode,b,folded):
        # The dense and segmented layouts use the same ordered keys.
        # Include a different PSE on each physical sample and both halves.
        rng = np.random.default_rng(778)
        q,k,v = [rng.standard_normal((b,256,20,64),dtype="f").astype("e")*.5 for _ in range(3)]
        bias = np.tile(log_mass()*8,(b,2,1))
        if folded:
            for sample in range(b):
                for part in range(2):
                    row = bias[sample,part]
                    row[:]=-np.inf
                    ids = slice(part*128,(part+1)*128)
                    row[ids]=np.roll(log_mass()[128:]*8,31*sample+part*57)
        out = np.full_like(q,np.nan)
        size = 20*3*128*256
        rings = [np.full(size+512,-17,dtype="e") for _ in range(2)]
        args = [1,*map(pointer,(q,k,v,bias,rings[0][256:-256],rings[1][256:-256],out))]
        op = entry(self.lib,"launch"+unit+"_256",8,3)
        self.assertEqual(op(*args,b,288,mode),1)
        self.assertEqual(op(*args,b,256,9),2)
        self.assertEqual(op(*args,b,256,mode),0)
        for buf in rings:
            self.assertTrue((buf[:256]==-17).all() and (buf[-256:]==-17).all())
        self.assertTrue(np.isnan(out[:,:,1:-1,:]).all())
        def select(x):
            return np.take(x,HEADS,axis=2).transpose(0,2,1,3)
        shift = np.repeat(bias,128,axis=1)[:,None,:,:]*.125
        wanted = reference(select(q),select(k),select(v),shift)
        actual = select(out)
        self.check_numeric(f"MIX{unit} mode={mode} b={b} pair={folded}",actual,wanted)
        return actual

    def test_mix(self):
        dense = self.mix("778",3,6,False)
        unmasked = self.mix("802",3,6,False)
        np.testing.assert_array_equal(dense,unmasked)
        self.mix("802",3,16,True)
        # Check the two-page and alternate column splits too. The N and K
        # diagnostics never implement full independent attention.
        for mode in (0,4,5,6,7):
            self.mix("778",mode,2,False)

    def test_generated_probe_all_heads(self):
        def load(name):
            data = (APP/name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),PINS[name][1])
            space = {"__name__":"_scalar_c256_test"}
            exec(compile(data,name,"exec"),space)
            return NS(**space)
        class Tensor(np.ndarray):
            def to(self,device):return self
            def cpu(self):return self
            def numpy(self):return np.asarray(self)
            def clone(self):return self.copy()
            def copy_(self,x):self[:]=x

        class Op:
            def __init__(self,name,bias):
                self.bias = bias
                self.call = entry(lib,name,8,3)
            def __call__(self,q,k,v):
                ring = [np.empty(20*3*128*256,dtype="e") for _ in range(2)]
                out = np.full_like(q,np.nan)
                rc = self.call(1,*map(pointer,(q,k,v,self.bias,*ring,out)),6,256,3)
                if rc:raise ValueError(rc)
                return out
        class Native:
            def __init__(self,bias):self.bias=bias
            def __call__(self,q,k,v):
                def heads(x):return x.reshape(6,256,20,64).transpose(0,2,1,3)
                rows = [0,63,64,127,128,191,192,255]
                out = np.full_like(q,np.nan)
                dense = reference(heads(q)[:,:,rows],heads(k),heads(v),self.bias*.125)
                out[:,rows] = dense.transpose(0,2,1,3).reshape(6,8,1280)
                return out
        lib = self.lib
        def cross(q,k,v,bias):
            out = np.empty_like(q)
            rc = entry(lib,"xca256_launch",6,1)(1,*map(pointer,(q,k,v,bias,out)),6)
            if rc:raise ValueError(rc)
            return out
        transport = load("live812/transport812.py")
        layout = load("live812/fold802.py").Layout
        positions = np.r_[0:206,np.linspace(208,1490,44,dtype=int),1494:1500]
        mass = np.broadcast_to(log_mass(),(1,20,1,256)).copy().view(Tensor)
        bias = np.tile(mass*8,(6,1,1,1)).view(Tensor)
        engine = NS(torch=NS(from_numpy=lambda x:x.view(Tensor)),device="cpu",sync=lambda:None,_mass9=mass)
        saved = np.full((6,2,256),-32,dtype="e")
        packed = Op("launch802_256",saved.copy().view(Tensor))
        front = NS(enc=NS(mass8={6:Native(bias)}),ctrl=NS(keep778={6:Op("launch778_256",bias)}),
                   key=lambda b:b,fold802=NS(ops={6:packed},layout=layout(bias[0,0,0],positions)))
        self.lib.test_full_heads(1)
        try:
            with patch.dict(sys.modules,{"sawrapper":NS(xca256=cross)}):
                proof = transport.c256_probe(engine,front)
        finally:
            self.lib.test_full_heads(0)
        self.assertEqual(set(proof),{"fa","d778P256","d802P256","xca256"})
        np.testing.assert_array_equal(packed.bias,saved)
        print("CPU startup reference",proof,flush=True)

    def test_xca(self):
        rng = np.random.default_rng(256)
        op = entry(self.lib,"xca256_launch",6,1)
        prior = log_mass().astype("f")
        for b in (1,3,16):
            q,k,v = [rng.standard_normal((b,20,n,64),dtype="f").astype("e")*.5 for n in (1,256,256)]
            out = np.full_like(q,np.nan)
            args = [1,*map(pointer,(q,k,v,prior,out))]
            self.assertEqual(op(*args,17),1)
            self.assertEqual(op(*args,b),0)
            self.check_numeric(f"XCA b={b}",out,reference(q,k,v,prior))

    def test_dma(self):
        op = entry(self.lib,"movek9_256_launch",3,7)
        table = np.zeros(162,dtype=np.uint64)
        take = np.empty(16,dtype=np.int64)
        control = np.arange(36,dtype=np.int64)+400
        target = np.zeros_like(control)
        fin = np.arange(32,dtype=np.uint8)%2
        done = np.zeros_like(fin)
        table[130:134]=list(map(pointer,(target,done,control,fin)))
        history = np.empty((64,2,20,272,64),dtype="e")
        cross = np.empty((64,2,20,256,64),dtype="e")
        def initialize(bank,start):
            for i,plane in enumerate(bank):
                table[start+i]=pointer(plane)
                rows = np.arange(plane.shape[2],dtype="f")[None,:,None]
                cols = np.arange(64,dtype="f")[None,None,:]
                heads = np.arange(20,dtype="f")[:,None,None]
                plane[1]=((rows*23+cols*71+heads*37+i*13+start)%1999).astype("e")
        initialize(history,0)
        initialize(cross,64)
        prefix = [1,pointer(table),pointer(take),18,1]
        for wrong in (288,500):
            self.assertEqual(op(*prefix,1,4,wrong,1,0),1)
        for valid in (4,129,272):
            history[:,0].fill(-17)
            cross[:,0].fill(np.nan)
            self.assertEqual(op(*prefix,1,valid,256,1,0),0)
            self.assertTrue(np.array_equal(history[:,0,:,:valid],history[:,1,:,:valid]))
            self.assertTrue((history[:,0,:,valid:]==-17).all())
            self.assertTrue(np.array_equal(cross[:,0],cross[:,1]))
            self.assertEqual(take.tolist(),[1,*range(1,16)])
            expected = control.copy()
            expected[[0,16]]=control[[1,17]]
            np.testing.assert_array_equal(target,expected)
            self.assertEqual(done[0],fin[1])
        self.assertEqual(op(*prefix,0,4,256,0,0),0)
        np.testing.assert_array_equal(target,control)
        np.testing.assert_array_equal(take,np.arange(16))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app",type=Path)
    opts,args=parser.parse_known_args()
    APP=opts.app.resolve(strict=True)
    unittest.main(argv=[sys.argv[0],*args])
