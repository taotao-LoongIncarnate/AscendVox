"""Actual CPU integer GEMM plus simulated torch_npu argument contracts. No accelerator claims."""
import argparse
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
flags,rest=parser.parse_known_args()
sys.path.insert(0,str(flags.stage/"app"))
import av_paths
import calib813 as cal
try:
    import torch
except ImportError:
    torch=None


class Contract:
    """Verify public call shapes. The arithmetic is a CPU reference, including the matrix multiply."""
    def npu_trans_quant_param(self,step):
        assert step.is_contiguous() and step.ndim==1 and step.dtype==torch.float32
        return step.view(torch.int32).to(torch.int64)

    def npu_quantize(self,x,gain,zero,dtype,axis,div):
        assert x.dtype==gain.dtype==torch.float16 and gain.shape==(x.shape[1],)
        assert dtype==torch.qint8 and zero is None and axis==-1 and div is False
        return (x*gain).round().clamp(-128,127).to(torch.int8)

    def npu_quant_matmul(self,x,wt,scale,*,bias,output_dtype):
        assert x.dtype==wt.dtype==torch.int8 and x.shape[1]==wt.shape[0]
        assert wt.t().is_contiguous() and bias.shape==scale.shape==(wt.shape[1],)
        assert output_dtype==torch.float16 and bias.dtype==torch.int32 and scale.dtype==torch.int64
        step=scale.to(torch.int32).view(torch.float32)
        return (torch._int_mm(x,wt.contiguous()).add_(bias).float()*step).to(output_dtype)


def context(d=64, positions=128):
    fc=torch.nn.Linear(d,4*d,dtype=torch.float16).eval()
    return NS(t=torch,tn=None,device=torch.device("cpu"),dtype=torch.float16,
              mel=80,positions=positions,d=d,f=4*d,layers=[fc])


@unittest.skipIf(torch is None,"optional CPU PyTorch checks")
class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(813)

    def test_all_standard_widths(self):
        with torch.inference_mode():
            for d in (384,512,768,1024,1280):
                with self.subTest(width=d):
                    c=context(d,1500)
                    x=torch.randn((1,c.positions,d),dtype=c.dtype)
                    maxima=x.abs().amax(dim=(0,1)).float()
                    fn,signature=cal._bank(c,0,maxima)
                    out=fn(x)
                    baseline=torch.nn.functional.linear(x.float(),c.layers[0].weight.float(),
                                                       c.layers[0].bias.float()).half()
                    err=cal._relative(out,baseline)
                    self.assertLess(err,cal.RULE["max_fc_relative_l2"])
                    self.assertEqual(cal._bank(c,0,maxima)[1],signature)
                    c.tn=Contract()
                    mock,encoded=cal._bank(c,0,maxima)
                    self.assertNotEqual(signature,encoded)
                    self.assertTrue(torch.equal(mock(x),out))
                    print("CPU FC1",d,"relative_l2",round(err,7),flush=True)

    def test_bad_layout_and_bad_data(self):
        with torch.inference_mode():
            c=context()
            for m in (torch.zeros(c.d),torch.full((c.d,),-1.),torch.full((c.d,),float("inf")),
                      torch.ones(c.d+1),torch.full((c.d,),float("nan"))):
                with self.assertRaises(ValueError):cal._bank(c,0,m)
            c.tn=Contract()
            x=torch.ones(1,c.positions,c.d,dtype=c.dtype)
            with patch.object(c.tn,"npu_trans_quant_param",return_value=torch.ones(1,c.f,dtype=torch.int64)):
                with self.assertRaisesRegex(ValueError,"scale"):
                    cal._bank(c,0,torch.ones(c.d))
            fn,_=cal._bank(c,0,torch.ones(c.d))
            for name,result in (("npu_quantize",torch.zeros_like(x)),("npu_quant_matmul",torch.empty(1,c.positions,c.f))):
                with patch.object(c.tn,name,return_value=result):
                    with self.assertRaisesRegex(ValueError,"quantized"):
                        fn(x)

    def test_gate_bypass_fallback_and_fatal_error(self):
        c=context()
        class Encoder(torch.nn.Module):
            def forward(self,z):
                return c.layers[0](z[:,:c.d,::2].transpose(-1,-2).contiguous())
        c.enc=Encoder().eval()
        z=torch.randn((1,c.mel,2*c.positions),dtype=c.dtype)
        class Op:
            def __call__(self,x):
                if getattr(self,"error",None):raise self.error
                return torch.zeros(1,c.positions,c.f,dtype=c.dtype)
        op=Op()
        with torch.inference_mode():
            ref=c.enc(z)
            gate=cal._Gate(c,{0:op})
            with gate.scoped():
                self.assertTrue(torch.equal(c.enc(z),torch.zeros_like(ref)))
                self.assertEqual(gate.info["hits"],1)
                self.assertTrue(torch.equal(c.enc(z.expand(2,-1,-1))[0],ref[0]))
                self.assertEqual(gate.info["bypassed"],1)
                op.error=ValueError("unsupported")
                self.assertTrue(torch.equal(c.enc(z),ref))
                self.assertFalse(gate.info["active"])
                self.assertTrue(torch.equal(c.enc(z),ref))
                self.assertEqual(gate.info["fallback_count"],1)
            self.assertNotIn("forward",vars(c.enc))
            self.assertNotIn("forward",vars(c.layers[0]))
            for error in (RuntimeError("device-side failure"),MemoryError("allocation"),
                          RuntimeError("out of memory"),RuntimeError("stream error")):
                op.error=error
                gate=cal._Gate(c,{0:op})
                with self.assertRaises(type(error)),gate.scoped():
                    c.enc(z)
                self.assertEqual(gate.info["fallback_count"],0)
                self.assertNotIn("forward",vars(c.enc))


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0],*rest])
