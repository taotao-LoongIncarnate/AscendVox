"""Check local CPU weight cache correctness and invalidation outside accelerator code."""
import gc
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import weakref

import torch

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    ROOT=Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT/"app"))
import eager_backend as eager


class CPUWeights(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(93)
        torch.set_num_threads(1)
        self.layer=eager.cpu_linear_class()(64,128,dtype=torch.float16).eval()
        self.layer._keep_float=True
        self.x=torch.randn(3,64,dtype=torch.float16)

    def reference(self):
        return torch.nn.functional.linear(self.x.float(),self.layer.weight.float(),self.layer.bias.float()).half()

    def test_reuse_inplace_replacement_move_and_training(self):
        with torch.inference_mode():
            self.assertTrue(torch.equal(self.layer(self.x),self.reference()))
            cached=self.layer._float_cache
            self.assertTrue(torch.equal(self.layer(self.x),self.reference()))
            self.assertIs(cached,self.layer._float_cache)
            self.layer.weight[0].neg_()
            self.assertTrue(torch.equal(self.layer(self.x),self.reference()))
            self.assertIsNot(cached,self.layer._float_cache)
            self.layer.bias.add_(1)
            self.assertTrue(torch.equal(self.layer(self.x),self.reference()))
        self.layer.weight=torch.nn.Parameter(self.layer.weight.detach().neg())
        with torch.inference_mode():
            self.assertTrue(torch.equal(self.layer(self.x),self.reference()))
        self.layer.float()
        self.assertIsNone(self.layer._float_cache)
        self.layer.half().train()
        self.layer(self.x).sum().backward()
        self.assertIsNotNone(self.layer.weight.grad)
        self.assertIsNone(self.layer._float_cache)

    def test_inference_tensor_and_disabled_do_not_cache(self):
        with torch.inference_mode():
            self.layer._keep_float=False
            self.layer(self.x)
            self.assertIsNone(self.layer._float_cache)
            self.layer._keep_float=True
            self.layer.weight=torch.nn.Parameter(torch.ones_like(self.layer.weight),requires_grad=False)
            self.assertTrue(self.layer.weight.is_inference())
            self.assertTrue(torch.equal(self.layer(self.x),self.reference()))
            self.assertIsNone(self.layer._float_cache)

    def test_limit_prioritizes_projection_and_owner_destruction_releases_memory(self):
        owner=torch.nn.Module()
        owner.model=torch.nn.Module()
        owner.model.decoder=torch.nn.Sequential(torch.nn.Linear(2,2,dtype=torch.float16))
        owner.proj_out=torch.nn.Linear(2,4,dtype=torch.float16,bias=False)
        owner.eval()
        self.assertEqual(eager.prepare_cpu_linear(owner,32),32)
        self.assertTrue(owner.proj_out._keep_float)
        self.assertFalse(owner.model.decoder[0]._keep_float)
        with torch.inference_mode():
            owner.proj_out(torch.ones(1,2,dtype=torch.float16))
        view=weakref.ref(owner.proj_out._float_cache[1])
        self.assertIsNotNone(view())
        self.assertEqual(set(owner.state_dict()),{"model.decoder.0.weight","model.decoder.0.bias","proj_out.weight"})
        del owner
        gc.collect()
        self.assertIsNone(view())

    def test_budget_parser(self):
        for value,want in [("0",0),("1",1<<20),("128",128<<20)]:
            with patch.dict(os.environ,ASCENDVOX_CPU_CACHE_MIB=value):
                self.assertEqual(eager.cpu_cache_limit(),want)
        for value in ("","-1","1.0","1025","auto"):
            with patch.dict(os.environ,ASCENDVOX_CPU_CACHE_MIB=value),self.assertRaises(ValueError):
                eager.cpu_cache_limit()


if __name__=="__main__":
    unittest.main(verbosity=2)
