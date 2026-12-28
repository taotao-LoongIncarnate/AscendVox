"""Automatic device selection, stable constraints and fail-closed execution boundaries."""
from __future__ import annotations
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock,patch

ROOT=Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i=sys.argv.index("--stage")
    ROOT=Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0,str(ROOT/"app"))
import av_paths
import device_runtime as target
from core.hardware import cpu_signature,default_threads,host_resources
from core.graph import runtime_key


class Hardware(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.info=self.root/"cpuinfo"
        self.info.write_text("model name: test\nflags: a b\nserial: private-value\n")
        self.enterContext(patch("sys.platform","linux"))

    def test_stable_cpu_isa_and_no_serial_or_host(self):
        signature=cpu_signature(self.info.read_text())
        self.assertEqual(signature,cpu_signature("flags: b a\nmodel name: test\nserial: changed\n"))
        self.assertEqual(signature,cpu_signature(self.info.read_text()*2))
        self.assertNotEqual(signature,cpu_signature("flags: b\nmodel name: test\n"))
        self.assertIsNone(cpu_signature("serial: 1\n"))
        self.assertNotIn("private-value",str(host_resources(self.info,self.root)))

    def test_cgroup_and_affinity_are_cache_bound_but_load_is_not(self):
        with patch("os.sched_getaffinity",return_value=set(range(12)),create=True):
            def resource():
                return host_resources(self.info,self.root)
            self.assertEqual(default_threads(resource()),4)
            (self.root/"cpu.max").write_text("250000 100000")
            (self.root/"memory.max").write_text("1073741824")
            a=resource()
            self.assertEqual(a["quota_millicpus"],2500)
            self.assertEqual(a["memory_limit_bytes"],1<<30)
            self.assertEqual(default_threads(a),2)
            (self.root/"memory.current").write_text("86432")
            self.assertEqual(a,resource())
            (self.root/"cpu.max").write_text("10000 100000")
            b=resource()
            self.assertEqual(default_threads(b),1)
            plan=dict(model_id="wsp-"+"a"*64)
            self.assertNotEqual(runtime_key("whisper",plan,dict(host=a)),
                                runtime_key("whisper",plan,dict(host=b)))
            for bad in ("", "max 100000", "bad", "-1 1000", "1000 0"):
                (self.root/"cpu.max").write_text(bad)
                self.assertIsNone(resource()["quota_millicpus"])
        with patch("os.sched_getaffinity",return_value={3},create=True):
            self.assertEqual(default_threads(resource()),1)
        with self.assertRaises(ValueError):
            default_threads({},0)

    def test_absent_stack_and_explicit_requests(self):
        with patch.object(target,"find_spec",return_value=None),patch.object(target,"mounted",return_value=False),\
                patch.object(target,"accelerator",side_effect=AssertionError):
            self.assertEqual(target.resolve_device("auto"),("cpu","torch_npu_absent"))
            self.assertEqual(target.resolve_device("cpu"),("cpu","explicit_cpu"))
            for key in ("npu","npu:0","910B3","ascend"):
                self.assertEqual(target.resolve_device(key),("910B3","explicit_910B3"))
            for bad in ("cuda","npu:2","910C","",None):
                with self.assertRaises(ValueError):target.resolve_device(bad)
        with patch.object(target,"find_spec",return_value=None),patch.object(target,"mounted",return_value=True):
            with self.assertRaisesRegex(ValueError,"missing"):target.resolve_device("auto")
        self.assertFalse(target.mounted(self.root))
        (self.root/"davinci_manager").touch()
        self.assertFalse(target.mounted(self.root))
        (self.root/"davinci2").touch()
        self.assertTrue(target.mounted(self.root))

    def test_preflight_remains_device_free(self):
        with patch.object(target,"mounted",return_value=True),patch.object(target,"find_spec",return_value=object()),\
                patch.object(target,"accelerator",side_effect=AssertionError):
            info=target.describe()
            self.assertFalse(info["device_verified"])
            self.assertEqual(info["candidate"],"910B3")
            self.assertNotIn("torch_npu",sys.modules)

    def test_auto_and_explicit_do_not_confuse_other_cards(self):
        acc=MagicMock()
        acc.is_available.return_value=True
        acc.device_count.return_value=1
        acc.get_device_name.return_value="Ascend910B3"
        acc.get_device_properties.return_value=NS(total_memory=64<<30)
        stack=NS(version=NS(cann="8.5.1"))
        with patch.object(target,"mounted",return_value=False),patch.object(target,"find_spec",return_value=object()),\
                patch.object(target,"accelerator",return_value=(acc,stack)):
            cli=NS(device="auto")
            with redirect_stderr(StringIO()) as output:
                self.assertEqual(target.resolve_cli(cli),"single_compatible_npu")
                self.assertEqual(cli.device,"910B3")
                self.assertIn("910B3",output.getvalue())
            observed=target.npu_resources()
            self.assertEqual(observed["total_bytes"],64<<30)
            self.assertEqual(observed["cann"],"8.5.1")
            acc.set_device.assert_called_once_with(0)
            for bad in ("Ascend910B","Ascend910B1","Ascend910B30","Ascend910C","910A"):
                acc.get_device_name.return_value=bad
                with self.assertRaises(ValueError):target.resolve_device("auto")
                with self.assertRaises(ValueError):target.npu_resources()
            acc.device_count.return_value=2
            with self.assertRaisesRegex(ValueError,"one Ascend"):
                target.resolve_device("auto")
            acc.is_available.return_value=False
            self.assertEqual(target.resolve_device("auto"),("cpu","no_visible_npu"))
            with patch.object(target,"mounted",return_value=True):
                with self.assertRaisesRegex(ValueError,"unavailable"):
                    target.resolve_device("auto")


if __name__=="__main__":
    unittest.main(verbosity=2)
