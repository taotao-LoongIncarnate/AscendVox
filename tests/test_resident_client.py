"""Drive a real child over pipes. No model or accelerator."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
Resident = runpy.run_path(str(ROOT/"tools/resident_client.py"))["Resident"]


class Producer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="two orders ' ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.launcher = self.root/"start.sh"
        self.launcher.write_text('exec python3 -IBS "$2/controller.py" "$@"\n')
        (self.root/"controller.py").write_text("""
import sys, json, hashlib
from pathlib import Path
def emit(event, **kw):
    print(json.dumps(dict(event=event,**kw)),flush=True)
op, root, *args = sys.argv[1:]
assert op == "resident"
if args[0] == "--tune":
    assert args[2] == "--first-order"
    args = args[3:]
    emit("tuning",status="selected")
emit("session",output_dir=root)
emit("ready")
name, count = args[0], 0
while name:
    data = Path(name).read_bytes()
    emit("accepted",index=count)
    (Path(root)/f"{count:03d}.jsonl").write_bytes(data)
    pin = hashlib.sha256(data).hexdigest()
    emit("order", index=count,state="incomplete" if "bad" in args else "complete",
         output_sha256="" if "changed" in args else pin)
    count += 1
    name = sys.stdin.readline().rstrip("\\n")
emit("exit",reported=count,exit_code=int("exit" in args))
""")

    def test_receipt_then_second_order_and_eof(self):
        with Resident(self.root,tune=self.root,launcher=self.launcher) as client:
            receipt=client.submit(self.launcher)
            self.assertEqual(client.tuning["status"],"selected")
            self.assertEqual(client.ready["event"],"ready")
            self.assertEqual(receipt["index"],0)
            self.assertGreater(receipt["submit_to_receipt_s"],0)
            self.assertIsNone(client.proc.poll())
            new=self.root/"新单.csv"
            new.write_text("second")
            result=client.submit(new)
            self.assertEqual(result["index"],1)
            self.assertEqual(Path(result["output"]).read_text(),"second")
        self.assertEqual(client.exit["reported"],2)
        self.assertEqual(client.proc.returncode,0)

    def test_mismatch_or_partial_order_or_failed_exit(self):
        for arg, message in (("bad","incomplete order"),("changed","output changed"),("exit","drain")):
            with self.subTest(case=arg),self.assertRaisesRegex(RuntimeError,message):
                with Resident(self.root,options=[arg],launcher=self.launcher) as client:
                    client.submit(self.launcher)
            self.assertIsNotNone(client.proc.poll())


if __name__=="__main__":
    unittest.main()
