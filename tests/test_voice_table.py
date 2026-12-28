"""Host-only preparation using real RIFF chunks and the Direct order reader."""
import csv
import hashlib
import json
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/voice_table.py"
tool = runpy.run_path(str(SCRIPT))
prepare, Problem = tool["prepare"], tool["Problem"]
APP = ROOT if (ROOT / "offline/ingest.py").exists() else ROOT / "app"
read = runpy.run_path(str(APP / "offline/ingest.py"))


def rows(path):
    return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))


def riff(tag, data):
    return tag + struct.pack("<I", len(data)) + data + (b"\x00" if len(data) % 2 else b"")


def phone(codec, data):
    fmt = struct.pack("<HHIIHHH", codec, 1, 8000, 8000, 1, 8, 0)
    note = riff(b"LIST", b"INFO" + riff(b"INAM", b"Caf\xe9\x00"))
    return riff(b"RIFF", b"WAVE" + riff(b"fmt ", fmt) + note + riff(b"data", data))


class Table(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.csv = self.base / "local batch.csv"
        self.dest = self.base / "prepared files"

    def write(self, data):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as out:
            f = csv.writer(out)
            f.writerow("path language reference role codec group speaker critical_phrases".split())
            f.writerows(data)

    def test_orders_round_trip_including_labels_and_calibration(self):
        table = []
        for i in range(5):
            name = f"in, {i}.wav"
            with wave.open(str(self.base/name), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                f.writeframes(bytes([i, 0]) * (16000 if i else 32000))
            table.append([name, "en", "" if i else "Kumasi, ɛyɛ 50", "fit" if i else "test",
                          "wav", "GH", f"s{i}", "" if i else '["Kumasi",["50","fifty"]]'])
        self.write(table)
        info = prepare(self.csv, self.dest, pair_by_speaker=True)
        self.assertEqual((info["fit"], info["test"], info["test_samples"]), (4, 1, 32000))
        jobs = self.dest/"order.jsonl"
        self.assertEqual(len(read["ingest"](jobs, {"en"})[1]), 1)
        self.assertEqual(len(rows(self.dest/"calibration.jsonl")), 4)
        order = rows(jobs)[0]
        self.assertEqual(set(rows(self.dest/"paired.jsonl")[0]), {"request_id","language","path"})
        label = rows(self.dest/"labels.jsonl")[0]
        self.assertEqual(label["cluster"], "s0")
        self.assertEqual(label["pcm_sha256"], order["pcm_sha256"])
        result = self.base/"response"
        result.write_text(json.dumps(dict(order, text="Kumasi, ɛyɛ fifty")), encoding="utf-8")
        score = tool["SCORE"]["score"](self.dest/"labels.jsonl", result)["groups"]["GH"]
        self.assertEqual((score["critical_matched"],score["verified_audio"]), (2, 1))
        with self.assertRaisesRegex(Problem, "fresh"):
            prepare(self.csv, self.dest)

    def test_phone_wave_raw_and_partial_packet(self):
        data = bytes(range(256))*10+b"\x01"
        for fmt, codec in ((6,"pcma"),(7,"pcmu")):
            wavefile, raw = self.base/"call.wav", self.base/"voice"
            wavefile.write_bytes(phone(fmt, data))
            raw.write_bytes(data)
            self.write([["call.wav","en","a","test","wav","","",""]])
            output = self.base/codec
            check = prepare(self.csv, output, "files")
            self.assertEqual(check["test_samples"], 2*len(data))
            self.assertFalse((output/"calibration.jsonl").exists())
            pcm, actual, _ = tool["audio"](raw, codec, tool["decoder"]())
            self.assertEqual(actual, codec)
            self.assertEqual(rows(output/"order.jsonl")[0]["pcm_sha256"], hashlib.sha256(pcm).hexdigest())
            with self.assertRaisesRegex(Problem, "2–4"):
                prepare(self.csv, self.dest)
            self.assertFalse(self.dest.exists())

    def test_wrong_sample_or_speaker_cannot_leak_into_fit(self):
        a = ["a","en","hello","test","pcm16k","","s0",""]
        (self.base/"a").write_bytes(b"\x00\x00"*32000)
        for record, message in ((a,"duplicate audio"),
                                (["b","en","","fit","pcm16k","","s0",""],"speaker shared"),
                                ([*a[:-1],"invalid"],"JSON array")):
            self.write([a,record] if message!="JSON array" else [record])
            with self.assertRaisesRegex(Problem, message):
                prepare(self.csv, self.dest)
            self.assertFalse(self.dest.exists())
        (self.base/"a").write_bytes(b"\x00"*32001)
        self.write([a])
        with self.assertRaisesRegex(Problem, "incomplete"):
            prepare(self.csv,self.dest)
        with self.assertRaisesRegex(Problem,"truncated"):
            tool["unpack_wav"](phone(6,b"\x00"*16000)[:-1])

    def test_cli_rejects_a_private_path_without_echoing_it(self):
        self.write([["../hidden-call.wav","en","private transcript","test","wav","","",""]])
        res = subprocess.run([sys.executable,"-IBS",SCRIPT,"--csv",self.csv,"--out",self.dest],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("line 2",res.stderr)
        self.assertNotIn("hidden-call",res.stderr)
        self.assertNotIn("transcript",res.stderr)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
