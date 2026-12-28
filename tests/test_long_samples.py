"""Host-side tests. No SDK install, model, audio download or device."""
import csv
import hashlib
import json
from pathlib import Path
import random
import runpy
import tempfile
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
TOOL = runpy.run_path(str(ROOT/"tools/long_samples.py"))
prepare = TOOL["prepare"]


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def wav(path, data):
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        w.writeframes(data)
    return path


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path","speaker","session","role","reference","codec"])
        writer.writerows(rows)
    return path


class Samples(unittest.TestCase):
    def test_packaged_decoder_uses_just_the_two_media_trees(self):
        site = self.root/"versions/installed/opt/whisper/site"
        for name in ("av", "av.libs"):
            (site/name).mkdir(parents=True)
            (site/name/"file").write_bytes(name.encode())
        key = TOOL["DIRECT_ARM"]
        (self.root/"installs").mkdir()
        (self.root/"installs"/(key+".json")).write_text(json.dumps(dict(folder="installed",kit=key)))
        target = TOOL["direct_media"]
        with patch.dict(target.__globals__,DIRECT_MEDIA=TOOL["media_digest"](site)):
            self.assertEqual(target(self.root),site)
            (site/"outside").write_bytes(b"unrelated")
            self.assertEqual(target(self.root),site)
            (site/"av.libs/file").write_bytes(b"change")
            with self.assertRaisesRegex(ValueError,"Direct media"):
                target(self.root)

    def test_decoder_failure_becomes_a_short_message(self):
        class BadAudio(Exception):
            pass
        module = type("Module",(),dict(FFmpegError=BadAudio))
        def fail(*_):
            raise BadAudio("private media details")
        media = TOOL["media"]
        with patch.dict(media.__globals__,media_backend=lambda:module,decode_media=fail), \
                self.assertRaisesRegex(TOOL["InputError"],"cannot decode"):
            list(media(self.calls))

    def test_energy_matches_integer_reference_including_full_scale(self):
        frames = (b"\x00\x80"*320+b"\xff\x7f"*320+b"\x00\x80\xff\x7f"*160+
                  bytes(range(256))*40)
        energy = TOOL["energy"]
        expected = list(energy(frames,None))
        self.assertEqual(list(energy(memoryview(frames),None)), expected)
        self.assertEqual(expected[:3],[0,0,32767])
        try:
            import numpy
        except ImportError:
            return
        self.assertEqual(list(energy(frames,numpy)),expected)
        self.assertEqual(list(energy(b"",numpy)),[])

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.calls, self.out = self.root/"calls", self.root/"prepared"
        self.calls.mkdir()
        self.signal = random.Random(71).randbytes

    def test_language_folders_match_tuning_with_or_without_default(self):
        for rel in ("fit/en/x.wav", "test/fr/session/y.wav", "pcm/voice.wav"):
            path = self.calls/rel
            path.parent.mkdir(exist_ok=True, parents=True)
            wav(path, self.signal(40000))
        expected = [("fit","en"), ("","pcm"), ("test","fr")]
        for default in (None, "en"):
            rows, _ = TOOL["sources"](self.calls, default, False)
            self.assertEqual([(x.role,x.language) for x in rows], expected)
        for rel in ("wav/a.wav","raw/b.wav","incoming/c.wav","flat.wav"):
            wav(self.calls/rel,self.signal(100))
        rows, _ = TOOL["sources"](self.calls, "yo", False)
        self.assertEqual(sum(r.language=="yo" for r in rows),4)
        table = self.root/"override.csv"
        table.write_text("path,language\ncalls/test/fr/session/y.wav,ha\n")
        self.assertEqual(TOOL["sources"](table,"en",False)[0][0].language, "ha")

    def test_native_disjoint_and_reversible(self):
        original = {"fit/a.wav":self.signal(32000*240), "test/b.wav":self.signal(32000*70)}
        for name, data in original.items():
            wav(self.calls/name, data)
        report = prepare(self.calls, self.out, language="en", test_count=12)
        self.assertEqual((report["short_fit"], report["long_fit"], report["test"]), (24,20,12))
        self.assertTrue(report["native_fit_ready"])
        self.assertEqual(report["quality_basis"], "output_comparison_only")
        sources = {x["source"]:x for x in read_rows(self.out/"sources.jsonl")}
        previous, seen = {}, set()
        rows = read_rows(self.out/"segments.jsonl")
        for row in sorted(rows,key=lambda r:r["start_sample"]):
            x = sources[row["source"]]
            i, j = row["start_sample"], row["end_sample"]
            self.assertEqual(x["role"], row["role"])
            self.assertGreaterEqual(i, previous.get(x["source"],0))
            previous[x["source"]] = j
            self.assertLessEqual(j-i, (4 if row["role"] == "test" else 30)*16000)
            self.assertGreaterEqual(j-i, 2*16000)
            self.assertEqual((row["original_start"], row["original_end"]), (i,j))
            with wave.open(str(self.out/row["path"])) as f:
                raw = f.readframes(f.getnframes()+1)
            self.assertEqual(raw, original[x["path"]][2*i:2*j])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["pcm_sha256"])
            self.assertNotIn(row["pcm_sha256"],seen)
            seen.add(row["pcm_sha256"])
        with self.assertRaises(ValueError):
            prepare(self.calls, self.out, language="en")

    def test_speaker_and_session_transitive(self):
        rows = []
        for i, (speaker, session, role) in enumerate([("s1","c1","fit"),("s1","c2",""),
                                                      ("s2","c2",""),("s3","c3","test")]):
            path = wav(self.calls/f"{i}.wav", self.signal(32000*11))
            rows.append([path.name,speaker,session,role,"whole-file-only","wav"])
        names = table(self.calls/"inputs.csv",rows)
        summary = prepare(names,self.out,language="en")
        self.assertEqual(summary["independent_groups"],2)
        self.assertEqual(summary["discarded_whole_labels"],4)
        self.assertEqual([s["role"] for s in read_rows(self.out/"sources.jsonl")],["fit","fit","fit","test"])
        with (self.out/"samples.csv").open() as f:
            self.assertTrue(all(not r["reference"] for r in csv.DictReader(f)))
        rows[2][3] = "test"
        with self.assertRaisesRegex(ValueError, "split conflict"):
            prepare(table(names,rows), self.root/"conflict",language="en")
        self.assertFalse((self.root/"conflict").exists())

    def test_single_source_and_copies(self):
        raw = self.signal(32000*12)
        first = wav(self.calls/"one.wav",raw)
        wav(self.calls/"two.wav",raw)
        wav(self.calls/"silence.wav",b"\xf7\x00"*16000*7)
        for i,source in enumerate((first,self.calls)):
            result = prepare(source, self.root/f"result{i}", language="en")
            self.assertEqual((result["independent_groups"],result["fit"],result["unusable_sources"]),(1,0,i))
            self.assertGreater(result["test"],0)
            self.assertTrue(result["notes"])

    def test_phone_preserves_sample_clock(self):
        data = self.signal(8*8000)
        (self.calls/"ring.raw").write_bytes(data)
        plan = table(self.calls/"inputs.csv", [["ring.raw","","","","","pcma"]])
        prepare(plan,self.out,language="en")
        for row in read_rows(self.out/"segments.jsonl"):
            self.assertEqual(row["original_rate_hz"],8000)
            self.assertEqual(2*row["original_start"],row["start_sample"])
            self.assertEqual(2*row["original_end"],row["end_sample"])

    def test_reject_silence_and_bad_inputs_without_publishing(self):
        path = wav(self.calls/"x.wav",bytes(10*32000))
        with self.assertRaisesRegex(ValueError,"language"):
            prepare(self.calls,self.out)
        with self.assertRaisesRegex(ValueError,"active"):
            prepare(self.calls,self.out,language="en")
        path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"source 1"):
            prepare(self.calls,self.out,language="en")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
