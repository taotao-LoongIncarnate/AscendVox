"""Script conversion and timeline integrity. Model inputs and reference text are never rewritten."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT/"app"))
from render_transcript import render
import transcript_json
from model_shape import canonical
from audio import display


def fake(variant):
    def transform(s):
        return s.replace("說","说") if variant=="zh-Hans" else s.replace("说","說")
    return SimpleNamespace(convert=transform)


class Presentation(unittest.TestCase):
    def test_stream_across_arbitrary_boundaries(self):
        from audio.subtitles import render_subtitles
        data = dict(segments=[dict(start=0.,end=.15,text=' 海\"洋\n{} 尾音 ',words=[{"end":1.15e-8}]),
                              dict(start=.4,end=.5,text="😊 𝄞",language="en")],
                    extra=[-1.e-06,1.2e+16], info=dict(language="zh",duration=2),model_id="中文")
        expected = list(display.display_segments(data["segments"],language="zh"))
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            path = folder/"transcript.json"
            for n in (1,2,3,4,5,7,8,11,16,31,97,1001):
                destination = folder/str(n)
                blob = json.dumps(data, indent=n%3, ensure_ascii=bool(n%2))+"\r\n"
                path.write_bytes(blob.encode("utf-8-sig"))
                with patch.object(transcript_json, "CHUNK", n):
                    report = render(path,destination,"original","both")
                self.assertEqual((destination/"display.json").read_bytes(),canonical(dict(report,segments=expected))+b"\n")
                for fmt in ("srt","vtt"):
                    self.assertEqual((destination/("display."+fmt)).read_bytes(),
                                     render_subtitles(expected,fmt).encode())
            data["segments"] = []
            path.write_bytes(canonical(data))
            report = render(path,folder/"empty","original","both")
            self.assertEqual(report["segment_count"],0)
            self.assertEqual((folder/"empty/display.vtt").read_bytes(),b"WEBVTT\n\n")

    def test_rejects_truncated_and_duplicate_data_before_publication(self):
        good = '{"model_id":"m","info":{"duration":1},"segments":[{"start":0,"end":1,"text":"T"}]}'
        with tempfile.TemporaryDirectory() as name, patch.object(transcript_json,"CHUNK",3):
            folder = Path(name)
            path = folder/"transcript.json"
            destination = folder/"rendered"
            for value in [good+" null", good[:-1], good[:-3], good[:-2]+",]}",
                          good[:1]+'"segments":[],'+good[1:], good.replace('"T"','"T","text":"Y"'),
                          good.replace('"duration":1','"duration":1,"duration":0'),
                          good.replace('"start":0','"start":0.0e'), good.replace('"end":1','"end":1e999'),
                          good.replace('"end":1','"end":NaN'), good.replace('"end":1','"end":Infinity'),
                          good.replace('"end":1','"end":true'), good.replace('0,"end"', '.00001,"end"'),
                          good.replace('"end":1','"end":0.00001'), good.replace('"T"','"T","language":[0]')]:
                path.write_text(value)
                with self.subTest(value=value),self.assertRaises(ValueError):
                    render(path,destination,"original","both")
                self.assertEqual(list(folder.iterdir()),[path])
            path.write_text(good)
            with patch.object(transcript_json,"LIMIT",16),self.assertRaises(ValueError):
                render(path,destination,"original","both")
            with self.assertRaisesRegex(ValueError,"outside"):
                render(path,ROOT/"app/test-caption-output","original","both")
            alias = folder/"alias"
            alias.symlink_to(ROOT/"app", target_is_directory=True)
            with self.assertRaisesRegex(ValueError,"outside"):
                render(path,alias/"test-caption-output","original","none")
            self.assertFalse(destination.exists())
            for invalid in ("[]","false","0"):
                path.write_text(good.replace('"T"','"T","language":'+invalid))
                with self.assertRaisesRegex(ValueError,"language"):
                    render(path,destination,"original","none")
            self.assertFalse(destination.exists())

    def test_stream_retains_no_segments_and_detects_source_mutation(self):
        from render_transcript import digest
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            path = folder/"transcript.json"
            destination = folder/"rendered"
            with path.open("wb") as dst:
                dst.write(b'{"segments":[')
                for i in range(600):
                    row = dict(start=i,end=i+1,text="ok",tokens=list(range(24)),words=[{"word":"X"*128}])
                    dst.write((b"," if i else b"")+canonical(row))
                dst.write(b'],"info":{"duration":600},"model_id":"test"}')
            with patch.object(Path,"read_bytes",side_effect=AssertionError("must not slurp the transcript")):
                report = render(path,destination,"original","none")
            self.assertEqual(report["segment_count"],600)
            self.assertEqual(set(report["files"]),{"display.txt"})
            calls = 0
            def change(target):
                nonlocal calls
                if target == path:
                    calls += 1
                    if calls == 2:
                        path.write_bytes(b"{}")
                return digest(target)
            with patch("render_transcript.digest",side_effect=change),self.assertRaisesRegex(ValueError,"changed"):
                render(path,folder/"bad","original","both")
            self.assertFalse((folder/"bad").exists())

    def test_variants_and_original(self):
        rows = [SimpleNamespace(text="他說",start=.2,end=.4,language=None),
                dict(text="說",language="ja",start=.4,end=.7),
                dict(text="說",language="yue",start=1.,end=1.2)]
        with patch.object(display,"_converter",side_effect=fake):
            views = list(display.display_segments(rows,variant="zh-Hans",language="zh"))
            self.assertEqual([r["text"] for r in views], ["他说","說","说"])
            self.assertEqual([r["changed"] for r in views], [True,False,True])
            self.assertEqual(rows[0].text,"他說")
            self.assertEqual(display.convert_chinese("他说","zh-Hant"),"他說")
        self.assertTrue(all(not r["changed"] for r in display.display_segments(rows)))
        with self.assertRaises(ValueError):
            display.convert_chinese("test","../../unsafe")

    def test_distinct_caption_files(self):
        data = dict(model_id="test",info=dict(language="zh",duration=2),
                    segments=[dict(start=0.,end=.3,text="我說 <test>",tokens=[7],words=[dict(word="我")]),
                              dict(start=1.,end=1.8,text="English",language="en")])
        with tempfile.TemporaryDirectory() as d, patch.object(display,"_converter",side_effect=fake):
            root = Path(d)
            raw = root/"transcript.json"
            blob = json.dumps(data).encode()
            raw.write_bytes(blob)
            out = root/"result"
            info = render(raw,out,"zh-Hans","both")
            self.assertEqual(info["source_sha256"],hashlib.sha256(blob).hexdigest())
            self.assertEqual((info["segment_count"],info["converted"],info["changed"]),(2,1,1))
            self.assertEqual(raw.read_bytes(),blob)
            results = json.loads((out/"display.json").read_bytes())["segments"]
            self.assertEqual(results[0]["text"],"我说 <test>")
            self.assertNotIn("tokens",results[0])
            self.assertNotIn("words",results[0])
            self.assertEqual(results[1]["start"],1.)
            self.assertIn("00:00:00,300\n我说 &lt;test&gt;",(out/"display.srt").read_text(encoding="utf8"))
            self.assertIn("00:00:00.300\n我说 &lt;test&gt;",(out/"display.vtt").read_text(encoding="utf8"))
            for name,pin in info["files"].items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(),pin)
            with self.assertRaises(FileExistsError):
                render(raw,out,"original","srt")
            data["segments"][1]["end"]=2.1
            raw.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                render(raw,root/"bad","zh-Hant","none")
            self.assertFalse((root/"bad").exists())

    def test_optional_extra(self):
        display._converter.cache_clear()
        with patch.object(metadata,"distribution",side_effect=metadata.PackageNotFoundError("missing")):
            self.assertEqual(display.convert_chinese("ok","original"),"ok")
            with self.assertRaisesRegex(ValueError,"opencc-python-reimplemented"):
                display.convert_chinese("說","zh-Hans")

    def test_actual_dictionaries(self):
        try:
            metadata.version(display.BACKEND)
        except metadata.PackageNotFoundError:
            self.skipTest("requires locked OpenCC Python distribution")
        self.assertEqual(display.convert_chinese("語音識別 A1，測試。","zh-Hans"),"语音识别 A1，测试。")
        self.assertEqual(display.convert_chinese("语音识别 A1，测试。","zh-Hant"),"語音識別 A1，測試。")


if __name__=="__main__":
    unittest.main(verbosity=2)
