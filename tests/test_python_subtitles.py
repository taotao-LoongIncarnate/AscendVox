"""Caption rendering and CLI validation. No accelerator or model required."""
import contextlib
from dataclasses import asdict, dataclass
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Row
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "app"))
from transcribe_file import main, _save
from model_shape import canonical
from audio.subtitles import iter_subtitles, render_subtitles


@dataclass
class Info:
    language: str = "en"
    duration: float = 1.


@dataclass
class Cue:
    start: float
    end: float
    text: str


class Output(unittest.TestCase):
    def test_multilingual_cli_counts_actual_prompts_and_preserves_output_files(self):
        @dataclass
        class Routed(Cue):
            language: str
            words: list

        self.addCleanup(os.umask, os.umask(0o077))
        for codes, expected in ((["pcm"], None), ([], {}), (["ig"], {"ig": 1}),
                                (["ig", "pcm", "ig"], {"ig": 2, "pcm": 1})):
            with self.subTest(codes=codes), TemporaryDirectory() as tmp:
                run = Path(tmp)
                audio = run / "audio.wav"
                audio.touch()
                info = Info(language="pcm")
                rows = [Routed(i/4, (i+1)/4, " word", code, [
                    dict(start=i/4, end=(i+1)/4, word=" word", probability=.8)])
                        for i, code in enumerate(codes)]

                def transcribe(path, **options):
                    self.assertEqual(path, audio.resolve())
                    self.assertEqual(options["language"], "pcm")
                    self.assertEqual(options["multilingual"], expected is not None)
                    self.assertTrue(options["word_timestamps"])
                    return iter(rows), info

                def model(*_, **kwargs):
                    return contextlib.nullcontext(Row(model_id="id", transcribe=transcribe))

                args = ["--source", tmp, "--device", "cpu", "--audio", str(audio), "--run", tmp,
                        "--language", "pcm", "--word-timestamps", "--subtitles", "both"]
                if expected is not None:
                    args.append("--multilingual")
                output = io.StringIO()
                with patch.dict(sys.modules, {"faster_whisper": Row(WhisperModel=model)}), \
                        patch.dict(os.environ), contextlib.redirect_stdout(output):
                    self.assertEqual(main(args), 0)
                report = json.loads(output.getvalue())
                self.assertEqual((report["language"], report["segments"]), ("pcm", len(rows)))
                if expected is None:
                    self.assertNotIn("segment_language_counts", report)
                else:
                    self.assertEqual(report["segment_language_counts"], expected)
                saved = canonical(dict(model_id="id", info=asdict(info), segments=[asdict(r) for r in rows]))
                self.assertEqual((run/"transcript.json").read_bytes(), saved + b"\n")
                for kind in ("srt", "vtt"):
                    self.assertEqual((run/f"transcript.{kind}").read_bytes(), render_subtitles(rows, kind).encode())

    def test_streamed_files_and_json_are_byte_identical(self):
        cases = [[], [Cue(0., .5, " a <x>"), Cue(.5, 1., " 听\n & sign")]]
        for cues in cases:
            for selection in (None, "srt", "vtt", "both"):
                with self.subTest(count=len(cues), formats=selection), TemporaryDirectory() as tmp:
                    run = Path(tmp)
                    report = _save(run, "id", Info(), iter(cues), selection)
                    expected = canonical(dict(model_id="id", info=asdict(Info()),
                                              segments=[asdict(r) for r in cues])) + b"\n"
                    self.assertEqual((run / "transcript.json").read_bytes(), expected)
                    self.assertEqual(report["segments"], len(cues))
                    for kind in ("srt", "vtt"):
                        file = run / f"transcript.{kind}"
                        if selection in ("both", kind):
                            self.assertEqual(Path(report["subtitles"][kind]), file)
                            self.assertEqual(file.read_bytes(), render_subtitles(cues, kind).encode("utf-8"))
                        else:
                            self.assertFalse(file.exists())
                    self.assertEqual(len(list(run.iterdir())), 1 + len(report.get("subtitles", {})))

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "Linux Docker export")
    def test_host_export_exact_bytes_and_streamed_digests(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            run, folder = parent / "run", parent / ".transcript-export"
            run.mkdir()
            folder.mkdir(mode=0o700)
            for kind in ("json", "srt", "vtt"):
                (folder / f"transcript.{kind}").touch(mode=0o600)
            cues = [Cue(0., 1., "字" * 350000)]
            result = _save(run, "id", Info(), iter(cues), "both", emit_files=True)
            self.assertEqual(list(run.iterdir()), [])
            self.assertEqual(set(result["files_sha256"]), {"json", "srt", "vtt"})
            for kind, pin in result["files_sha256"].items():
                raw = (folder / f"transcript.{kind}").read_bytes()
                self.assertGreater(len(raw), 1 << 20)
                self.assertEqual(pin, hashlib.sha256(raw).hexdigest())
                self.assertEqual(raw, canonical(dict(model_id="id", info=asdict(Info()),
                                 segments=[asdict(cues[0])])) + b"\n" if kind == "json"
                                 else render_subtitles(cues, kind).encode())

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "Linux Docker export")
    def test_host_export_rejects_existing_content_and_links_before_writing(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            run, folder = parent / "run", parent / ".transcript-export"
            run.mkdir()
            folder.mkdir(mode=0o700)
            empty, bad = folder / "transcript.json", folder / "transcript.srt"
            empty.touch(mode=0o600)
            for problem in ("old", "hardlink", "symlink", "permissions", "missing"):
                with self.subTest(problem=problem):
                    if problem == "old":
                        bad.touch(mode=0o600)
                        bad.write_bytes(b"keep")
                    elif problem == "hardlink":
                        os.link(empty, bad)
                    elif problem == "symlink":
                        bad.symlink_to(empty)
                    elif problem == "permissions":
                        bad.touch()
                        bad.chmod(0o644)
                    with self.assertRaises((OSError, ValueError)):
                        _save(run, "id", Info(), iter([]), "srt", emit_files=True)
                    self.assertEqual(empty.read_bytes(), b"")
                    if problem == "old":
                        self.assertEqual(bad.read_bytes(), b"keep")
                    bad.unlink(missing_ok=True)

    def test_failed_decode_never_publishes_partial_files(self):
        def fail():
            yield Cue(0., .5, "ok")
            raise RuntimeError("decode interrupted")
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                _save(run, "id", Info(), fail(), "both")
            self.assertEqual(list(run.iterdir()), [])

    def test_failed_timing_keeps_only_complete_json(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            cues = [Cue(0., .5, "a"), Cue(.4, .7, "b"), Cue(.7, 1., "c")]
            with self.assertRaisesRegex(ValueError, "cue 2"):
                _save(run, "id", Info(), iter(cues), "both")
            self.assertEqual(list(run.iterdir()), [run / "transcript.json"])
            self.assertEqual(len(json.loads((run / "transcript.json").read_bytes())["segments"]), 3)

    def test_no_link_filesystem_and_exclusive_creation(self):
        with TemporaryDirectory() as tmp, patch("os.link", side_effect=OSError(errno.EOPNOTSUPP, "no links")):
            run = Path(tmp)
            report = _save(run, "id", Info(), iter([Cue(0., 1., "ok")]), "both")
            self.assertEqual(report["segments"], 1)
            original = {path: path.read_bytes() for path in run.iterdir()}
            with self.assertRaises(FileExistsError):
                _save(run, "id2", Info(), iter([]), "both")
            self.assertEqual({path: path.read_bytes() for path in run.iterdir()}, original)

    def test_interrupted_no_link_copy_does_not_publish_partial_data(self):
        def fail(src, dst):
            dst.write(src.read(7))
            raise OSError("write interrupted")

        with TemporaryDirectory() as tmp, patch("os.link", side_effect=OSError(errno.EPERM, "no links")), \
                patch("shutil.copyfileobj", side_effect=fail):
            with self.assertRaisesRegex(OSError, "write interrupted"):
                _save(Path(tmp), "id", Info(), iter([Cue(0., 1., "ok")]), "both")
            self.assertEqual(list(Path(tmp).iterdir()), [])


class Captions(unittest.TestCase):
    def test_cues_are_lazy_and_cancel_propagates(self):
        events = []

        def source():
            try:
                for i in range(4):
                    events.append(i)
                    yield Row(start=i, end=i + 1, text=str(i))
            finally:
                events.append("closed")

        with contextlib.closing(iter_subtitles(source(), "vtt")) as captions:
            self.assertEqual(next(captions), "WEBVTT\n\n")
            self.assertEqual(events, [])
            self.assertEqual(next(captions), "1\n00:00:00.000 --> 00:00:01.000\n0\n\n")
            self.assertEqual(events, [0])
        self.assertEqual(events, [0, "closed"])
        self.assertEqual(list(captions), [])

    def test_error_closes_source_and_never_yields_partial_cue(self):
        events = []

        def source():
            try:
                for start in (0., .9, 2.):
                    events.append(start)
                    yield dict(start=start, end=start+1, text="x")
            finally:
                events.append("closed")

        iterator = iter_subtitles(source(), "srt")
        self.assertEqual(next(iterator), "1\n00:00:00,000 --> 00:00:01,000\nx\n\n")
        with self.assertRaisesRegex(ValueError, "cue 2"):
            next(iterator)
        self.assertEqual(events, [0., .9, "closed"])

    def test_long_clock_and_incremental_identity(self):
        rows = [dict(start=360000.014, end=360001., text="four days"),
                dict(start=360001., end=360001.125, text="later")]
        for kind in ("srt", "vtt"):
            separate = list(iter_subtitles(iter(rows), kind))
            self.assertIn("100:00:00", separate[-2])
            self.assertEqual(len(separate), 2 + int(kind == "vtt"))
            self.assertEqual("".join(separate), render_subtitles(rows, kind))

    def test_rounding_and_original_gaps(self):
        cues = [Row(start=.001, end=2.345, text=" 你好，世界！"),
                dict(start=3599.9996, end=3661.234, text=" Okay.")]
        self.assertEqual(render_subtitles(cues, "srt"),
                         "1\n00:00:00,001 --> 00:00:02,345\n你好，世界！\n\n"
                         "2\n01:00:00,000 --> 01:01:01,234\nOkay.\n\n")
        self.assertEqual(render_subtitles(iter(cues), "vtt"),
                         "WEBVTT\n\n1\n00:00:00.001 --> 00:00:02.345\n你好，世界！\n\n"
                         "2\n01:00:00.000 --> 01:01:01.234\nOkay.\n\n")
        self.assertEqual(cues[0].text, " 你好，世界！")

    def test_plain_text_no_embedded_cues(self):
        raw = "<x> &\r\n\n22\n00:01 --> 00:02\x00 ok"
        for fmt in ("vtt", "srt"):
            rendered = render_subtitles([Row(start=0., end=1., text=raw)], fmt)
            self.assertEqual(rendered.count("-->"), 1)
            self.assertTrue(rendered.endswith("&lt;x&gt; &amp; 22 00:01 --&gt; 00:02 ok\n\n"))

    def test_empty_input_and_invalid_boundaries(self):
        self.assertEqual(render_subtitles([], "vtt"), "WEBVTT\n\n")
        self.assertEqual(render_subtitles([], "srt"), "")
        with self.assertRaises(ValueError):
            render_subtitles([], "ttml")
        for start, end in ((-1, 1), (2., 2.), (2., 1.5), (.001, .0011), (0., math.inf), (math.nan, 3)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                render_subtitles([Row(start=start, end=end, text="ok")], "srt")
        with self.assertRaises(ValueError):
            render_subtitles([Row(start=0., end=1., text="ok"), Row(start=.9, end=2., text="ok")], "vtt")
        with self.assertRaises(ValueError):
            render_subtitles([Row(start=0., end=1., text=" \t")], "srt")

    def test_option_conflicts_fail_before_model_loading(self):
        base = ["--registered", "unused", "--device", "cpu", "--run", "unused", "--audio", "unused"]
        for options, expected in (
            (["--without-timestamps", "--timestamp-mode", "tokens"], "timestamp"),
            (["--repeat-initial-prompt"], "no-context"),
            (["--no-vad-filter", "--vad-threshold", "0.7"], "vad-filter"),
            (["--no-vad-filter", "--silero-model", "unused"], "vad-filter"),
            (["--silero-model", "unused", "--clip-timestamps", "2,8"], "clip-timestamps"),
            (["--subtitles", "ttml"], "invalid choice"),
            (["--compute-type", "float32", "--device", "auto"], "explicit --device cpu"),
        ):
            log = io.StringIO()
            with self.subTest(options=options), contextlib.redirect_stderr(log), self.assertRaises(SystemExit):
                main(base + options)
            self.assertIn(expected, log.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
