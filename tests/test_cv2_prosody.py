"""Offline CPU regression tests using synthesized tones, silence, noise and known boundaries."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.tts_quality import waveform
from tools import cv2_prosody as check

np = check.np
RATE = check.RATE


def tone(freq, seconds=1., gain=.3, end=None, harmonic=1, fundamental=1.):
    steps = round(seconds * RATE)
    hz = np.linspace(freq, freq if end is None else end, steps, endpoint=False)
    phase = (np.cumsum(hz) - hz) * (2*np.pi/RATE)
    x = np.sin(phase)
    if harmonic > 1:
        x = x*fundamental + np.sin(phase*harmonic)
    return x*gain


def mute(seconds):
    return np.zeros(round(seconds*RATE))


def write(path, x, *, channels=1, rate=RATE):
    pcm = np.clip(np.rint(x * check.FULL), -check.FULL, check.FULL-1).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(pcm.tobytes())


class Matching(unittest.TestCase):
    def test_pause_matching_is_monotonic_and_one_to_one(self):
        result = check._anchors([(.21, 180), (.24, 200), (.7, 500)], [(.22, 180), (.8, 300)])
        self.assertEqual((result["added_pauses"], result["missing_pauses"]), (1, 0))
        self.assertAlmostEqual(result["max_pause_shift_pp"], 10.)
        result = check._anchors([(.2, 300)], [(.5, 300)])
        self.assertEqual(result["pause_edits"], 2)
        self.assertIsNone(result["max_pause_shift_pp"])
        equal_total = check._anchors([(.2, 900), (.7, 200)], [(.2, 200), (.7, 900)])
        self.assertEqual(equal_total["matched_pauses"], 2)
        self.assertEqual(equal_total["max_matched_pause_change_ms"], 700)

    def test_explicit_missing_evidence_cannot_pass(self):
        row = dict(quiet=False, constant=False, seams=1, contextual_seams=0, seam_excess_db=None)
        obs = dict(candidate=row, baseline=row, paired=dict(pitch_shift_st=None, level_delta_db=-5))
        failures = check._failures(obs, {"max_seam_excess_db": 20, "max_pitch_shift_st": 3, "max_level_change_db": 2})
        self.assertEqual(failures, ["max_level_change_db", "missing_pitch_shift_st", "missing_seam_context"])


@unittest.skipUnless(np, "NumPy required for WAV checks")
class WavePairs(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.c = self.tmp / "c-private.wav"
        self.b = self.tmp / "b-private.wav"
        self.manifest = self.tmp / "private.jsonl"
        self.row = dict(id="private-ID", language="zh", reference="private transcript",
                        unit="char", candidate={"wav": self.c.name}, baseline={"wav": self.b.name})

    def manifest_for(self, *rows):
        self.manifest.write_text("\n".join(json.dumps(r) for r in (rows or (self.row,))))
        return self.manifest

    def pair(self, candidate, baseline, **opts):
        write(self.c, candidate)
        write(self.b, baseline)
        return check.evaluate(self.manifest_for(), **opts)["groups"][0]

    def test_pitch_in_several_registers_and_out_of_band(self):
        for hz in (50, 57.3, 88, 112, 193.4, 277, 350, 441.2, 590, 600):
            with self.subTest(hz=hz):
                write(self.c, tone(hz))
                r = check._clip(self.c, [])[0]
                self.assertAlmostEqual(r["median_hz"], hz, delta=.15)
                self.assertGreater(r["voiced_pct"], 98.)
        for hz in (37, 630, 800):
            write(self.c, tone(hz))
            self.assertIsNone(check._clip(self.c, [])[0]["median_hz"])
        self.assertAlmostEqual(check._clip(self.c, [], high=950)[0]["median_hz"], 800, delta=.3)

    def test_dominant_harmonic_and_moderate_noise(self):
        for h in (2, 3):
            for hz in (70, 105, 221, 330):
                with self.subTest(h=h, hz=hz):
                    x = tone(hz, harmonic=h, fundamental=.22)
                    write(self.c, x + np.random.default_rng(3).normal(0., .008, len(x)))
                    r = check._clip(self.c, [])[0]
                    self.assertAlmostEqual(r["median_hz"], hz, delta=.5)
        # A pure second harmonic has no independent evidence for the missing fundamental.
        write(self.c, tone(105, harmonic=2, fundamental=0))
        self.assertAlmostEqual(check._clip(self.c, [])[0]["median_hz"], 210, delta=.3)

    def test_fft_estimate_matches_direct_period_minimum(self):
        lag = 481
        x = np.stack([tone(hz)[:3*lag] for hz in (83.5, 175.1, 355.8)])
        estimated = check._periods(x, lag)
        for frame, actual in zip(x, estimated):
            direct = np.array([np.sum((frame[:2*lag] - frame[t:t+2*lag])**2) for t in range(lag+1)])
            norms = np.r_[1., direct[1:] * np.arange(1, lag+1) / np.cumsum(direct[1:])]
            k = next(k for k in range(2, lag) if norms[k] < .18
                     and norms[k] < norms[k-1] and norms[k] <= norms[k+1])
            a, b, c = direct[k-1:k+2]
            self.assertAlmostEqual(actual, k + .5*(a-c)/(a+c-2*b), places=6)

    def test_stretch_pitch_and_gain_are_separate(self):
        baseline = tone(150, seconds=2., end=260)
        for st in (-5, 3):
            ratio = 2**(st/12)
            candidate = tone(150*ratio, seconds=1.6, end=260*ratio, gain=.15)
            g = self.pair(candidate, baseline, max_pitch_shift_st=2, max_level_change_db=5,
                          max_contour_mae_st=.5, max_speed_change_pct=20, max_pitch_span_change_st=.5)
            m = g["paired"]
            self.assertAlmostEqual(m["pitch_shift_st"]["mean"], st, delta=.1)
            self.assertLess(m["contour_mae_st"]["mean"], .3)
            self.assertAlmostEqual(m["speed_delta_pct"]["min"], 25.)
            self.assertAlmostEqual(m["duration_delta_pct"]["min"], -20.)
            self.assertAlmostEqual(m["level_delta_db"]["mean"], -6.02, delta=.05)
            self.assertEqual(g["failed_checks"], {"max_level_change_db": 1, "max_pitch_shift_st": 1,
                                                  "max_speed_change_pct": 1})

    def test_shape_and_flattening_at_stable_pitch_center(self):
        baseline = tone(140, seconds=2., end=260)
        for candidate, check_name in ((tone(260, seconds=2., end=140), "max_contour_mae_st"),
                                      (tone(200, seconds=2.), "max_pitch_span_change_st")):
            g = self.pair(candidate, baseline, max_pitch_shift_st=.2, max_pitch_span_change_st=2.,
                          max_contour_mae_st=1.)
            self.assertIn(check_name, g["failed_checks"])
            self.assertNotIn("max_pitch_shift_st", g["failed_checks"])

    def test_pause_and_trim_normalization(self):
        base = np.r_[tone(200), mute(.2), tone(200)]
        cand = np.r_[mute(.3), tone(200, seconds=.8), mute(.7), tone(200, seconds=.8), mute(.12)]
        g = self.pair(cand, base, max_pause_ms=500, max_pause_growth_ms=400, max_pause_edits=0,
                      max_edge_growth_ms=250, max_active_speed_change_pct=15, max_contour_mae_st=.1)
        self.assertEqual(g["failed_checks"], {"max_pause_ms": 1, "max_pause_growth_ms": 1,
                                              "max_edge_growth_ms": 1, "max_active_speed_change_pct": 1})
        self.assertEqual(g["candidate"]["max_trailing_ms"], 120)
        self.assertEqual(g["paired"]["max_pause_shift_pp"]["mean"], 0.)
        self.assertAlmostEqual(g["paired"]["active_speed_delta_pct"]["mean"], 25.)
        self.assertLess(g["paired"]["speed_delta_pct"]["mean"], 0.)
        g = self.pair(np.r_[tone(200, seconds=.5), mute(.2), tone(200, seconds=1.5)], base, max_pause_edits=0)
        self.assertEqual(g["paired"]["pause_edits"]["min"], 2)
        self.assertEqual(g["failed_pairs"], 1)

    def test_aperiodic_interval_and_missing_pitch(self):
        baseline = tone(202, seconds=2)
        noise = np.random.default_rng(11).normal(0., .15, 2*RATE)
        cand = baseline.copy()
        cand[12000:26400] = noise[12000:26400]
        g = self.pair(cand, baseline, max_voiced_drop_pp=12, max_unpitched_growth_ms=400)
        self.assertGreater(g["paired"]["voiced_drop_pp"]["mean"], 25)
        self.assertEqual(g["candidate"]["pauses"], 0)
        self.assertEqual(g["failed_checks"], {"max_voiced_drop_pp": 1, "max_unpitched_growth_ms": 1})
        g = self.pair(noise, baseline, max_pitch_shift_st=2, max_contour_mae_st=4)
        self.assertIsNone(g["candidate"]["mean_median_hz"])
        self.assertEqual(g["paired"]["pitch_shift_st"]["n"], 0)
        self.assertEqual(g["failed_checks"], {"missing_contour_mae_st": 1, "missing_pitch_shift_st": 1})
        self.assertFalse(self.pair(noise, noise)["failed_checks"])

    def test_accumulated_silence_and_contextless_signal(self):
        x = tone(200, seconds=.4)
        cand = np.r_[x, mute(.18), x, mute(.18), x]
        g = self.pair(cand, np.r_[x, x, x], max_pause_ms=200, max_pause_total_growth_ms=300,
                      max_active_drop_pp=20, max_pause_edits=1)
        self.assertEqual(g["failed_checks"], {"max_pause_total_growth_ms": 1, "max_active_drop_pp": 1,
                                              "max_pause_edits": 1})
        self.assertAlmostEqual(g["paired"]["active_drop_pp"]["mean"], 100 * .36/1.56)
        edge = np.r_[tone(200, seconds=.02), mute(.48)]
        g = self.pair(edge, x, max_unpitched_growth_ms=300)
        self.assertEqual(g["failed_checks"], {"missing_unpitched_delta_ms": 1})

    def test_long_input_crosses_fft_batches(self):
        x = tone(153.6, seconds=8)
        g = self.pair(x, x, max_contour_mae_st=0, max_pitch_shift_st=0, max_pitch_span_change_st=0)
        self.assertEqual(g["failed_checks"], {})
        self.assertEqual(g["candidate"]["periodic_frames"], 396)
        self.assertAlmostEqual(g["candidate"]["mean_median_hz"], 153.6, delta=.1)
        self.assertEqual(g["paired"]["common_bins"]["mean"], 20.)

    def test_silent_constant_short_and_quiet_threshold(self):
        for x in (mute(1), np.full(RATE, .25), tone(200, gain=.0001)):
            g = self.pair(x, tone(200))
            self.assertEqual(g["failed_pairs"], 1)
            self.assertIsNone(g["paired"]["pitch_shift_st"]["mean"])
            json.dumps(g, allow_nan=False)
        self.assertIn("baseline_quiet", self.pair(tone(200), mute(1))["failed_checks"])
        g = self.pair(tone(200, seconds=.1), tone(200), max_pitch_shift_st=10)
        self.assertIn("missing_pitch_shift_st", g["failed_checks"])
        x = tone(200, gain=.007)
        self.assertEqual(self.pair(x, x)["candidate"]["quiet_clips"], 1)
        self.assertEqual(self.pair(x, x, signal_dbfs=-50)["candidate"]["quiet_clips"], 0)


    def test_original_waveform_consistency_including_tail(self):
        x = np.r_[mute(.12), tone(232., .6), mute(.28), tone(274., .42), mute(.07)]
        x[8000], x[8200] = -1., 1.
        write(self.c, x)
        seams = [1, 480, 8177, len(x)-1]
        legacy = waveform(self.c, seams)
        current = check._clip(self.c, seams)[0]
        for key in ("quiet", "constant", "audio_s", "clip_fraction", "leading_ms", "trailing_ms",
                    "pause_ms", "seams", "seam_step"):
            self.assertAlmostEqual(legacy[key], current[key])
        self.assertAlmostEqual(20*math.log10(legacy["rms"]), current["rms_dbfs"])
        self.assertEqual(current["contextual_seams"], 2)
        self.assertEqual(current["pause_total_ms"], 280.)

    def test_click_versus_large_normal_derivative(self):
        self.row["candidate"]["seams"] = [RATE]
        baseline = tone(200, seconds=2)
        cand = baseline.copy()
        cand[RATE] = .9
        g = self.pair(cand, baseline, max_seam_step=.5, max_seam_excess_db=12)
        self.assertGreater(g["candidate"]["max_seam_excess_db"], 30.)
        self.assertEqual(g["failed_checks"], {"max_seam_step": 1, "max_seam_excess_db": 1})
        fast = tone(4000, seconds=2, gain=.8)
        g = self.pair(fast, fast, max_seam_step=.5, max_seam_excess_db=12)
        self.assertEqual(g["failed_checks"], {"max_seam_step": 1})
        self.assertLess(g["candidate"]["max_seam_excess_db"], .1)
        g = self.pair(np.r_[tone(200, gain=.5), tone(200, gain=.05)], baseline,
                      max_seam_level_db=12, max_seam_excess_db=12)
        self.assertAlmostEqual(g["candidate"]["max_seam_level_db"], 20, delta=.01)
        self.assertEqual(g["failed_checks"], {"max_seam_level_db": 1})

    def test_missing_context_and_seams(self):
        x = tone(210)
        self.row["candidate"]["seams"] = [80, 9000]
        g = self.pair(x, x, max_seam_excess_db=100)
        self.assertEqual(g["failed_checks"], {"missing_seam_context": 1})
        self.assertEqual(g["candidate"]["contextual_seams"], 1)
        self.assertEqual(self.pair(x, x, max_seam_step=.5)["failed_pairs"], 0)
        self.row["candidate"]["seams"] = [8000, 8001]
        self.assertEqual(self.pair(x, x)["candidate"]["contextual_seams"], 0)
        del self.row["candidate"]["seams"]
        self.row["baseline"]["seams"] = [1240]
        self.assertRaises(ValueError, self.pair, x, x, max_seam_step=.5)
        for offsets in ([0], [-3], [RATE], [True], [1.], [42, 32], [32, 32], None,
                        list(range(1, 4098)), "32", {}):
            self.row["candidate"]["seams"] = offsets
            with self.subTest(invalid=str(offsets)[:20]):
                self.assertRaises(ValueError, self.pair, x, x)

    def test_strict_wav_and_redaction(self):
        x = tone(200)
        write(self.b, x)
        path = self.manifest_for()
        for kw in (dict(rate=16000), dict(channels=2)):
            write(self.c, x, **kw)
            self.assertRaises(ValueError, check.evaluate, path)
        write(self.c, x[:200])
        self.assertRaises(ValueError, check.evaluate, path)
        write(self.c, x)
        pcm = self.c.read_bytes()
        for offset, value in ((20, 3), (32, 4), (34, 12)):
            self.c.write_bytes(pcm[:offset] + struct.pack("<H", value) + pcm[offset+2:])
            self.assertRaises(ValueError, check.evaluate, path)
        extension = struct.pack("<HHI", 22, 16, 4) + bytes.fromhex("0100000000001000800000aa00389b71")
        extended = (b"RIFF" + struct.pack("<I", len(pcm)+16) + pcm[8:16]
                    + struct.pack("<IH", 40, 65534) + pcm[22:36] + extension + pcm[36:])
        self.c.write_bytes(extended)
        self.assertEqual(check.evaluate(path)["failed_pairs"], 0)
        self.c.write_bytes(extended[:38] + struct.pack("<H", 12) + extended[40:])
        self.assertRaises(ValueError, check.evaluate, path)
        write(self.c, x)
        self.c.write_bytes(self.c.read_bytes()[:-2])
        self.assertRaises(ValueError, check.evaluate, path)
        self.c.unlink()
        self.c.symlink_to(self.b)
        self.assertRaises(ValueError, check.evaluate, path)
        self.c.unlink()
        self.c.write_text("invalid")
        err = io.StringIO()
        with self.assertRaises(SystemExit) as exc, redirect_stderr(err):
            check.main([str(path)])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("row 1", err.getvalue())
        self.assertNotIn("private", err.getvalue())
        self.assertNotIn(str(self.tmp), err.getvalue())

    def test_missing_pairs_invalid_labels_and_duplicate_keys(self):
        x = tone(200)
        write(self.c, x)
        write(self.b, x)
        for change in (dict(id=" "), dict(language="private/name"), dict(baseline=None),
                       dict(baseline={"wav": 1}), dict(candidate=[]), dict(candidate=None)):
            self.assertRaises(ValueError, check.evaluate, self.manifest_for({**self.row, **change}))
        missing = dict(self.row)
        del missing["baseline"]
        self.assertRaises(ValueError, check.evaluate, self.manifest_for(missing))
        self.assertRaises(ValueError, check.evaluate, self.manifest_for(self.row, self.row))
        for invalid in ("", "\n", "[]", '{"id":"a","id":"b",' + json.dumps(self.row)[1:]):
            self.manifest.write_text(invalid)
            self.assertRaises(ValueError, check.evaluate, self.manifest)
        link = self.tmp / "index.link"
        link.symlink_to(self.manifest_for())
        self.assertRaises(ValueError, check.evaluate, link)

    def test_clip_counts_limits_and_privacy(self):
        x = tone(200)
        write(self.c, x)
        write(self.b, tone(150))
        third = self.tmp / "c3.wav"
        write(third, tone(150))
        matches = dict(self.row, id="second", candidate={"wav": third.name})
        extra = dict(matches, id="third", language="en")
        m = self.manifest_for(self.row, matches, extra)
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(check.main([str(m), "--max-pitch-shift-st", "3.5"]), 1)
        report = json.loads(stream.getvalue())
        self.assertEqual(report["clips"], 3)
        self.assertEqual(report["failed_pairs"], 1)
        self.assertFalse(report["quality_approved"])
        self.assertNotIn("private", stream.getvalue())
        self.assertNotIn(str(self.tmp), stream.getvalue())
        self.assertNotIn(third.name, stream.getvalue())
        zh, en = report["groups"]
        self.assertEqual(zh["clips"], 2)
        self.assertLess(zh["paired"]["pitch_shift_st"]["mean"], 3.5)
        self.assertGreater(zh["paired"]["pitch_shift_st"]["max"], 3.5)
        self.assertEqual(zh["failed_checks"], {"max_pitch_shift_st": 1})
        self.assertEqual(en["failed_pairs"], 0)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(check.main([str(m)]), 0)
        self.assertEqual(check.evaluate(m), check.evaluate(m))

    def test_one_unscored_pair_remains_visible(self):
        x = tone(160)
        write(self.c, x)
        write(self.b, x)
        other = self.tmp / "other.wav"
        write(other, tone(160, seconds=.1))
        row2 = dict(self.row, id="other", candidate={"wav": other.name})
        data = check.evaluate(self.manifest_for(self.row, row2), max_pitch_shift_st=3)
        g = data["groups"][0]
        self.assertEqual(g["paired"]["pitch_shift_st"]["n"], 1)
        self.assertEqual(g["candidate"]["pitch_clips"], 1)
        self.assertEqual(g["failed_checks"], {"missing_pitch_shift_st": 1})
        self.assertEqual(data["failed_pairs"], 1)

    def test_limit_validation(self):
        x = tone(160)
        write(self.c, x)
        write(self.b, x)
        m = self.manifest_for()
        for opts in (dict(signal_dbfs=-100), dict(fmin_hz=0), dict(fmax_hz=1800), dict(fmin_hz=610),
                     dict(fmin_hz=True), dict(min_pause_ms=50), dict(min_pause_ms=0),
                     dict(max_pause_edits=1.5), dict(max_seam_step=3), dict(max_voiced_drop_pp=101),
                     dict(max_level_change_db=math.nan), dict(max_contour_mae_st=math.inf),
                     dict(max_speed_change_pct=-1), dict(max_pause_ms=False), dict(unknown=1)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                check.evaluate(m, **opts)


if __name__ == "__main__":
    unittest.main()
