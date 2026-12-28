"""Offline paired 24 kHz WAV diagnostics for timing, periodicity, pitch and synthesis boundaries."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import struct
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.tts_quality import RATE, FULL, QUIET_POWER
from models.cosyvoice2.requests import decode_request
from tools.cv2_speaker_check import _read, _wav_bytes

try:
    import numpy as np
except ImportError:
    np = None

HOP = RATE // 50
MS = 1000 / RATE
YIN_CUTOFF = .18
PAUSE_TOLERANCE = .10
MIN_PERIODIC = 5


def _runs(mask):
    """Return the half-open frame intervals on which mask is true."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _periods(frames, lag):
    """YIN cumulative mean normalized differences, evaluated in fixed-size batches."""
    width = 2 * lag
    nfft = 1 << (frames.shape[1] - 1).bit_length()
    # For delay <= lag, the first width samples never wrap in the circular correlation.
    cross = np.fft.irfft(np.fft.rfft(frames, nfft) * np.fft.rfft(frames[:, :width], nfft).conj(),
                         nfft)[:, :lag + 1]
    sums = np.pad(np.cumsum(frames * frames, axis=1), ((0, 0), (1, 0)))
    diff = np.maximum(0., sums[:, width:width+1] + sums[:, width:] - sums[:, :lag+1] - 2*cross)
    running = np.cumsum(diff[:, 1:], axis=1)
    cmnd = np.ones_like(diff)
    np.divide(diff[:, 1:] * np.arange(1, lag + 1), running, out=cmnd[:, 1:], where=running > 0)
    # Look for the first convincing dip, even above the requested pitch ceiling.
    # Searching inside the band only can label a high tone as a multiple of its period.
    dips = ((cmnd[:, 2:-1] < YIN_CUTOFF) & (cmnd[:, 2:-1] < cmnd[:, 1:-2])
            & (cmnd[:, 2:-1] <= cmnd[:, 3:]))
    i = np.arange(len(frames))
    k = dips.argmax(axis=1) + 2
    # A strong second/third harmonic may give a premature dip. Demand a substantial
    # improvement before lengthening the period, to preserve clean high-register tones.
    first = k.copy()
    for multiplier in (2, 3):
        nearby = (first[:, None]*multiplier + np.arange(-2, 3)).clip(2, lag-1)
        best = np.argmin(cmnd[i[:, None], nearby], axis=1)
        alt = nearby[i, best]
        q, other = cmnd[i, k], cmnd[i, alt]
        better = (dips[i, alt-2] & (other < .3*q) & (q-other > .015) & (alt > k)
                  & (np.abs(alt - first*multiplier) <= 2))
        k = np.where(better, alt, k)
    left, mid, right = diff[i, k-1], diff[i, k], diff[i, k+1]
    bend = left + right - 2*mid
    offset = np.divide(.5*(left-right), bend, out=np.zeros_like(left), where=bend > 0)
    return np.where(dips.any(axis=1), k + offset.clip(-.5, .5), np.nan)


def _pitch(x, active, low, high):
    """No interpolation across unvoiced frames, silences or incomplete analysis windows."""
    lag = math.ceil(RATE / low) + 1
    starts = np.arange(len(active)) * HOP + HOP // 2 - 3 * lag // 2
    eligible = active & (starts >= 0) & (starts + 3*lag <= len(x))
    hz = np.full(len(active), np.nan)
    selected = np.flatnonzero(eligible)
    for j in range(0, len(selected), 128):
        idx = selected[j:j+128]
        frames = x[starts[idx, None] + np.arange(3 * lag)]
        frames -= frames.mean(axis=1, keepdims=True)
        freq = RATE / _periods(frames, lag)
        valid = (freq >= low * .999) & (freq <= high * 1.001)
        hz[idx[valid]] = freq[valid].clip(low, high)
    return hz, eligible


def _seams(x, seams):
    if (type(seams) is not list or len(seams) > 4096
            or any(type(i) is not int or not 0 < i < len(x) for i in seams)
            or seams != sorted(set(seams))):
        raise ValueError("invalid synthesis boundaries")
    steps, excess, levels = [], [], []
    bounds = [0, *seams, len(x)]
    for left, i, right in zip(bounds, bounds[1:], bounds[2:]):
        step = abs(float(x[i] - x[i-1]))
        steps.append(step / FULL)
        # Never use the boundary under test (or another boundary) in local differences.
        a, b = x[max(left, i-HOP):i], x[i:min(right, i+HOP)]
        if min(len(a), len(b)) < HOP // 4:
            continue
        local = max(1., *(float(np.percentile(np.abs(np.diff(v)), 95)) for v in (a, b)))
        excess.append(20 * math.log10(max(1., step/local)))
        rms = [max(1., math.sqrt(float(np.mean(v*v)))) for v in (a, b)]
        levels.append(abs(20 * math.log10(rms[1]/rms[0])))
    return dict(seams=len(steps), contextual_seams=len(excess), seam_step=max(steps, default=None),
                seam_excess_db=max(excess, default=None), seam_level_db=max(levels, default=None))


def _samples(path):
    data, size = _wav_bytes(path)
    # RIFF and the unique data chunk were checked above. A two-byte sample container
    # may hold fewer than 16 valid bits, so inspect the actual format fields as well.
    offset, fmt, start = 12, False, None
    while offset < len(data):
        kind, length = struct.unpack_from("<4sI", data, offset)
        offset += 8
        if kind == b"fmt ":
            if fmt or length < 16:
                raise ValueError("missing or duplicate audio format")
            tag, channels, rate, byte_rate, block, bits = struct.unpack_from("<HHIIHH", data, offset)
            pcm = tag == 1 or (tag == 65534 and length == 40
                              and struct.unpack_from("<HH", data, offset+16) == (22, 16)
                              and data[offset+24:offset+40] == bytes.fromhex("0100000000001000800000aa00389b71"))
            if not pcm or (channels, rate, byte_rate, block, bits) != (1, RATE, RATE*2, 2, 16):
                raise ValueError("expected 24 kHz mono PCM16")
            fmt = True
        elif kind == b"data" and fmt:
            start = offset
        offset += length + length % 2
    if start is None or size % 2 or not RATE // 10 <= size//2 <= 300 * RATE:
        raise ValueError("invalid sample count")
    # Float64 exactly represents every 20 ms PCM16 sum of squares and avoids int16 wrap.
    return np.frombuffer(data, dtype="<i2", count=size//2, offset=start).astype(np.float64)


def _level(energy, count):
    return 10 * math.log10(float(energy) / (count * FULL**2)) if count and energy else None


def _clip(path, seams, *, low=50, high=600, dbfs=-45, pause_ms=160):
    x = _samples(path)
    n = len(x)
    joins = _seams(x, seams)
    # Match evaluation.tts_quality's window grid, comparison convention and short tail exactly.
    start = np.arange(0, n, HOP)
    end = np.minimum(start + HOP, n)
    samples = end-start
    energy = np.add.reduceat(x*x, start)
    threshold = QUIET_POWER if dbfs == -45 else FULL**2 * 10**(dbfs/10)
    active = energy >= threshold * samples
    active_count = int(samples[active].sum())
    on = np.flatnonzero(active)
    leading = int(start[on[0]]) if len(on) else n
    trailing = int(n - end[on[-1]]) if len(on) else n
    # Express both pause anchors and pitch positions on the same non-quiet sample axis.
    through = np.cumsum(active * samples)
    longest = 0
    pauses = []
    for a, b in _runs(~active):
        if a == 0 or b == len(active):
            continue
        width = int(start[b] - start[a])
        longest = max(width, longest)
        if width * MS >= pause_ms:
            pauses.append((float(through[a]) / active_count, width * MS))

    hz, eligible = _pitch(x, active, low, high)
    ok = np.isfinite(hz)
    periodic = int(ok.sum())
    possible = int(eligible.sum())
    missing = max((int(end[b-1] - start[a]) for a, b in _runs(eligible & ~ok)), default=0)
    positions = (through[ok] - samples[ok]/2) / max(active_count, 1)
    st = 12 * np.log2(hz[ok])
    center = float(np.median(st)) if periodic >= MIN_PERIODIC else None
    row = dict(audio_s=n/RATE, active_s=active_count/RATE, active_pct=100*active_count/n, quiet=not active_count,
               constant=bool(x.min() == x.max()), clip_fraction=float(np.mean((x == -FULL) | (x == FULL-1))),
               rms_dbfs=_level(energy.sum(), n), active_dbfs=_level(energy[active].sum(), active_count),
               leading_ms=leading*MS, trailing_ms=trailing*MS, pause_ms=longest*MS, pauses=len(pauses),
               pause_total_ms=sum(p[1] for p in pauses), eligible_frames=possible, periodic_frames=periodic,
               voiced_pct=100*periodic/possible if possible else None,
               unpitched_ms=MS*missing if possible else None,
               median_hz=2**(center/12) if center is not None else None,
               pitch_span_st=float(np.ptp(np.percentile(st, [10, 90]))) if center is not None else None,
               **joins)
    return row, pauses, (positions, st, center)


def _anchors(candidate, baseline):
    """Ordered one-to-one matches within a fixed fraction of active duration."""
    i = j = 0
    shifts, widths = [], []
    while i < len(candidate) and j < len(baseline):
        delta = candidate[i][0] - baseline[j][0]
        if abs(delta) <= PAUSE_TOLERANCE + 1e-12:
            shifts.append(abs(delta))
            widths.append(abs(candidate[i][1] - baseline[j][1]))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    hits = len(shifts)
    return dict(matched_pauses=hits, added_pauses=len(candidate)-hits, missing_pauses=len(baseline)-hits,
                pause_edits=len(candidate)+len(baseline)-2*hits,
                max_matched_pause_change_ms=max(widths, default=None),
                max_pause_shift_pp=100*max(shifts) if hits else None)


def _contour(candidate, baseline):
    """Separate a shift of the whole register from changes in the shape of the contour."""
    count = min(20, len(candidate[0])//2, len(baseline[0])//2)
    if count < 4:
        return dict(contour_bins=0, common_bins=0, contour_mae_st=None)

    def bins(track):
        position, st, center = track
        indices = np.minimum((position*count).astype(int), count-1)
        return {k: float(np.median(st[indices == k])) - center for k in np.unique(indices)}

    c, b = bins(candidate), bins(baseline)
    common = c.keys() & b.keys()
    errors = [abs(c[k]-b[k]) for k in common]
    mae = math.fsum(errors)/len(common) if len(common) >= max(4, math.ceil(count/2)) else None
    return dict(contour_bins=count, common_bins=len(common), contour_mae_st=mae)


def _compare(candidate, baseline):
    c, cp, ct = candidate
    b, bp, bt = baseline

    def diff(key):
        return c[key] - b[key] if c[key] is not None and b[key] is not None else None

    active_rate = 100*(b["active_s"]/c["active_s"]-1) if c["active_s"] and b["active_s"] else None
    return dict(duration_delta_pct=100*(c["audio_s"]/b["audio_s"]-1),
                speed_delta_pct=100*(b["audio_s"]/c["audio_s"]-1),
                active_speed_delta_pct=active_rate, active_drop_pp=b["active_pct"]-c["active_pct"],
                level_delta_db=diff("active_dbfs"), leading_delta_ms=diff("leading_ms"),
                trailing_delta_ms=diff("trailing_ms"),
                edge_growth_ms=max(0., diff("leading_ms"), diff("trailing_ms")),
                pause_delta_ms=diff("pause_ms"), pause_total_delta_ms=diff("pause_total_ms"),
                unpitched_delta_ms=diff("unpitched_ms"),
                voiced_drop_pp=b["voiced_pct"]-c["voiced_pct"] if diff("voiced_pct") is not None else None,
                pitch_shift_st=ct[2]-bt[2] if None not in (ct[2], bt[2]) else None,
                pitch_span_delta_st=diff("pitch_span_st"), **_anchors(cp, bp), **_contour(ct, bt))


# Command-line limit -> (observation, field, compare absolute magnitude, largest legal limit).
_LIMITS = {
    "max_duration_change_pct": ("paired", "duration_delta_pct", True, math.inf),
    "max_speed_change_pct": ("paired", "speed_delta_pct", True, math.inf),
    "max_active_speed_change_pct": ("paired", "active_speed_delta_pct", True, math.inf),
    "max_active_drop_pp": ("paired", "active_drop_pp", False, 100),
    "max_level_change_db": ("paired", "level_delta_db", True, math.inf),
    "max_edge_growth_ms": ("paired", "edge_growth_ms", False, math.inf),
    "max_pause_ms": ("candidate", "pause_ms", False, math.inf),
    "max_pause_growth_ms": ("paired", "pause_delta_ms", False, math.inf),
    "max_pause_total_growth_ms": ("paired", "pause_total_delta_ms", False, math.inf),
    "max_pause_edits": ("paired", "pause_edits", False, math.inf),
    "max_unpitched_growth_ms": ("paired", "unpitched_delta_ms", False, math.inf),
    "max_voiced_drop_pp": ("paired", "voiced_drop_pp", False, 100),
    "max_pitch_shift_st": ("paired", "pitch_shift_st", True, math.inf),
    "max_pitch_span_change_st": ("paired", "pitch_span_delta_st", True, math.inf),
    "max_contour_mae_st": ("paired", "contour_mae_st", False, math.inf),
    "max_clip_fraction": ("candidate", "clip_fraction", False, 1),
    "max_seam_step": ("candidate", "seam_step", False, 2),
    "max_seam_excess_db": ("candidate", "seam_excess_db", False, math.inf),
    "max_seam_level_db": ("candidate", "seam_level_db", False, math.inf),
}


def _failures(obs, limits):
    failed = [side+"_"+key for side in ("candidate", "baseline") for key in ("quiet", "constant")
              if obs[side][key]]
    for flag, limit in limits.items():
        source, key, absolute, _ = _LIMITS[flag]
        values = obs[source]
        if key.startswith("seam_") and not values["seams"]:
            raise ValueError("missing candidate boundaries")
        if key in ("seam_excess_db", "seam_level_db") and values["seams"] != values["contextual_seams"]:
            failed.append("missing_seam_context")
        elif values[key] is None:
            failed.append("missing_" + key)
        elif (abs(values[key]) if absolute else values[key]) > limit:
            failed.append(flag)
    return sorted(set(failed))


def _summary(rows):
    def valid(key):
        return [r[key] for r in rows if r[key] is not None]

    totals = {k: sum(r[k] for r in rows) for k in ("audio_s", "active_s", "pauses", "pause_total_ms", "seams",
                                                    "contextual_seams", "eligible_frames", "periodic_frames")}
    totals.update(quiet_clips=sum(r["quiet"] for r in rows), constant_clips=sum(r["constant"] for r in rows),
                  pitch_clips=len(valid("median_hz")), seam_clips=sum(r["seams"] > 0 for r in rows))
    for k in ("rms_dbfs", "active_dbfs", "active_pct", "median_hz", "pitch_span_st", "voiced_pct"):
        items = valid(k)
        totals["mean_"+k] = math.fsum(items)/len(items) if items else None
    for k in ("leading_ms", "trailing_ms", "pause_ms", "unpitched_ms", "clip_fraction", "seam_step",
              "seam_excess_db", "seam_level_db"):
        totals["max_"+k] = max(valid(k), default=None)
    return totals


def _group(lang, rows):
    pairs = [row["paired"] for row in rows]
    stats = {}
    for k in pairs[0]:
        v = [p[k] for p in pairs if p[k] is not None]
        stats[k] = dict(n=len(v), mean=math.fsum(v)/len(v) if v else None,
                        min=min(v, default=None), max=max(v, default=None))
    failures = Counter(k for row in rows for k in row["failed"])
    return dict(language=lang, clips=len(pairs), candidate=_summary([r["candidate"] for r in rows]),
                baseline=_summary([r["baseline"] for r in rows]), paired=stats,
                failed_pairs=sum(bool(r["failed"]) for r in rows), failed_checks=dict(sorted(failures.items())))


def evaluate(manifest, *, fmin_hz=50, fmax_hz=600, signal_dbfs=-45, min_pause_ms=160, **thresholds):
    if np is None:
        raise ImportError("NumPy is required for prosody diagnostics")
    if (not all(type(v) in (float, int) and math.isfinite(v) for v in (fmin_hz, fmax_hz, signal_dbfs))
            or not 40 <= fmin_hz < fmax_hz <= 1000 or not -90 <= signal_dbfs <= -10
            or type(min_pause_ms) is not int or not 20 <= min_pause_ms <= 5000 or min_pause_ms % 20):
        raise ValueError("invalid analysis settings")
    limits = {k: v for k, v in thresholds.items() if v is not None}
    if (thresholds.keys() - _LIMITS.keys() or any(type(v) not in (float, int) or not math.isfinite(v)
            or not 0 <= v <= _LIMITS[k][3] for k, v in limits.items())
            or type(limits.get("max_pause_edits", 0)) is not int):
        raise ValueError("invalid prosody thresholds")
    path = Path(manifest)
    try:
        lines = _read(path, 8 << 20).splitlines()
    except (OSError, ValueError, RuntimeError):
        raise ValueError("missing, empty or unsafe manifest") from None
    groups, seen = defaultdict(list), set()
    for i, line in enumerate(lines, 1):
        try:
            row = decode_request(line)
            name, lang = row["id"], row["language"]
            if (type(name) is not str or not name.strip() or name in seen or type(lang) is not str
                    or not re.fullmatch("[a-z]{2,3}(?:-[a-zA-Z0-9]{2,8}){0,2}", lang)):
                raise ValueError
            seen.add(name)
            clips = []
            for side in ("candidate", "baseline"):
                sample = row[side]
                clips.append(_clip(path.parent / sample["wav"], sample.get("seams", []),
                                   low=fmin_hz, high=fmax_hz, dbfs=signal_dbfs, pause_ms=min_pause_ms))
            obs = dict(candidate=clips[0][0], baseline=clips[1][0], paired=_compare(*clips))
            obs["failed"] = _failures(obs, limits)
            groups[lang].append(obs)
        except (KeyError, IndexError, ValueError, AttributeError, TypeError, OSError, EOFError,
                RuntimeError, OverflowError, struct.error):
            raise ValueError(f"invalid pair, WAV or required boundary on row {i}") from None
    if not groups:
        raise ValueError("empty manifest")
    results = [_group(lang, rows) for lang, rows in groups.items()]
    settings = dict(sample_rate=RATE, hop_ms=20, fmin_hz=fmin_hz, fmax_hz=fmax_hz, yin_cutoff=YIN_CUTOFF,
                    signal_dbfs=signal_dbfs, min_pause_ms=min_pause_ms, pause_tolerance=PAUSE_TOLERANCE,
                    min_periodic_frames=MIN_PERIODIC)
    return dict(schema="cv2-prosody-v1", quality_approved=False, clips=len(seen), settings=settings,
                thresholds=limits, groups=results, failed_pairs=sum(g["failed_pairs"] for g in results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fmin-hz", type=float, default=50)
    parser.add_argument("--fmax-hz", type=float, default=600)
    parser.add_argument("--signal-dbfs", type=float, default=-45)
    parser.add_argument("--min-pause-ms", type=int, default=160)
    for key in _LIMITS:
        parser.add_argument("--"+key.replace("_", "-"), type=int if key == "max_pause_edits" else float)
    args = vars(parser.parse_args(argv))
    start = perf_counter()
    try:
        result = evaluate(**args)
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))
    result.update(numpy=np.__version__, evaluation_s=perf_counter()-start)
    print(json.dumps(result, allow_nan=False, indent=2))
    return int(result["failed_pairs"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
