"""Build an experimental, label-free RC3 registered calibration order from prepared fit clips.

    python3 -IBS tools/short_calibration.py RUN/inputs --out NEW_DIR

Supply NEW_DIR/calibration.jsonl to the ordinary --calibration-manifest
option. Keep the original test order. This tool never approves a model or fit.
"""
import argparse
from collections import defaultdict, deque
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
import wave

RATE = 16000


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read_pcm(root, row):
    path = root / row["path"]
    need(not path.is_symlink(), "expected an ordinary fit WAV")
    with wave.open(str(path), "rb") as f:
        n = f.getnframes()
        need(f.getparams()[:3] == (1, 2, RATE) and 0 < n <= 30*RATE, "invalid prepared fit WAV")
        pcm = f.readframes(n+1)
    need(len(pcm) == n*2 and sha256(pcm).hexdigest() == row["pcm_sha256"], "fit WAV changed")
    return pcm


def scan(root):
    """Only test metadata is needed. Check the partition before opening each fit WAV."""
    meta = json.loads((root/"summary.json").read_bytes())
    need(meta["schema"] == "ascendvox-voice-table-1" and meta["purpose"] == "optimize"
         and meta["fit"] and meta["test"], "prepare independent fit and test rows with auto_inputs first")
    need(not (root/"audio").is_symlink(), "expected the prepared audio directory")
    ids, paths, pins, usable, indexes = set(), set(), set(), [], {}
    for role, file in (("test", "order.jsonl"), ("fit", "calibration.jsonl")):
        index = sha256()
        count = 0
        with (root/file).open("rb") as stream:
            for count, line in enumerate(stream, 1):
                index.update(line)
                row = json.loads(line)
                rid, path, pin = row["request_id"], row["path"], row["pcm_sha256"]
                need(re.fullmatch(r"audio/[0-9]{6,}\.wav", path) and re.fullmatch("[0-9a-f]{64}", pin)
                     and rid and row["language"], "expected a prepared order with PCM fingerprints")
                need(rid not in ids and path not in paths and pin not in pins,
                     "duplicate or overlapping fit and test rows")
                ids.add(rid)
                paths.add(path)
                pins.add(pin)
                if role == "fit":
                    pcm = read_pcm(root, row)
                    n = len(pcm)//2
                    if n >= 2*RATE and pcm != pcm[:2]*n:
                        usable.append(dict(row, samples=n))
        need(count == meta[role], "prepared order count changed")
        indexes[role] = index.hexdigest()
        if role == "test":
            test = pins.copy()
    return usable, test, pins, indexes


def fc1_groups(long, short):
    by_lang, pool = defaultdict(list), defaultdict(list)
    for row in long:
        by_lang[row["language"]].append([row])
    for row in short:
        pool[row["language"]].append(row)
    for lang, clips in pool.items():
        groups = by_lang[lang]
        q = deque(sorted(clips, key=lambda r: r["samples"]))
        # A pair needs one member over 2 s. Match it to the shortest remaining
        # clip and lead with the longer one to preserve real online prefixes.
        while len(groups) < 20 and len(q) >= 2:
            if q[-1]["samples"] > 2*RATE:
                groups.append([q.pop(), q.popleft()])
            elif len(q) >= 3:
                groups.append([q.pop(), q.pop(), q.pop()])
            else:
                break
    # Prefer intact recordings, then pairs, then triples. Restore the native
    # sorted-language round robin after selecting the twenty least costly rows.
    choices = [(i, lang, group) for lang, groups in sorted(by_lang.items())
               for i, group in enumerate(groups[:20])]
    choices.sort(key=lambda x: (len(x[2]), x[0]))
    selected = [group for _, _, group in sorted(choices[:20])]
    # Short144 consumes 1/2/3/4 s in rotation. Match the hardest prefixes
    # first, moving whole groups only within a language. All starts cover 2 s.
    free = list(range(len(selected)))
    for seconds in (4, 3):
        for i in range(seconds-1, len(selected), 4):
            lang = selected[i][0]["language"]
            for j in [i, *free]:
                first = selected[j][0]
                if first["language"] == lang and first["samples"] >= seconds*RATE:
                    selected[i], selected[j] = selected[j], selected[i]
                    free.remove(i)
                    break
    return selected


def select(usable, *, optional=False):
    short = [r for r in usable if r["samples"] <= 4*RATE]
    long = [r for r in usable if r["samples"] > 4*RATE]
    if optional and len(short) < 24:
        return None
    need(len(short) >= 24, "need 24 distinct nonconstant 2–4 s fit clips for warm and parity")
    # With language-sorted folders the first 24 can exhaust an entire
    # language. Rotate both FC1 and controls when building multilingual joins.
    multi = len(long) < 20 and len({r["language"] for r in short}) > 1
    for available in ([short] if multi else [short[24:], short]):
        groups = fc1_groups(long, available)
        used = {r["request_id"] for group in groups for r in group}
        controls = [r for r in short if r["request_id"] not in used]
        if multi:
            by_lang = defaultdict(list)
            for r in controls:
                by_lang[r["language"]].append(r)
            controls = [r for _, _, r in sorted((i, lang, r) for lang, rows in by_lang.items()
                                                for i, r in enumerate(rows[:24]))]
        if len(groups) == 20 and len(controls) >= 24:
            return [("warm" if i < 16 else "parity", [r]) for i, r in enumerate(controls[:24])] + [
                ("fc1", group) for group in groups]
    if optional:
        return None
    raise ValueError("need more independent fit clips for 20 same-language FC1 groups over 4 s "
                     "and 24 intact controls (two exact 2 s clips are insufficient)")


def prepare(inputs, out, *, optional=False):
    root = Path(inputs).resolve(strict=True)
    out = Path(out).absolute()
    need(not out.exists() and not out.is_symlink() and not out.resolve().is_relative_to(root),
         "choose a fresh output directory outside the prepared inputs")
    usable, test, pins, indexes = scan(root)
    plan = select(usable, optional=optional)
    if plan is None:
        return None
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)/"order"
        folder.mkdir(mode=0o700)
        joined = sources = 0
        crossings = []
        with (folder/"calibration.jsonl").open("x") as manifest, (folder/"sources.jsonl").open("x") as log:
            for i, (role, group) in enumerate(plan):
                pcm = b"".join(read_pcm(root, r) for r in group)
                pin = sha256(pcm).hexdigest()
                if role == "fc1":
                    # short144 uses 1, 2, 3, 4 s cyclically. DHI uses the entire WAV.
                    prefix = pcm[:2*RATE*(1+i%4)]
                    need(sha256(prefix).hexdigest() not in test, "FC1 prefix matches test PCM")
                    if len(prefix) > 2*group[0]["samples"]:
                        crossings.append(i-24)
                derived = len(group) > 1
                if derived:
                    need(pin not in pins, "joined PCM duplicates a fit or test recording")
                    pins.add(pin)
                    joined += 1
                name = f"{role}-{i:02d}.wav"
                with wave.open(str(folder/name), "wb") as audio:
                    audio.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                    audio.writeframes(pcm)
                row = dict(request_id=f"fit-{i:02d}", language=group[0]["language"], path=name, pcm_sha256=pin)
                print(json.dumps(row), file=manifest)
                parts, offset = [], 0
                for r in group:
                    end = offset + r["samples"]
                    parts.append(dict(request_id=r["request_id"], path=r["path"], pcm_sha256=r["pcm_sha256"],
                                      start_sample=offset, end_sample=end))
                    offset = end
                sources += len(parts)
                print(json.dumps(dict(row, role=role, samples=offset, sources=parts,
                                      method="derived_concat" if derived else "original")), file=log)
        report = dict(experimental=True, rate_hz=RATE, warm=16, parity=8, fc1=20, derived_fc1=joined,
                      fit_sources=sources, input_sha256=indexes, short144_splice_indices=crossings,
                      manifest_sha256=sha256((folder/"calibration.jsonl").read_bytes()).hexdigest(),
                      sources_sha256=sha256((folder/"sources.jsonl").read_bytes()).hexdigest())
        (folder/"summary.json").write_text(json.dumps(report)+"\n")
        folder.rename(out)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        print(json.dumps(dict(prepare(args.inputs, args.out), manifest=str(args.out/"calibration.jsonl"))))
    except (OSError, EOFError, wave.Error, KeyError, TypeError, ValueError) as exc:
        p.error(str(exc))
