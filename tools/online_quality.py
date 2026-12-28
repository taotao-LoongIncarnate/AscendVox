"""Optional private quality sidecar for continuous recording replays. No text is persisted."""
from __future__ import annotations

from pathlib import Path
import sys
from threading import Lock

from evaluation.wer import words
from model_shape import canonical, digest, identity, require
from whisper_eval.plan import labels, records
from whisper_eval.score import errors

SCHEMA = "whisper-reply-counts-v1"
FILE = "reply-counts.jsonl"
MAX_VARIANTS = 4
MAX_BYTES = 8 << 20
ROOT = Path(__file__).resolve().parents[1]


def recipe(root, label_pin):
    names = ("online_quality.py", "whisper_eval/score.py", "whisper_eval/plan.py", "whisper_eval/long_form.py")
    files = [root / "tools" / name for name in names]
    require(all(f.is_file() and not f.is_symlink() for f in files), "missing quality measurement tools")
    return dict(schema=SCHEMA, labels_sha256=label_pin, tools_sha256=identity([digest(f) for f in files]),
                max_variants_per_input=MAX_VARIANTS, max_variant_bytes=MAX_BYTES)


def annotations(path, signed):
    return labels(path, [dict(request_id=r[1], language=r[2]) for r in signed])


def counts(ref, text, serial_text):
    """Count real edits, never infer them from a signature difference."""
    normalized = words(text)
    baseline = normalized if serial_text == text else words(serial_text)
    we, ce = errors(tuple(ref), text)
    return dict(word_errors=we, char_errors=ce, hyp_words=len(normalized), hyp_chars=len("".join(normalized)),
                text_same=text == serial_text, words_same=normalized == baseline,
                chars_same="".join(normalized) == "".join(baseline))


class Capture:
    def __init__(self, path, signed, baseline):
        pin, self.refs = annotations(path, signed)
        self.request = recipe(ROOT, pin)
        self.path = path
        self.baseline = baseline
        self.extra = {}
        self.retained = 0
        self.lock = Lock()

    def observe(self, index, signature, text):
        # Called after validation and arrival timing. The usual matching
        # reply only needs a comparison of two already-computed signatures.
        if signature == self.baseline[index]:
            return
        with self.lock:
            bucket = self.extra.get(index, {})
            if signature in bucket or len(bucket) >= MAX_VARIANTS:
                return
            size = sys.getsizeof(text)
            if self.retained + size <= MAX_BYTES:
                self.extra.setdefault(index, {})[signature] = text
                self.retained += size

    def finish(self, root, reference, events, signatures):
        """After drain, bind every scheduled position including failed and overflow rows."""
        require(recipe(ROOT, digest(self.path)) == self.request, "quality inputs changed")
        originals = []
        for row, expected in zip(records(reference / "outputs/000.jsonl"), self.baseline, strict=True):
            require(identity([row["tokens"], row["text"]]) == expected, "reference changed")
            originals.append(row["text"])
        cache, limited, scored = {}, 0, 0
        with (root / FILE).open("xb") as stream:
            for slot, (event, sig) in enumerate(zip(events, signatures, strict=True)):
                k = event["index"]
                if event["error"] is not None:
                    sig = None
                else:
                    require(sig is not None, "missing successful replay signature")
                result = None
                if sig is not None:
                    text = originals[k] if sig == self.baseline[k] else self.extra.get(k, {}).get(sig)
                    if text is None:
                        limited += 1
                    else:
                        if (k, sig) not in cache:
                            cache[k, sig] = counts(self.refs[k], text, originals[k])
                        result = cache[k, sig]
                        scored += 1
                stream.write(canonical(dict(slot=slot, index=k, signature=sig, counts=result)) + b"\n")
        self.extra.clear()
        return dict(state="limited" if limited else "complete", slots=len(events), scored=scored,
                    retention_limited=limited, file_sha256=digest(root / FILE))
