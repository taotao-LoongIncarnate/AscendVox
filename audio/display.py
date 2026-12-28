"""Optional script conversion for captions. Decoder text, words and token IDs stay separate."""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from importlib import metadata, util
from pathlib import Path

BACKEND = "opencc-python-reimplemented"
VERSION = "0.1.7"
MODES = {"zh-Hans": "t2s", "zh-Hant": "s2t"}
VARIANTS = ("original", *MODES)


@lru_cache(maxsize=2)
def _converter(variant):
    # Multiple unrelated distributions use this import name. Check the
    # installation before importing and use only fixed bundled dictionaries.
    try:
        dist = metadata.distribution(BACKEND)
    except metadata.PackageNotFoundError as exc:
        raise ValueError(f"install {BACKEND}=={VERSION} to render Chinese variants") from exc
    spec = util.find_spec("opencc")
    expected = Path(dist.locate_file("opencc/__init__.py"))
    if (dist.version != VERSION or not spec or not spec.origin or
            Path(spec.origin).resolve() != expected.resolve() or not expected.is_file()):
        raise ValueError("unexpected OpenCC installation, use the locked package in an isolated environment")
    from opencc import OpenCC
    return OpenCC(MODES[variant])


def convert_chinese(text, variant):
    """Convert a complete Chinese phrase, retaining punctuation and embedded whitespace."""
    if not isinstance(text, str) or variant not in VARIANTS:
        raise ValueError("expected text and a supported display variant")
    if variant == "original":
        return text
    return _converter(variant).convert(text)


def display_segments(segments, *, variant="original", language=None):
    """Yield new, timed segment views. Never copy word positions onto converted text."""
    if variant not in VARIANTS:
        raise ValueError("expected original, zh-Hans or zh-Hant")
    for n, segment in enumerate(segments):
        def value(field, default=None):
            if isinstance(segment, Mapping):
                return segment.get(field, default)
            return getattr(segment, field, default)
        text = value("text")
        if not isinstance(text, str):
            raise ValueError("segment text must be a string")
        lang = value("language") or language
        shown = convert_chinese(text,variant) if lang in ("zh","yue") else text
        yield dict(index=n, start=value("start"), end=value("end"), language=lang,
                   text=shown, changed=shown != text)
