"""Validate the shared source map and compose only the requested runtime inventories.

The legacy Whisper inventory lives under app/ because the accelerator verifies
it there. Other models can pin their own subset without changing Whisper's ID.
This module uses no model package and never enumerates developer directories.
"""
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re


def _path(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_./+-]+", name):
        raise ValueError(f"invalid build path: {name!r}")
    p = PurePosixPath(name)
    if not p.parts or p.is_absolute() or ".." in p.parts or name != p.as_posix():
        raise ValueError("unsafe build path: " + name)
    return name


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate target: " + key)
        result[key] = value
    return result


def _read(path):
    if not path.is_file() or path.resolve(strict=True) != path or path.stat().st_size > 1024**2:
        raise ValueError("missing, linked or oversized inventory: " + path.name)
    return path.read_bytes()


def read_layout(path, *, targets=None):
    """Read the full native map or the requested SDK projection only."""
    layout = json.loads(_read(path), object_pairs_hook=_unique)
    if not isinstance(layout, dict) or not layout:
        raise ValueError("expected a nonempty source map")
    return {_path(target): _path(source) for target, source in layout.items()
            if targets is None or target in targets}


def read_pins(path):
    def rows():
        for line in _read(path).decode("ascii").splitlines():
            pin, sep, name = line.partition("  ")
            if not sep or not re.fullmatch("[0-9a-f]{64}", pin):
                raise ValueError("invalid checksum in " + path.name)
            yield _path(name), pin

    pins = _unique(rows())
    if not pins:
        raise ValueError("empty inventory: " + path.name)
    return pins


def compose(*profiles):
    """Join target -> (source, sha256) maps. No last-writer-wins collisions."""
    output, spellings = {}, {}
    for profile in profiles:
        for target, (source, pin) in profile.items():
            _path(target)
            _path(source)
            if not re.fullmatch("[0-9a-f]{64}", pin):
                raise ValueError("invalid checksum for " + target)
            if spellings.setdefault(target.casefold(), target) != target:
                raise ValueError("ambiguous target case: " + target)
            if output.setdefault(target, (source, pin)) != (source, pin):
                raise ValueError("conflicting source or content for " + target)
    for name in output:
        if any(str(p).casefold() in spellings for p in PurePosixPath(name).parents):
            raise ValueError("file/directory collision: " + name)
    return output


def verify_profiles(root, layout, inventories):
    """Check every mapped source, including private overlays of shared paths.

    Unmapped legacy app paths (including separate upstream inputs) are checked
    by stage_runtime. All newer inventories must consist of mapped paths only.
    """
    maps = []
    for family, pins in inventories.items():
        if family != "whisper" and not pins.keys() <= layout.keys():
            raise ValueError("unmapped runtime file for " + family)
        maps.append({k: (layout[k], v) for k, v in pins.items() if k in layout})
    joined = compose(*maps)
    if joined.keys() != layout.keys():
        raise ValueError("unowned layout entries: " + ", ".join(sorted(layout.keys() - joined.keys())))
    for target, (source, pin) in joined.items():
        path = root / source
        if (not path.is_file() or path.resolve(strict=True) != path
                or sha256(path.read_bytes()).hexdigest() != pin):
            raise ValueError("unverified runtime source: " + source)
    return joined
