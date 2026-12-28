"""Protect the immutable application in a checkout and a flattened distribution."""
from pathlib import Path

_PACKAGES = Path(__file__).resolve().parents[1]
_APPLICATION = _PACKAGES if (_PACKAGES / "av_paths.py").is_file() else _PACKAGES / "app"


def external_output(directory):
    """Resolve parent aliases once. Use the returned path for mkdir and publication."""
    path = Path(directory).resolve()
    if path.is_relative_to(_APPLICATION):
        raise ValueError("keep outputs outside the immutable application directory")
    return path
