"""Allow the same legacy imports in a source tree and a flattened runtime."""
from pathlib import Path
import sys

APP = Path(__file__).resolve().parent
PACKAGES = APP if (APP / "core/contract.py").is_file() else APP.parent
if not (PACKAGES / "core/contract.py").is_file():
    raise ImportError("AscendVox framework packages missing from this checkout or runtime")
if str(PACKAGES) not in sys.path:
    sys.path.insert(0, str(PACKAGES))
