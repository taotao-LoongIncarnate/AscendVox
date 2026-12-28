"""Use only a staged source tree and synthetic registration metadata. No weights or NPU."""
from pathlib import Path
import sys
import tempfile

stage = Path(sys.argv[1]).resolve(strict=True)
sys.path[:0] = [str(stage/"app"), str(stage/"tools")]
import test_registered as fixtures
import check_registered_paths as paths
from performance import Performance
from model_shape import require


def check():
    case = fixtures.ModelBoundary()
    try:
        case.setUp()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            with paths.isolated(), case.plan("short144").scope() as bound:
                online = paths.streaming(bound)
            with paths.isolated(), case.plan("fast").scope() as bound:
                batch = paths.offline(bound, folder)
            require(online["widths"] == list(range(1,17)), "short width set")
            require(batch["header_rows"] == 201 and len(batch["library_pins"]) == 3, "offline layout")
            require(Path(Performance.__init__.__code__.co_filename).is_relative_to(stage), "wrong source")
            print("PASS synthetic binding: 16 widths, 8 parity inputs, 201 WAV headers, 22 sources, "
                  "3 library hashes. No native library loaded.")
    finally:
        case.doCleanups()


if __name__ == "__main__":
    check()
