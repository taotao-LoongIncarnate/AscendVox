"""In-tree PEP 517 backend for fully verified AscendVox source subsets."""
from pathlib import Path
import tempfile

from hatchling.builders.sdist import SdistBuilder
from hatchling.builders.wheel import WheelBuilder
from sdk_manifest import plan


def _build(builder, directory, settings):
    # Hatchling only sees an isolated, immutable selection. In particular it
    # cannot discover a sibling's build hooks, optional dependencies or files.
    root = Path.cwd().resolve()
    build = plan(root, settings)
    with tempfile.TemporaryDirectory(prefix="ascendvox-build-") as tmp:
        source = Path(tmp).resolve()
        build.stage(root, source)
        if build != plan(source):
            raise ValueError("SDK inputs changed during staging")
        artifacts = builder(str(source)).build(directory=str(Path(directory).resolve()), versions=["standard"])
        return Path(next(artifacts)).name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    return _build(WheelBuilder, wheel_directory, config_settings)


def build_sdist(sdist_directory, config_settings=None):
    return _build(SdistBuilder, sdist_directory, config_settings)
