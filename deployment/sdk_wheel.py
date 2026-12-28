"""Hatch hook for a verified selection. Never walk the surrounding checkout."""
from pathlib import Path
import runpy

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root).resolve()
        build = runpy.run_path(str(root / "deployment/sdk_manifest.py"))["plan"](root)
        if self.target_name == "sdist":
            files = {name: name for name in sorted(build.sources)}
        elif self.target_name == "wheel" and version == "standard":
            files = build.files.copy()
            # The backend supplies a fresh private stage for each archive.
            for dest, data in build.markers.items():
                name = ".markers/" + dest
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(data)
                files[name] = dest
        else:
            raise ValueError("use a standard wheel or source distribution")
        build_data["force_include"] = {str(root / name): dest for name, dest in sorted(files.items())}
