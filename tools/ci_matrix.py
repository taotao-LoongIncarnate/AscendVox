"""Select independent CI jobs from the admitted names, without importing any models."""
import argparse
import json
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.sdk_manifest import selection
from tools.get_release import release


def jobs(target):
    matrix = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["tool"]["ascendvox-matrix"]
    models = selection({}, {"models": matrix["models"]})["models"]
    shared = ["core", *matrix["libraries"]]
    if target != "all" and target not in models + shared:
        raise ValueError("choose all or an admitted model or component")
    return dict(models=[name for name in models if target in ("all", name)],
                shared=[name for name in shared if target in ("all", name)],
                baseline=sorted(release("v0.1.0.dev1")["assets"].keys() & set(models)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("target", nargs="?", default="all")
    args = parser.parse_args()
    for group, names in jobs(args.target).items():
        print(group + "=" + json.dumps(names, separators=(",", ":")))
