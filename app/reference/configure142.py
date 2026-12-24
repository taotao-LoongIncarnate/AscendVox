"""Write explicit, machine-local configurations. Does not import torch or use a device."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
B = HERE / "fullserve143"
MODES = ("reference", "B0", "F0")


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def write_configs(model, weights, library, out):
    sys.path.insert(0, str(B))
    backend = importlib.import_module("backend143")
    require(Path(backend.__file__).resolve() == B/"backend143.py", "foreign backend")
    backend.verify()
    plan = json.loads((B/"_full143"/"plan.json").read_bytes())[model]
    opts = dict(model=model, weights=str(weights.resolve(strict=True)))
    modes = MODES[:2] if library is None else MODES
    settings = {}
    for mode in modes:
        options = dict(opts, mode=mode)
        if mode == "F0":
            options["library"] = str(library.resolve(strict=True))
        backend.validate_options(options)
        settings[mode] = dict(mode=mode, options=options,
                              languages=sorted(plan["prompts"]),
                              backend=str(B/"backend143.py"),
                              backend_sha256=sha(B/"backend143.py"))
    require(sha(Path(opts["weights"])) == plan["weights_sha256"], "checkpoint differs from model lock")
    out.mkdir(exist_ok=False)
    for mode, cfg in settings.items():
        with (out/(mode+".json")).open("x", encoding="utf-8", newline="\n") as f:
            json.dump(cfg, f, ensure_ascii=False, sort_keys=True, indent=2)
            f.write("\n")
    print(json.dumps(dict(model=model, modes=list(modes), weights_sha256=plan["weights_sha256"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["naijavox", "turbo"])
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--library", type=Path)
    p.add_argument("--out", type=Path, required=True)
    write_configs(**vars(p.parse_args()))

