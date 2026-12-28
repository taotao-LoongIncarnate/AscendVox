"""Assemble only pinned app files and reviewed, same-revision validation tools.

Use the copy from a staged source tree. The output contains no model,
audio, labels, example orders, host packages or runtime measurements.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import posixpath
import re
from pathlib import Path
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_release import ROOT, check, manifest, sha

# No recursive collection from tools/, docs/, the release or a customer directory.
FILES = """
NOTICE.md licenses/Apache-2.0.txt licenses/OpenAI-MIT.txt
deployment/image/cann-arm64.json deployment/image/dependencies.json
tools/nvidia_preflight.py tools/nvidia_stack.py docs/nvidia.md
deployment/nvidia/price-template.json deployment/nvidia/upstream-linux-py312.in
docs/acceptance.md docs/deployment.md docs/field.md docs/fleurs.md docs/librispeech.md
docs/mf-timing.md docs/model-quality.md docs/online-capacity.md docs/online-quality.md docs/online-tail.md
docs/online-stability.md tools/audit_online_stability.py
docs/python-api.md docs/python-whisper.md docs/registered-performance.md docs/whisper-batches.md
docs/whisper-bench.md docs/whisper-compatibility.md docs/whisper-import.md docs/whisper-stream.md
docs/word-time-calibration.md docs/word-timestamps.md
examples/short_pool.py docs/customer-pool.md
examples/phone_client.py examples/request_wav.py
examples/short_client.py examples/transcribe_local.py
examples/stream_once.py examples/smoke_cpu.py docs/customer-stream.md
examples/language_router.py docs/customer-router.md
examples/word_clock.py docs/customer-migration.md
tools/check_online_release.py docs/online-release.md
tools/audit_whisper_repetition.py docs/whisper-repetition.md
tools/check_language_pair.py
tools/accept_whisper.py tools/whisper_bench.py tools/probe_whisper_batches.py
tools/probe_whisper_pool.py docs/online-pool.md
tools/replay_whisper_prefix.py tools/audit_whisper_prefix.py docs/whisper-prefix.md tools/regional_score.py
tools/voice_table.py docs/voice-table.md tools/recommend_short.py tools/sweep_short.py docs/short-search.md
tools/voice_trial.py docs/voice-trial.md
tools/online_batch_trace.py tools/replay_online.py tools/audit_online_tail.py tools/audit_online_quality.py
tools/audit_online_capacity.py tools/online_quality.py tools/compare_online_frontends.py
tools/measure_whisper_stream.py tools/compare_whisper_streams.py tools/compare_whisper_models.py
tools/audit_whisper_stream.py
tools/calibrate_word_timestamps.py tools/check_word_timestamps.py
tools/prepare_fleurs.py tools/prepare_librispeech.py tools/prepare_mlx_positions.py
tools/whisper_eval/paired_quality.py
""".split()
MODULES = """
__init__ competition display eager language language_prefix long_form model_quality
online operators placement plan precision probe registered resample review run score
sdk_greedy sdk_stream short_sweep splits sweep tuning verify_text worker
""".split()
FILES += ["tools/whisper_eval/" + m + ".py" for m in MODULES]


def read_file(path):
    check(path.is_file() and path.resolve(strict=True) == path, "missing or linked input " + path.name)
    return path.read_bytes()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_manual(name, text, permitted):
    """Keep external and shipped links. Label references to separate source files."""
    def link(match):
        target=match[2].partition("#")[0]
        if not target or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:",target):
            return match[0]
        path=posixpath.normpath(posixpath.join(posixpath.dirname(name),target))
        if path in permitted:
            return match[0]
        check(not path.startswith(("/","../")) and "`" not in path, "invalid manual link")
        if name=="NOTICE.md":
            return f"{match[1]} (application path `{path}`)"
        return f"{match[1]}（源码目录内的 `{path}`）"
    return re.sub(r"\[([^\]\n]+)\]\(([^)\n]+)\)",link,text.decode("utf-8")).encode("utf-8")


def collect(release):
    pins = manifest()
    inputs = {}
    for name, expected in sorted(pins.items()):
        data = read_file(release / "app" / name)
        check(digest(data) == expected, "incorrect release app member " + name)
        inputs["app/" + name] = data
    check(len(FILES) == len(set(FILES)), "duplicate validation input")
    for name in FILES:
        inputs[name] = read_file(ROOT / name)
    for name in FILES:
        if name.endswith(".md"):
            inputs[name] = local_manual(name, inputs[name], inputs)
    inputs["README.md"] = re.sub(rb"\]\((?![a-z]+:|/|#)", b"](docs/", inputs["docs/acceptance.md"])
    return inputs


def inventory(inputs):
    check(all(name.isascii() and not name.startswith("/") and ".." not in name
              and str(Path(name)) == name and not set(name).intersection("\n\r\\\t ")
              for name in inputs) and "SHA256SUMS" not in inputs and inputs,
          "invalid validation member")
    checks = "".join(digest(data) + "  " + name + "\n" for name, data in sorted(inputs.items()))
    return checks.encode("ascii")


def write_bundle(inputs, output):
    check(not output.exists() and not output.is_symlink(), "choose a new validation archive")
    package = dict(inputs, SHA256SUMS=inventory(inputs))
    with tempfile.TemporaryDirectory(dir=output.parent) as workspace:
        recording = Path(workspace) / "validated.tar.gz"
        with recording.open("xb") as archive, gzip.GzipFile(
                filename="", mode="wb", compresslevel=6, fileobj=archive, mtime=0) as gz, tarfile.open(
                mode="w", fileobj=gz, format=tarfile.PAX_FORMAT) as target:
            for name, data in sorted(package.items()):
                item = tarfile.TarInfo("AscendVox/" + name)
                item.size = len(data)
                item.mode = 0o755 if name.endswith(".sh") else 0o644
                target.addfile(item, io.BytesIO(data))
        with tarfile.open(recording, "r:gz") as source:
            for item in source:
                check(item.isfile() and item.name.startswith("AscendVox/"), "unexpected archive entry")
                path = item.name[len("AscendVox/"):]
                check(path in package and source.extractfile(item).read() == package.pop(path),
                      "archive readback failed")
        check(not package, "archive is incomplete")
        # Publish only the verified file. An existing file is never replaced.
        os.link(recording, output)
    return sha(output)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    release = args.release.resolve(strict=True)
    output = args.output.absolute()
    check(not any(output.resolve().is_relative_to(path) for path in (ROOT, release)),
          "keep validation files outside the source and release")
    print(write_bundle(collect(release), output), " ", output.name, sep="")


if __name__ == "__main__":
    main()
