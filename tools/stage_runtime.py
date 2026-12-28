"""Assemble a separate build tree using only pinned, local inputs. Never download or run them."""
import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile
import tempfile
import zipfile

from build_release import ROOT, check, manifest, source_name

COMPONENTS = ROOT / "components"
TABLES = {"app/live812/c288/engine/b2_round2/v11/" + n + ".npy"
          for n in ("gain19", "boost20", "q21")}
ADDON = "app/addon752.tgz"
GATES = {"app/op207/ascend_gate.pyz", "app/op249/ascend_gate.pyz"}
# Keep the source build usable without copying the checkout, Git history or local state.
SUPPORT = """
NOTICE.md README.upstream.md licenses/Apache-2.0.txt licenses/OpenAI-MIT.txt
docs/benchmarks.md docs/deployment.md docs/registered-performance.md
docs/online-replay.md docs/rebuild.md docs/engineering-notes.md docs/evidence.md docs/compare-speech.md
docs/field.md docs/python-whisper.md docs/python-api.md docs/whisper-import.md docs/whisper-batches.md
docs/online-windows.csv docs/results.json docs/streaming.json
examples/short_pool.py docs/customer-pool.md tests/test_short_pool.py
examples/phone_client.py examples/request_wav.py
examples/short_client.py examples/transcribe_local.py
examples/stream_once.py examples/smoke_cpu.py docs/customer-stream.md
examples/language_router.py docs/customer-router.md
examples/word_clock.py docs/customer-migration.md
deployment/customer/docker.sh docs/customer-docker.md tests/test_customer_docker.py
deployment/customer/start.sh deployment/customer/avctl.py docs/customer-direct.md tests/test_customer_direct.py
tools/check_online_release.py docs/online-release.md tests/test_online_release.py
deployment/customer/launch-template.sh tools/regional_score.py tools/tune_short.py tools/recommend_short.py docs/quickstart-en.md
tools/sweep_short.py docs/short-search.md tests/test_sweep_short.py
tools/voice_table.py docs/voice-table.md tests/test_voice_table.py
tools/voice_trial.py docs/voice-trial.md tests/test_voice_trial.py
tools/build_customer.py docs/customer-build.md tests/test_customer_builder.py
tools/audit_whisper_repetition.py tests/test_whisper_repetition.py docs/whisper-repetition.md
tools/README.md tools/build_release.py tools/check_release.py tools/verify_container.sh
tools/verify_release.py tools/test_registered.py tools/check_registered_cpu.py
tools/check_registered_loopback.py tools/check_registered_paths.py tools/replay_online.py
tools/online_batch_trace.py tools/audit_online_tail.py tests/test_online_tail.py docs/online-tail.md
tools/audit_online_capacity.py tests/test_online_capacity.py docs/online-capacity.md
tools/audit_online_stability.py tests/test_online_stability.py docs/online-stability.md
tests/test_online_independent.py tests/test_online_batch_trace.py
tools/online_quality.py tools/audit_online_quality.py tests/test_online_quality.py docs/online-quality.md
tools/nvidia_preflight.py tools/nvidia_stack.py tests/test_nvidia_preflight.py docs/nvidia.md
deployment/nvidia/upstream-linux-py312.in deployment/nvidia/price-template.json
tools/compare_online_frontends.py tests/test_online_selection.py
tools/probe_whisper_batches.py tests/test_batch_probe.py
tools/accept_whisper.py tools/build_validation.py tests/test_accept_whisper.py docs/acceptance.md
tests/test_online_features.py tests/test_online_frontend.py tests/test_online_prefetch.py tests/test_spectral.py
tests/test_online_failure_timing.py tests/test_online_comparison.py
tools/check_online_recovery.py tests/test_online_recovery.py
tests/test_online_sdk_deadlines.py
tools/probe_whisper_pool.py tests/test_whisper_pool.py docs/online-pool.md
tools/replay_whisper_prefix.py tools/audit_whisper_prefix.py tests/test_whisper_prefix.py docs/whisper-prefix.md
tests/online_owner_fixture.py tests/test_online_replay_general.py
tests/test_online_windows.py tests/test_online_verify.py tests/test_deploy.py tests/test_release_image.py
tools/build_field_kit.py deployment/field/run.py deployment/field/probe.py tests/whisper_fixture.py
deployment/field/demo.py deployment/field/DEMO.md licenses/Flite.txt tools/build_field_notebook.py
tools/check_language_pair.py tests/test_check_language_pair.py
docs/whisper-bench.md tools/whisper_bench.py tests/test_whisper_bench.py tests/whisper_pair_cpu.py
docs/model-quality.md tools/compare_whisper_models.py tools/whisper_eval/model_quality.py tests/test_model_quality.py
docs/word-time-calibration.md docs/mf-timing.md tools/calibrate_word_timestamps.py
tests/test_word_calibration.py tests/test_mf_timing.py tests/probe_mf_timing.py
docs/word-timestamps.md tools/check_word_timestamps.py tests/test_word_timestamps.py
docs/fleurs.md tools/prepare_fleurs.py tests/test_fleurs.py
docs/librispeech.md tools/prepare_librispeech.py tests/test_librispeech.py
tests/test_python_subtitles.py tests/test_display.py
tests/test_silero.py tests/compare_python_vad.py
tools/measure_whisper_stream.py tools/whisper_eval/sdk_stream.py tests/test_whisper_stream_metrics.py tests/test_python_stream.py tests/probe_stream_recovery.py docs/whisper-stream.md
tests/test_whisper_boundaries.py tests/probe_whisper_splices.py
tools/compare_whisper_streams.py tests/test_whisper_endpoints.py tests/test_language_pair.py tests/probe_whisper_endpoint_reuse.py
tests/test_whisper_tails.py tests/probe_whisper_tail_reference.py
tests/probe_whisper_tail_guard.py
tools/audit_whisper_stream.py tests/test_whisper_stream_audit.py
tests/test_lora.py tests/compare_peft.py tests/test_whisper_sources.py
tests/check_whisper_metadata.py tests/check_hub_cache.py tests/compare_local_import.py tests/compare_import_formats.py
tests/check_openai_pt.py
tests/test_whisper_matrix.py tests/whisper_matrix.py tests/check_whisper_shards.py tests/test_torch_zip.py
tests/test_legacy_tokenizer.py tests/check_legacy_tokenizer.py
tools/prepare_whisper_headers.py tools/whisper_header_pins.json docs/whisper-compatibility.md
tests/test_ggml.py tests/compare_ggml.py tests/test_ct2.py tests/compare_ct2_quant.py tests/check_ct2_migration.py
tests/test_mlx_weights.py tests/compare_mlx_weights.py tests/check_mlx_shards.py tests/check_mlx_q4.py tests/check_import_reuse.py
tests/test_mlx_npz.py tests/check_mlx_npz.py
tests/test_bnb_weights.py tests/check_bnb_weights.py
tools/prepare_mlx_positions.py
tests/test_batch_selection.py tests/test_greedy_steps.py
tests/test_whisper_family.py tests/test_acoustic.py tests/test_encoder_attention.py tests/test_fixed_decoder.py tests/test_scored_decoder.py
tests/test_online_eager.py tests/test_eager_batch.py
tests/compare_python_alignment.py tests/compare_python_api.py
tools/whisper_eval/__init__.py tools/whisper_eval/competition.py tools/whisper_eval/display.py tools/whisper_eval/eager.py
tools/whisper_eval/operators.py tests/test_eager_operators.py
tools/whisper_eval/online.py tools/whisper_eval/placement.py tools/whisper_eval/plan.py
tools/whisper_eval/precision.py tools/whisper_eval/probe.py tools/whisper_eval/registered.py
tools/whisper_eval/resample.py tools/whisper_eval/paired_quality.py
tools/whisper_eval/splits.py tools/whisper_eval/language.py
tools/whisper_eval/language_prefix.py tools/ami_meeting.py tools/whisper_eval/long_form.py
tools/whisper_eval/verify_text.py tools/whisper_eval/sdk_greedy.py
tools/whisper_eval/review.py tools/whisper_eval/run.py tools/whisper_eval/score.py
tools/whisper_eval/short_sweep.py tools/whisper_eval/sweep.py tools/whisper_eval/tuning.py
tools/whisper_eval/worker.py
deployment/image/ascend_base.py deployment/image/build_image.py deployment/image/cann-arm64.json
deployment/image/dependencies.json deployment/image/dependencies.py deployment/image/deploy-template.sh
deployment/image/entrypoint.sh deployment/image/requirements.lock deployment/image/wheels.in
""".split()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    check(re.fullmatch(r"[A-Za-z0-9_./-]+", name) and not p.is_absolute()
          and str(p) == name and p.parts and ".." not in p.parts, "unsafe path: " + name)
    return name


def read(root, name, pin=None):
    path = root / safe_name(name)
    check(path.is_file() and path.resolve(strict=True) == path, "missing or linked file: " + name)
    check(path.stat().st_size <= 8 * 1024**2, "oversized input: " + name)
    data = path.read_bytes()
    check(pin is None or digest(data) == pin, "digest mismatch: " + name)
    return data


def gate_zip():
    # The two operator plans use the same deterministic, uncompressed zipapp.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name in ("__main__.py", "elfcheck.py"):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, read(COMPONENTS, "ascend_gate/" + name))
    return buf.getvalue()


def component_sources():
    sources = {}
    for line in read(COMPONENTS, "SHA256SUMS").decode("ascii").splitlines():
        pin, name = line.split("  ", 1)
        check(name not in sources and name.startswith(("ascend_gate/", "offline752/")),
              "invalid component path: " + name)
        sources[name] = read(COMPONENTS, name, pin)
    check(len(sources) == 64, "incomplete component sources")
    return sources


def split_sources():
    """Map the release manifest to distinct checkout paths, including duplicate AUX trees."""
    bundled, external = {}, {}
    for rel, pin in manifest().items():
        safe_name(rel)
        if "/aux/" in rel:
            name = "model-assets/" + rel.split("/aux/", 1)[1]
            check(name.endswith((".md", ".json", ".txt")), "invalid model metadata: " + name)
        else:
            name = "app/" + rel
        if name in TABLES or name == ADDON or name.startswith("model-assets/"):
            check(external.setdefault(name, pin) == pin, "conflicting external pins: " + name)
        else:
            data = gate_zip() if name in GATES else read(ROOT, source_name(rel))
            check(digest(data) == pin, "release pin mismatch: " + name)
            bundled[name] = data
    check(len(external) == 33 and len(bundled) == len(manifest()) - 62, "unexpected source layout")
    return bundled, external


def read_tar(data, count):
    """Read the two digest-verified offline layers in memory without extracting paths."""
    members = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for entry in archive:
            name = safe_name(entry.name)
            check(entry.isfile() and name not in members and entry.size <= 4 * 1024**2
                  and len(members) < count, "invalid offline entry: " + name)
            members[name] = archive.extractfile(entry).read()
    check(len(members) == count, "incomplete offline input")
    return members


def compare_offline_sources(blob):
    outer = read_tar(blob, 25)
    prefix = "rank752/offline34/"
    inner = read_tar(outer[prefix + "p34.tgz"], 58)
    wanted = {k: v for k, v in component_sources().items() if k.startswith("offline752/")}
    found = {}
    for base, files in (("", outer), (prefix, inner)):
        for name, data in files.items():
            if name.endswith((".py", ".sh", ".asc", "/LICENSE-2.0.txt", "/NOTICE.md")):
                # The research copy uses relative defaults in four historical benchmark scripts.
                clean = re.sub(rb"/[a-z]+/wbench\b", b"./bench", data)
                found["offline752/" + base + name] = clean
    check(found == wanted, "offline sources diverge from the pinned dependency")


def stage(upstream, output):
    upstream = upstream.resolve(strict=True)
    output = output.absolute()
    check(not output.exists() and not output.is_symlink(), "choose a new output directory")
    output = output.resolve()
    check(not output.is_relative_to(ROOT) and not output.is_relative_to(upstream),
          "keep the build tree outside both repositories")
    files, outside = split_sources()
    for name, pin in outside.items():
        files[name] = read(upstream, name, pin)
    compare_offline_sources(files[ADDON])
    for name in SUPPORT:
        files["README.md" if name == "README.upstream.md" else name] = read(ROOT, name)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        tree = Path(scratch) / "source"
        for name, data in sorted(files.items()):
            path = tree / safe_name(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
            path.chmod(0o755 if name.endswith(".sh") else 0o644)
        tree.rename(output)
    print(f"Prepared {len(files)} build inputs including {len(outside)} verified external files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="local AscendVox ddcee51 tree")
    parser.add_argument("--output", type=Path, required=True, help="fresh directory outside both trees")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("use Python 3.11+ with assertions enabled")
    try:
        stage(args.upstream, args.output)
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Cannot prepare build tree: {exc}\n")
