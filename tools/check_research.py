"""Standard-library checks for a source checkout. No model, network or accelerator needed."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib

from build_release import IMAGE, ROOT, check
from check_release import check_cli, inspect_kernel_plans, measurements
from stage_runtime import SUPPORT, component_sources, digest, read, split_sources


def sources():
    bundled, outside = split_sources()
    components = component_sources()
    sys.path.insert(0, str(ROOT))
    from deployment.profiles import read_layout, verify_profiles
    from deployment.cosyvoice2 import package
    from deployment.nvidia_speech import package as speech
    from build_release import manifest
    layout = read_layout(ROOT / "deployment/layout.json")
    pins = package.manifest()
    nvidia = speech.manifest()
    verify_profiles(ROOT, layout, {"whisper": manifest(), "cosyvoice2": pins, "nvidia_speech": nvidia})
    speech.sources(ROOT, nvidia)
    if speech.selected_manifest(ROOT, "parakeet,nemotron,canary") != nvidia:
        raise ValueError("joint and component NVIDIA inventories differ")
    print(f"Verified {len(nvidia)} NVIDIA speech sources")
    package.sources(ROOT, pins)
    package.dependencies()
    print(f"Verified {len(layout)} mapped targets and {len(pins)} TTS source pins")
    for name in SUPPORT:
        read(ROOT, name)
    live = "app/live812/"
    listing = bundled[live + "sources812.sha256"]
    release = json.loads(bundled["app/release.json"])
    registration = release["registration"]
    check(digest(listing) == registration["sources812"], "wrong short engine inventory")
    for row in listing.decode("ascii").splitlines():
        pin, name = row.split("  ", 1)
        path = live + name
        actual = outside[path] if path in outside else digest(bundled[path])
        check(actual == pin, "short engine source mismatch: " + name)
    check(not registration["performance_hardware_validated"] and not release["quality_approved"]
          and not release["production"], "review evidence before changing validation status")
    inspect_kernel_plans()
    compiled = 0
    for group in ("app", "components", "examples", "tools", "ascendvox", "core", "models", "audio", "serving",
                  "offline", "sdk", "deployment", "kernels", "benchmarks", "evaluation", "tests"):
        for path in sorted((ROOT / group).rglob("*.py")):
            compile(path.read_bytes(), str(path.relative_to(ROOT)), "exec")
            compiled += 1
    print(f"Compiled {compiled} Python files. Verified {len(components)} component sources, "
          f"two gate archives in memory and both kernel plans. {len(outside)} external files excluded.")


def dependencies():
    # Compare three independent descriptions. No pip, imports from wheels or index lookups.
    pins = json.loads(read(IMAGE, "dependencies.json"))
    requirements = read(IMAGE, "requirements.lock").decode().splitlines()
    requested = [s.lower() for s in read(IMAGE, "wheels.in").decode().splitlines()
                 if s and not s.startswith("#")]
    versions = [f"{key}=={value['version']}" for key, value in pins.items()]
    hashes = [f"{key}=={value['version']} --hash=sha256:{value['sha256']}"
              for key, value in pins.items()]
    check(len(pins) == 38 and sorted(versions) == sorted(requested)
          and sorted(hashes) == sorted(requirements), "wheel lock mismatch")
    for key, item in pins.items():
        check(re.fullmatch("[0-9a-f]{64}", item["sha256"]) and item["bytes"] > 0
              and item["filename"].endswith(("any.whl", "aarch64.whl")), "bad wheel: " + key)
        for dep in item["requires"]:
            name = re.match(r"[\w.-]+", dep)[0].lower().replace("_", "-")
            check(name in pins, "unresolved dependency: " + dep)
    base = json.loads(read(IMAGE, "cann-arm64.json"))
    layers = base["image"]["layers"]
    check(len(layers) == 6 and base["ref"] in read(IMAGE, "ascend_base.py").decode()
          and base["ref"] in read(IMAGE, "build_image.py").decode(), "wrong base image")
    for entry in [*layers, base["image"]["config"]]:
        check(re.fullmatch(r"sha256:[0-9a-f]{64}", entry["digest"])
              and entry["size"] > 0, "bad image descriptor")
    print(f"Checked {len(pins)} locked packages and {len(layers)} base layer descriptors (metadata only)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sdk-builds", action="store_true",
                        help="also run the offline wheel, sdist and installation matrix (needs build and Hatchling)")
    options = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11+ with assertions enabled")
    sources()
    dependencies()
    measurements()
    check_cli(ROOT / "app")
    for args in (("app/checks/tests705.py", "--app", "app"),
                 ("tools/test_registered.py",), ("tools/test_staging.py",),
                 ("tests/test_framework.py",), ("tests/test_shared_runtime.py",), ("tests/test_unified.py",),
                 ("tests/test_execution_contract.py",), ("tests/test_json_console.py",), ("tests/test_paired_speech.py",),
                 ("tests/test_service_clients.py",), ("tests/test_whisper_orders.py",),
                 ("tests/test_cv2_upgrade.py",), ("tests/test_cv2_cadence.py",),
                 ("tests/test_release_sdk.py",), ("tests/test_candidate.py",), ("tests/test_sdk_build.py",), ("tests/test_sdk_jobs.py",),
                 ("tests/test_cv2_telephony.py",), ("tests/test_cv2_streams.py",),
                 ("tests/test_whisper_family.py",), ("tests/test_acoustic.py",),
                 ("tests/test_encoder_attention.py",), ("tests/test_fixed_decoder.py",), ("tests/test_scored_decoder.py",),
                 ("tests/test_eager_operators.py",), ("tests/test_batch_probe.py",),
                 ("tests/test_accept_whisper.py",),
                 ("tests/test_legacy_tokenizer.py",),
                 ("tests/test_whisper_sources.py",), ("tests/test_whisper_matrix.py",), ("tests/test_hardware.py",),
                 ("tests/test_word_calibration.py",), ("tests/test_mf_timing.py",),
                 ("tests/test_word_timestamps.py",), ("tests/test_python_subtitles.py",),
                 ("tests/test_display.py",),
                 ("tests/test_lora.py",),
                 ("tests/test_ggml.py",), ("tests/test_mlx_weights.py",),
                 ("tests/test_mlx_npz.py",), ("tests/test_bnb_weights.py",),
                 ("tests/test_fleurs.py",), ("tests/test_librispeech.py",),
                 ("tests/test_online_verify.py",), ("tests/test_deploy.py",), ("tests/test_release_image.py",),
                 ("tests/test_online_windows.py",), ("tests/test_online_tail.py",),
                 ("tests/test_online_capacity.py",),
                 ("tests/test_whisper_prefix.py",),
                 ("tests/test_online_quality.py",),
                 ("tests/test_online_stability.py",),
                 ("tests/test_online_independent.py",),
                 ("tests/test_online_batch_trace.py",),
                 ("tests/test_nvidia_preflight.py",),
                 ("tests/test_nvidia_deploy.py",),
                 ("tests/test_nvidia_sdk.py",),
                 ("tests/test_speech_orders.py",), ("tests/test_parakeet_bench.py",),
                 ("tests/test_speech_service.py",), ("tests/test_nemotron_stream.py",),
                 ("tests/test_parakeet_service.py",), ("tests/test_parakeet_joint.py",),
                 ("tests/test_parakeet_longform.py",), ("tests/test_canary_longform.py",),
                 ("tests/test_online_recovery.py",),
                 ("tests/test_online_frontend.py",), ("tests/test_online_prefetch.py",),
                 ("tests/test_online_failure_timing.py",), ("tests/test_online_comparison.py",),
                 ("tests/test_ct2.py",), ("tests/test_online_callbacks.py",),
                 ("tests/test_online_admission.py",), ("tests/test_whisper_bench.py",),
                 ("tests/test_check_language_pair.py",),
                 ("tests/test_whisper_stream_metrics.py",), ("tests/test_model_quality.py",),
                 ("tests/test_whisper_stream_audit.py",),
                 ("tests/test_online_release.py",),
                 ("tests/test_customer_docker.py",),
                 ("tests/test_short_pool.py",),
                 ("tests/test_customer_direct.py",),
                 ("tests/test_customer_builder.py",), ("tests/test_regional_score.py",),
                 ("tests/test_voice_table.py",), ("tests/test_sweep_short.py",), ("tests/test_voice_trial.py",),
                 ("tests/test_host_abi.py",), ("tests/test_dhi_selection.py",),
                 ("tests/test_live_review.py",), ("tests/test_speech_stage.py",),
                 ("tests/test_auto_whisper.py",), ("tests/test_auto_batch.py",), ("tests/test_auto_live.py",),
                 ("tests/test_resident_batch.py",), ("tests/test_resident_client.py",), ("tests/test_dhi_teacher.py",),
                 ("tests/test_resident_whisper.py",), ("tests/test_tuning_report.py",),
                 ("tests/test_order_pool.py",), ("tests/test_order_http.py",),
                 ("tests/test_long_batch.py",),
                 ("tests/test_reuse_live.py",), ("tests/test_stream_client.py",),
                 ("tests/test_auto_model.py",), ("tests/test_recover_batch.py",),
                 ("deployment/field/rc21/test_render_latency.py",),
                 ("deployment/field/rc21/test_render_post803.py",), ("deployment/field/rc21/test_serve_short144.py",),
                 ("tests/test_docker_batch.py",), ("tests/test_docker_short.py",), ("tests/test_long_samples.py",),
                 ("tests/test_short_calibration.py",),
                 ("tests/test_tune_short.py",), ("tests/test_whisper_repetition.py",),
                 ("tests/test_field_kit.py",), ("tests/test_verification.py",),
                 ("tests/test_torch_zip.py",), ("tests/test_eager_batch.py",),
                 ("tests/test_batch_selection.py",), ("tests/test_online_eager.py",),
                 ("tests/test_greedy_steps.py",),
                 ("tests/test_online_replay_general.py",), ("tests/test_online_selection.py",),
                 ("tests/test_whisper_pool.py",),
                 ("tests/test_online_native.py",), ("tests/test_online_sdk_deadlines.py",)):
        # Both suites launch many isolated mock workers. The outer watchdog
        # only bounds the whole test process, never runtime deadlines.
        timeout = 300 if args[0] in {"tests/test_customer_docker.py", "tests/test_tune_short.py"} else 120
        subprocess.run([sys.executable, "-B", "-S", *args], cwd=ROOT, check=True, timeout=timeout)
    # The lab updater and full service launcher only ship in internal checkouts.
    if (ROOT / "research").is_dir():
        for name in ("parakeet_stream_quality", "sdk_replay_cost"):
            subprocess.run([sys.executable, "-B", "-S", f"tests/test_{name}.py"],
                           cwd=ROOT, check=True, timeout=120)
        for script in ("direct_lab/test_direct_lab.py", "direct_lab/test_wide.py", "entry/test_render.py"):
            subprocess.run([sys.executable, "-B", "-S", ROOT / "deployment" / "field" / script],
                           cwd=ROOT, check=True, timeout=120)
    node = shutil.which("node")
    if node and int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"],
                                            cwd=ROOT, text=True, timeout=10)) >= 20:
        for name in ("gateway", "live_gateway", "mobile", "menu", "playout", "speech"):
            subprocess.run([node, f"tests/test_cv2_{name}.mjs"], cwd=ROOT, check=True, timeout=60)
    else:
        print("SKIP phone, mobile and speech adapter checks. Install Node.js 20+ for these examples.")
    print("PASS source checks. Historical totals only. No model, container or device was tested.")
    if options.sdk_builds:
        default = tomllib.loads((ROOT / "pyproject.toml").read_text("utf8"))["tool"]["ascendvox"]["models"]
        subprocess.run([sys.executable, "-IB", "tests/test_sdk_isolation.py", default[0]], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "-IB", "tools/check_sdk_builds.py", "--matrix"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
