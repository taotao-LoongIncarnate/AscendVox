#!/usr/bin/env python3
"""Optimize one Whisper model on one 910B3. Use --start to serve after a successful live trial."""
import argparse
from copy import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shlex
import sys
import tempfile
import wave

HERE = Path(__file__).resolve().parent
MODEL = runpy.run_path(str(HERE / "auto_model.py"))
AUDIO = runpy.run_path(str(HERE / "auto_inputs.py"))
SHORT = runpy.run_path(str(HERE / "auto_short.py"))
SWEEP = SHORT["SWEEP"]
need, save = SHORT["need"], SHORT["save"]


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    MODEL["add_options"](p)
    p.add_argument("samples", type=Path, help="labelled CSV or folder of local WAV files")
    p.add_argument("--mode", choices=("auto","live","batch"), default="auto",
                   help="auto chooses live for 2–4 s test clips, batch otherwise")
    p.add_argument("--language", help="default prompt, e.g. en. CSV rows take precedence")
    p.add_argument("--from-long", action="store_true", help="derive unlabelled samples from long local calls")
    p.add_argument("--plan", action="store_true", help="validate local inputs without registering or using hardware")
    p.add_argument("--start", action="store_true", help="start the selected local live service after a successful trial")
    p.add_argument("--foreground", action="store_true", help="keep the selected Direct service attached and drain it on Ctrl+C")
    p.add_argument("--try-wav", type=Path, help="with --start, send one WAV per Direct listener then drain and exit")
    p.add_argument("--try-codec", choices=("pcma","pcmu","s16le","pcm16k"), help="codec for headerless test audio")
    p.add_argument("--recordings",nargs="+",type=Path,help="after tuning, transcribe these files, folders or CSVs")
    p.add_argument("--max-order",type=int,help="limit the number of recording segments per order")
    p.add_argument("--subtitles", choices=("srt","vtt","both"), help="save cues on the recording segment clock")
    p.add_argument("--window-seconds",type=int,help="maximum segment duration for --recordings")
    p.add_argument("--pyav",action="store_true",help="use host or Direct PyAV for long calls, recordings and HTTP uploads")
    p.add_argument("--first-order", type=Path, help="after warm Direct batch selection start a resident session with this order")
    interface = p.add_mutually_exclusive_group()
    interface.add_argument("--pool", action="store_const", const="pool", help="read individual JSON requests after warm Direct selection")
    interface.add_argument("--api", dest="pool", action="store_const", const="api", help="accept local HTTP WAV uploads after warm Direct selection")
    p.add_argument("--port", type=int, help="HTTP port on 127.0.0.1 for --api, default 0 chooses a free port")
    p.add_argument("--max-audio-seconds", type=int, help="allow HTTP recordings up to this many seconds, splitting longer calls into windows")
    p.add_argument("--max-batch", type=int, help="limit the number of requests per pooled order")
    p.add_argument("--wait-ms", dest="pool_wait_ms", type=float, help="wait for more pooled requests, default 20 ms")
    p.add_argument("--capacity", type=int, help="maximum queued requests, default 1024 for --pool and 256 for --api")
    p.add_argument("--warmup", type=Path, help="optional separate real order before accepting pooled requests")
    p.add_argument("--idle-seconds", type=int, help="resident session idle deadline, default 300 seconds")
    p.add_argument("--tail", choices=("auto","exact","reuse"), help="resident graph tail policy, default auto")
    p.add_argument("--route", choices=("auto","native","general"), default="auto",
                   help="prefer compatible native Large-v3 kernels or explicitly choose one family")
    p.add_argument("--native-positions",type=int,choices=(256,288),
                   help="restrict Direct Large-v3 live tuning to one geometry, default tries 256 first")
    p.add_argument("--join-short-fit",action="store_true",
                   help="on Direct Large-v3 live, use distinct same-language fit clips to build missing FC1 recordings")
    p.add_argument("--native-representatives",action="store_true",
                   help="choose representative fit prefixes within each language and duration on native Direct live")
    p.add_argument("--objective", choices=("cold","warm"), default="cold", help="batch timing objective")
    installation = Path(os.environ.get("ASCENDVOX_KIT_HOME", Path.home()/".local/share/ascendvox-kits"))
    p.add_argument("--docker-kit", nargs="?", type=Path, const=installation/"2026.12.27-rc3"/"DockerKit",
                   help="compare live or batch settings in RC3 DockerKit. Use --card N and optionally give its directory")
    p.add_argument("--card", type=int, choices=range(8), metavar="N",
                   help="physical card 0–7 for DockerKit only")
    p.add_argument("--lanes", type=int, nargs="+", help="optional live concurrency candidates in ascending order")
    p.add_argument("--min-p95-headroom-pct", type=float, default=0,
                   help="reserve a percentage of both live P95 limits on Direct, e.g. 5 for 114/190 ms")
    p.add_argument("--seconds", type=int, help="live replay per trial, 90–1800 in increments of 30, default 120")
    p.add_argument("--seed", type=int, help="screening seed, default 1579")
    p.add_argument("--confirm-seed", type=int, action="append", help="additional live replay seed, default 3141")
    p.add_argument("--quick", action="store_true", help="explore with one seed, do not confirm capacity")
    p.add_argument("--resume-from", type=Path, help="reuse completed Direct live replays or native shared sessions in a new output folder")
    p.add_argument("--live-graph", choices=("auto","standard","select","pcm16","pinned","turbo-pcm","distil-pcm","family-pcm"), default="auto",
                   help="select, pcm16 or pinned for Tiny.en, turbo-pcm for fitted Turbo, distil-pcm for Distil-small.en, "
                        "family-pcm for compatible 80-bin Tiny, Base, Small and Medium models")
    p.add_argument("--live-queue", choices=("auto","128","144","160","192"),
                   help="opt into the Tiny.en pinned queue experiment. auto tries 144 after a small overflow at 128")
    owner = p.add_mutually_exclusive_group()
    owner.add_argument("--shared-owner", dest="shared_owner", action="store_true", default=True,
                       help="keep Large-v3 loaded across live trials of one configuration (default)")
    owner.add_argument("--fresh-owner", dest="shared_owner", action="store_false",
                       help="reload native Large-v3 on every replay, including confirmation")
    p.add_argument("--max-wer", type=float, help="absolute word error limit, in percent. Requires references")
    p.add_argument("--max-wer-rise-pp", type=float, default=0.5,
                   help="allowed word error increase over baseline in percentage points, default 0.5")
    p.add_argument("--native-dir", type=Path, default=HERE.parent/"native", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if (a.docker_kit is None) != (a.card is None):
        p.error("use --docker-kit and --card N together")
    if not 0 <= a.min_p95_headroom_pct < 100 or (a.min_p95_headroom_pct and (a.docker_kit or a.mode=="batch")):
        p.error("use --min-p95-headroom-pct from 0 to below 100 for Direct live service")
    if a.from_long and a.max_wer is not None:
        p.error("derived clips have no references. Supply a labelled CSV for --max-wer")
    if a.live_queue:
        if a.live_graph not in ("auto","pinned"):
            p.error("--live-queue requires the pinned Tiny.en graph")
        a.live_graph = "pinned"
    if a.live_graph not in ("auto","standard") and a.mode == "auto":
        a.mode = "live"
    if a.start and a.mode != "live":
        p.error("--start requires --mode live")
    if a.native_positions or a.native_representatives or a.join_short_fit:
        if a.mode == "batch" or a.route == "general" or a.docker_kit:
            p.error("use native calibration and position options with Direct Large-v3 live tuning")
        a.route = "native"
        a.mode = "live"
    if a.resume_from:
        a.resume_from = a.resume_from.expanduser().resolve()
        native = (a.resume_from/"native/search.json").is_file()
        route = "native" if native else "general"
        if (a.docker_kit or a.mode == "batch" or a.route not in ("auto",route)
                or not (native or (a.resume_from/"short").is_dir())):
            p.error("--resume-from requires a matching previous Direct live tuning directory")
        a.mode, a.route = "live", route
        if native:
            try:
                runpy.run_path(str(HERE/"resume_native.py"))["configure"](a)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                p.error(f"cannot resume native tuning ({exc})")
    if a.seconds is None:
        a.seconds = 120
    if a.seed is None:
        a.seed = 1579
    if a.live_graph != "auto" and (a.docker_kit or a.mode=="batch" or a.route=="native"):
        p.error("use --live-graph with general Direct live tuning")
    if a.live_graph not in ("auto","standard"):
        a.route = "general"
    if a.foreground and (not a.start or a.docker_kit or a.try_wav):
        p.error("use --foreground with Direct --start without --try-wav")
    if a.try_codec and not a.try_wav:
        p.error("--try-codec requires --try-wav")
    if a.try_wav:
        if not a.start or not a.language or a.docker_kit:
            p.error("use --try-wav with --start --language on Direct")
        a.try_wav = a.try_wav.expanduser().resolve()
        if not a.try_wav.is_file():
            p.error("give a local test WAV")
        try:
            with tempfile.TemporaryDirectory() as temporary:
                normalize = runpy.run_path(str(HERE/"reuse_live.py"))["try_audio"]
                normalize(a.try_wav,a.try_codec,Path(temporary)/"trial.wav")
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    if a.port is not None and (a.pool != "api" or not 0 <= a.port <= 65535):
        p.error("use --port from 0 to 65535 with --api")
    if a.max_audio_seconds is not None and (a.pool != "api" or a.max_audio_seconds < 1):
        p.error("use a positive --max-audio-seconds with --api")
    if not a.pool and any(x is not None for x in (a.max_batch,a.pool_wait_ms,a.capacity,a.warmup)):
        p.error("use --max-batch, --wait-ms, --capacity and --warmup with --pool or --api")
    if sum(bool(x) for x in (a.first_order, a.pool, a.recordings)) > 1:
        p.error("choose --first-order, --recordings, --pool or --api")
    if a.recordings:
        a.recordings = [p.expanduser().resolve() for p in a.recordings]
        if any(not f.exists() for f in a.recordings):
            p.error("supply local recordings and a separate output directory")
        if a.max_order is not None and a.max_order < 1:
            p.error("use a positive --max-order")
        if a.window_seconds is not None and not 2 <= a.window_seconds <= 30:
            p.error("use --window-seconds from 2 to 30, up to 4 for short graphs")
        if a.idle_seconds is not None:
            p.error("--recordings drains after the last file")
    elif a.max_order is not None or a.window_seconds is not None or a.subtitles:
        p.error("use --max-order, --window-seconds and --subtitles with --recordings")
    if a.pyav and not (a.recordings or a.pool == "api" or a.from_long):
        p.error("use --pyav with --recordings, --api or --from-long")
    if a.first_order or a.pool or a.recordings:
        if a.mode != "batch" or a.objective != "warm" or a.docker_kit:
            p.error("use --first-order, --recordings, --pool or --api with --mode batch --objective warm on Direct")
        if a.idle_seconds is not None and a.idle_seconds <= 0:
            p.error("give a positive idle deadline")
        if a.pool_wait_ms is not None and (not math.isfinite(a.pool_wait_ms) or a.pool_wait_ms < 0):
            p.error("give a finite nonnegative --wait-ms")
        capacity = a.capacity if a.capacity is not None else (256 if a.pool=="api" else 1024)
        if not 1 <= (a.max_batch if a.max_batch is not None else 1) <= capacity:
            p.error("expected 1 <= max-batch <= capacity")
        for name in ("first_order","warmup"):
            order = getattr(a,name)
            if order:
                order = order.expanduser().resolve()
                if not order.exists():
                    p.error("give a local first order")
                setattr(a,name,order)
    elif a.idle_seconds is not None or a.tail:
        p.error("--idle-seconds and --tail require --first-order or --pool")
    if a.quick and a.confirm_seed:
        p.error("choose --quick or confirmation seeds")
    a.confirm_seed = [] if a.quick else a.confirm_seed or [3141 if a.seed != 3141 else 1579]
    seeds = [a.seed, *a.confirm_seed]
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        p.error("choose distinct nonnegative seeds")
    limit = 1024 if a.docker_kit or a.live_graph in ("turbo-pcm","distil-pcm") else 4096
    if a.live_graph == "family-pcm":
        limit = 2048
    if a.lanes and (a.lanes != sorted(set(a.lanes)) or any(n<2 or n>limit or n%2 for n in a.lanes)):
        p.error(f"give increasing even stream counts from 2 to {limit}")
    if not 90 <= a.seconds <= 1800 or a.seconds % 30:
        p.error("use 90–1800 seconds in increments of 30")
    if any(x is not None and not (math.isfinite(x) and x >= 0) for x in (a.max_wer,a.max_wer_rise_pp)):
        p.error("give finite, nonnegative quality limits")
    for name in ("samples","native_dir","docker_kit"):
        value = getattr(a,name)
        if value is not None:
            setattr(a,name,value.expanduser().resolve())
    MODEL["finish"](p,a)
    a.graph_kits = SHORT["graph_extensions"](a)
    if a.live_queue and "queue" not in a.graph_kits:
        p.error("--live-queue requires the optional Optimize/queue.pyz extension")
    a.select_capacity = bool(a.lanes and a.lanes[-1] > 2048)
    if a.select_capacity:
        if a.mode == "batch" or a.route == "native" or a.live_graph == "standard" or any(n%4 for n in a.lanes):
            p.error("above 2048 use Direct Tiny.en live with auto/select/pcm16/pinned and multiples of four")
        allowed = {"select":{"capacity"}, "pcm16":{"pcm16"}, "pinned":{"pinned"}, "auto":{"capacity","pcm16","pinned"}}
        if not a.live_queue and not allowed[a.live_graph] & a.graph_kits:
            p.error("above 2048 streams use Optimize/pcm16.pyz, Optimize/capacity.pyz or Optimize/pinned.pyz matching --live-graph")
        a.mode, a.route = "live", "general"
    if a.resume_from and a.out.is_relative_to(a.resume_from):
        p.error("keep the new output separate from the previous tuning directory")
    if a.recordings and any(a.out.is_relative_to(f) for f in a.recordings):
        p.error("keep output separate from input recordings")
    return a


def compact(reply):
    return {k:reply[k] for k in ("status","reason","selection","launch_file","routes","skipped",
                                  "variants","defaults","first_trial","plan","lanes","short_batch_size","direct_mode",
                                  "short_input_seconds","fastest_route","quality_tie_pct","timing","recovery","resume") if k in reply}


def run_module(name, a):
    return runpy.run_path(str(HERE / (name + ".py")))["execute"](a)


def selection(a, data, samples, profile, invoke):
    batch = samples["workload"] == "batch"
    a.manifest = data / "order.jsonl"
    a.references = data / "labels.jsonl" if samples["labelled"] else None
    need(a.references or a.max_wer is None, "an absolute WER limit requires labelled test audio")
    a.native = ("fast" if batch else "short144") in profile
    unavailable = []
    if not a.native:
        unavailable.append("incompatible_or_unverified_geometry")
    calibration = data
    if not samples["native_fit_ready"]:
        # Automatic joins may use only audio already set aside for fitting.
        # Unsplit folders keep their usual evaluation set unless explicitly requested.
        explicit = a.join_short_fit
        reserved = samples["partition"] in ("explicit", "csv", "source_groups") and samples["native_warm"] >= 24
        if (a.native and not batch and a.route != "general" and (not a.lanes or max(a.lanes) <= 256)
                and (explicit or reserved)):
            prepare = runpy.run_path(str(HERE/"short_calibration.py"))["prepare"]
            target = data.parent/"fit-derived"
            derived = prepare(data, target, optional=not explicit)
            if derived:
                calibration = target
                samples["derived_calibration"] = dict(derived, automatic=not explicit)
        if calibration == data:
            unavailable.append("need_44_fit_including_16_short_and_20_long")
    if batch and samples["test"] < 10:
        unavailable.append("need_10_test_wavs_for_native_batch")
    if not batch and a.lanes and max(a.lanes)>256:
        unavailable.append("native_limit_256")
    if a.route == "general":
        unavailable.append("general_route_requested")
    if unavailable and a.route == "native":
        return dict(status="ineligible", reason=", ".join(unavailable), selection=None, launch_file=None), unavailable
    a.native = not unavailable
    a.calibration_manifest = calibration / "calibration.jsonl" if a.native else None
    if batch:
        need(not a.min_p95_headroom_pct, "use --min-p95-headroom-pct for live service")
        need(not a.lanes, "use --mode live for concurrency or omit --lanes for batch")
        if (a.short_graph and a.route != "native" and samples["min_seconds"] >= 1
                and samples["max_seconds"] <= 4 and all(k in a.geometry for k in ("d_model", "decoder_layers"))):
            a.short_cfg = SHORT["recipe"](a.geometry)
            a.short_fit_manifest = data / "fit-short.jsonl" if samples["short_fit_ready"] else None
        a.out = a.out / "batch"
        return run_module("auto_batch", a), unavailable

    if a.native:
        sub = copy(a)
        if a.native_representatives:
            sub.calibration_manifest, samples["native_teacher_indices"] = AUDIO["native_representatives"](calibration)
        if not a.references:
            if not a.plan:
                SHORT["full_reference"](sub, invoke)
            sub.max_wer = a.max_wer_rise_pp
        sub.out = a.out / "native"
        result = run_module("auto_live", sub)
        result["route"] = "native"
        if result["status"] != "ineligible" or a.route == "native":
            a.out = sub.out
            return result, unavailable
        unavailable.append(result["reason"])

    if not a.short_graph:
        return dict(status="ineligible", reason="short_graph_unavailable", launch_file=None,
                    selection=None), unavailable
    need(not a.lanes or all(n%4 == 0 for n in a.lanes),
         "general live uses four listeners. Use stream counts divisible by four")
    if a.plan and not all(k in a.geometry for k in ("d_model", "decoder_layers")):
        return dict(status="planned", reason="inspect_geometry_after_registration", selection=None,
                    launch_file=None, route="pending"), unavailable
    a.out = a.out / "short"
    a.calibration_manifest = data / "fit-short.jsonl" if samples["short_fit_ready"] else None
    result = SHORT["execute"](a, invoke)
    result["route"] = "general"
    return result, unavailable


def execute(args, invoke=SWEEP["invoke"]):
    a = copy(args)
    need(a.model.exists(), "provide an existing model directory or export")
    need(not a.out.is_relative_to(a.model) and not a.out.is_relative_to(a.samples),
         "keep the output folder outside model and audio folders")
    geometry, prompts = MODEL["hint"](a)
    a.multilingual = a.preview.get("is_multilingual")
    a.select_ready = SHORT["select_matches"](geometry, a.multilingual, prompts, a.preview.get("vocab_size"))
    a.distil_ready = SHORT["distil_matches"](geometry, a.multilingual, prompts, a.preview.get("vocab_size"))
    a.family_mode = SHORT["family_mode"](geometry, a.multilingual, prompts, vocab=a.preview.get("vocab_size"))
    if a.live_graph == "family-pcm":
        need("family" in a.graph_kits, "--live-graph family-pcm requires the optional Optimize/family.pyz extension")
        if a.plan or not a.preview.get("needs_registration"):
            need(a.family_mode, "family-pcm requires a supported 80-bin model and its complete vocabulary")
    if a.live_graph == "distil-pcm":
        need("distil" in a.graph_kits, "--live-graph distil-pcm requires the optional Optimize/distil.pyz extension")
        if a.plan or not a.preview.get("needs_registration"):
            need(a.distil_ready, "distil-pcm requires Distil-small.en with 12+4 layers and a 51864-token head")
    a.turbo_ready = SHORT["turbo_matches"](geometry, a.multilingual)
    if a.live_graph == "turbo-pcm":
        need("turbo" in a.graph_kits,
             "--live-graph turbo-pcm requires the optional Optimize/turbo.pyz extension")
        if not a.preview.get("needs_registration"):
            need(a.turbo_ready,
                 "turbo-pcm requires multilingual Turbo with 128 Mel bins and 32+4 layers")
    if a.live_graph == "pinned" and not a.live_queue:
        need("pinned" in a.graph_kits, "--live-graph pinned requires the optional Optimize/pinned.pyz extension")
    if a.live_graph == "pcm16":
        need("pcm16" in a.graph_kits, "--live-graph pcm16 requires the optional Optimize/pcm16.pyz extension")
    if a.live_graph == "select" and not a.select_capacity:
        need("select" in a.graph_kits,
             "--live-graph select requires the optional Optimize/select.pyz extension")
    if a.live_graph in ("select","pcm16","pinned") or a.select_capacity:
        if not a.preview.get("needs_registration") or (a.plan and (a.select_capacity or a.live_graph in ("pcm16","pinned"))):
            need(a.select_ready, "the select graph requires English-only Tiny.en with a 51864-token head")
    if a.docker_kit is not None:
        return run_module("docker_batch" if a.mode == "batch" else "docker_short", a)
    profile = (["fast","short144"] if geometry.get("d_model")==1280 and
               geometry.get("encoder_layers")==geometry.get("decoder_layers")==32
               and geometry.get("num_mel_bins")==128 else [])
    blocked = []
    a.short_graph = a.full_graph = True
    if not a.plan:
        need(a.launcher.is_file(), "point --launcher to the verified outer start.sh")
        a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        info = MODEL["inspect"](a,invoke)
        geometry, prompts = info["geometry"], list(info["prompts"])
        a.multilingual = info.get("multilingual",a.multilingual)
        profile, blocked = info["performance"]["profiles"], info["performance"]["blocked_by"]
        enabled = {x.get("mode") for x in info["operator_trials"] if x["eligible"]}
        a.short_graph, a.full_graph = "short-graph" in enabled, "fused-graph" in enabled
        plan = info.get("plan", {})
        a.turbo_ready = (a.short_graph and SHORT["turbo_matches"](geometry,a.multilingual)
                         and plan.get("context", {}).get("prompt") == 4 and plan.get("max_tokens") == 256)
        if a.live_graph == "turbo-pcm":
            need(a.turbo_ready, "turbo-pcm requires an eligible Turbo short graph with a four-token prompt")
        p2 = a.short_graph and plan.get("context", {}).get("prompt") == 2 and plan.get("max_tokens") == 256
        logits = plan.get("operators", {}).get("logits")
        a.family_mode = a.short_graph and SHORT["family_mode"](geometry,a.multilingual,prompts,plan=plan)
        if a.live_graph == "family-pcm":
            need(a.family_mode, "family-pcm requires an eligible 80-bin model with matching projection and prompt")
        a.distil_ready = (p2 and logits == [768, 51864]
                          and SHORT["distil_matches"](geometry, a.multilingual, prompts, 51864))
        if a.live_graph == "distil-pcm":
            need(a.distil_ready, "distil-pcm requires an eligible Distil-small.en short graph with a two-token prompt")
        a.select_ready = (p2 and logits == [384, 51864]
                          and SHORT["select_matches"](geometry, a.multilingual, prompts, 51864))
        if a.live_graph in ("select","pcm16","pinned") or a.select_capacity:
            need(a.select_ready,
                 "the select graph requires an eligible Tiny.en short graph with a two-token prompt")
    a.geometry = geometry
    language = a.language or (prompts[0] if prompts and len(prompts)==1 else None)
    with tempfile.TemporaryDirectory(prefix="ascendvox-input-") as tmp:
        resuming_native = a.resume_from and a.route == "native" and not a.plan
        data = (Path(tmp) if a.plan or resuming_native else a.out) / "inputs"
        samples = AUDIO["prepare"](a.samples, data, workload=a.mode, language=language, from_long=a.from_long,
                                   prefer_native=bool(profile) and a.route!="general", prompts=prompts, pyav=a.pyav,
                                   join_short=a.join_short_fit)
        if resuming_native:
            data = runpy.run_path(str(HERE/"resume_native.py"))["link_inputs"](a,data)
        report = dict(schema="ascendvox-optimize-v1", backend="direct", model_id=a.expect_id, geometry=geometry,
                      registered=str(a.registered) if a.registered else None,
                      source=a.preview, adapter=a.adapter_result,
                      input=samples, device_test_requested=not a.plan, preview_only=a.plan,
                      inspected_registration=not a.plan, native_profiles=profile,
                      native_blockers=blocked, max_wer=a.max_wer, max_wer_rise_pp=a.max_wer_rise_pp,
                      quality_basis="test_references" if samples["labelled"] else "output_comparison_only",
                      absolute_quality_limit=a.max_wer is not None)
        result, skipped = selection(a, data, samples, profile, invoke)
        if samples["workload"] == "live":
            report["min_p95_headroom_pct"] = args.min_p95_headroom_pct
        if not samples["labelled"] and samples["workload"] == "live":
            report["comparison_basis"] = "ordinary_full_window_auto_batch"
            report["max_output_word_difference_percent"] = args.max_wer_rise_pp
            report["loaded_vs_serial_growth_limit_pp"] = args.max_wer_rise_pp
        report.update(compact(result), native_skipped=skipped)
        report["route"] = result.get("route", "batch" if samples["workload"]=="batch" else None)
        if not a.plan:
            report["details"] = str(a.out / "report.json") if (a.out/"report.json").is_file() else None
    if report["selection"] and not samples["labelled"]:
        chosen = dict(report["selection"])
        if "wer_percent" in chosen and samples["workload"] == "live":
            chosen["full_window_word_difference_percent"] = chosen.pop("wer_percent")
            if "native_wer_percent" in chosen:
                chosen["serial_word_difference_percent"] = chosen.pop("native_wer_percent")
            if "wer_rise_pp" in chosen:
                chosen["word_difference_rise_pp"] = chosen.pop("wer_rise_pp")
            chosen["absolute_wer_checked"] = False
        report["selection"] = chosen
    if args.recordings:
        report["recording_inputs"] = len(args.recordings)
        report["transcription_dir"] = str(args.out / "transcripts")
    if not a.plan:
        if report["launch_file"]:
            script = Path(report["launch_file"])
            need(script.is_absolute() and script.resolve().is_relative_to(args.out),
                 "launch file outside optimization run")
            report["launch_sha256"] = hashlib.sha256(script.read_bytes()).hexdigest()
            report["command"] = shlex.join(["bash",str(script)])
            if samples["workload"] == "live":
                report["command"] = shlex.join(["bash", str(args.launcher), "serve", "--reuse", str(args.out)])
            if samples["workload"] == "batch":
                report["command"] += ' "$NEXT_ORDER"'
                report["lifecycle"] = "batch_process"
                report["resident_command"] = shlex.join(
                    ["bash", str(args.launcher), "resident", str(args.out)]) + ' "$FIRST_ORDER"'
                report["resident_idle_seconds"] = 300
                report["pool_command"] = shlex.join(["bash", str(args.launcher), "pool", str(args.out)])
                report["api_command"] = shlex.join(["bash", str(args.launcher), "api", str(args.out)])
            elif report["route"] == "native":
                report["lifecycle"] = "foreground_wait_for_ready_drain_with_ctrl_c"
            else:
                report["lifecycle"] = "direct_status_and_stop"
                report.setdefault("direct_mode", "direct")
        report["folder"] = str(args.out)
        save(args.out/"report.json", report)
    return report


def main(argv=None):
    os.umask(0o077)
    args = options(argv)
    try:
        report = execute(args)
        if (args.first_order or args.pool or args.recordings or args.try_wav or args.foreground) and not args.plan:
            print(json.dumps(dict(event="tuning",status=report["status"],reason=report["reason"],
                                  folder=str(args.out),route=(report["selection"] or {}).get("route", report["route"]))),flush=True)
        else:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),flush=True)
        if not args.plan and report.get("backend") == "direct":
            print("Explain / 查看选型依据", shlex.join(["bash", str(args.launcher), "report", str(args.out)]), file=sys.stderr)
        if report.get("recovery"):
            print("Diagnose / 查看未完结的录音", report["recovery"]["diagnose"], file=sys.stderr)
            if report["recovery"].get("retry"):
                print("Review candidates / 生成候选供复核", report["recovery"]["retry"], file=sys.stderr)
        if report["status"] == "selected":
            print("Reuse / 复用", report["command"], file=sys.stderr)
            if report.get("resident_command"):
                print("Keep loaded / 常驻接单", report["resident_command"], file=sys.stderr)
            if args.try_wav:
                print("Testing listeners, then draining / 验证各监听口后排空退出", file=sys.stderr)
            elif args.foreground or report.get("lifecycle","").startswith("foreground"):
                print("Foreground service. Wait for ready, drain clients before Ctrl+C. "
                      "前台服务，请等就绪，停止接流后按 Ctrl+C 排空。", file=sys.stderr)
            elif report.get("lifecycle") == "direct_status_and_stop":
                mode = report.get("direct_mode", "direct")
                print(f"Service / 服务管理 · bash start.sh {mode} status · bash start.sh {mode} stop", file=sys.stderr)
            elif report.get("lifecycle") == "docker_status_and_stop":
                print("Status / 状态",report["status_command"],file=sys.stderr)
                print("Drain / 排空",report["stop_command"],file=sys.stderr)
            if args.recordings:
                launch = ["bash",str(args.launcher),"transcribe","--reuse",str(args.out),
                          *map(str,args.recordings),"--out",str(args.out / "transcripts")]
                for flag,value in (("--language",args.language),("--max-order",args.max_order),
                                   ("--window-seconds",args.window_seconds),("--tail",args.tail),
                                   ("--subtitles",args.subtitles)):
                    if value is not None:
                        launch.extend([flag,str(value)])
                if args.pyav:
                    launch.append("--pyav")
                os.execvp("bash",launch)
            if args.first_order or args.pool:
                launch = ["bash",str(args.launcher),args.pool or "resident",str(args.out)]
                if args.first_order:
                    launch.append(str(args.first_order))
                if args.pool:
                    if args.pool == "api" and args.pyav:
                        launch.append("--pyav")
                    if args.port is not None:
                        launch.extend(["--port",str(args.port)])
                    if args.max_audio_seconds is not None:
                        launch.extend(["--max-audio-seconds",str(args.max_audio_seconds)])
                    for flag, value in (("--warmup",args.warmup),("--max-batch",args.max_batch),
                                        ("--wait-ms",args.pool_wait_ms),("--capacity",args.capacity)):
                        if value is not None:
                            launch.extend([flag,str(value)])
                for flag, value in (("--idle-seconds",args.idle_seconds),("--tail",args.tail),("--language",args.language)):
                    if value is not None:
                        launch.extend([flag,str(value)])
                os.execvp("bash",launch)
            if args.start:
                if report.get("backend") == "direct":
                    launch = ["bash", str(args.launcher), "serve", "--reuse", str(args.out)]
                    if args.foreground:
                        launch.append("--foreground")
                    if args.try_wav:
                        launch.extend(["--try-wav", str(args.try_wav), "--language", args.language])
                        if args.try_codec:
                            launch.extend(["--try-codec", args.try_codec])
                    os.execvp("bash", launch)
                os.execvp("bash", ["bash", report["launch_file"]])
        return 0 if report["status"] in ("planned","selected") else 1
    except FileExistsError:
        print("Choose a new output folder. 请选择新的输出目录。", file=sys.stderr)
    except SWEEP["DirectUnavailable"] as exc:
        print(json.dumps(exc.receipt, ensure_ascii=False), flush=True)
        print("Optimization incomplete. 优化未完成。", exc, file=sys.stderr)
    except (ValueError,RuntimeError,SWEEP["Incomplete"],AUDIO["TABLE"]["Problem"]) as exc:
        print("Optimization incomplete. 优化未完成。", exc, file=sys.stderr)
    except (OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError, csv.Error, wave.Error, EOFError) as exc:
        print(f"Optimization incomplete ({type(exc).__name__}). Review local files and logs.",file=sys.stderr)
    return 2


if __name__=="__main__":
    sys.exit(main())
