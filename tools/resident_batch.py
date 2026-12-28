#!/usr/bin/env python3
"""Keep a measured RC3 Direct batch route loaded. Submit absolute order paths on stdin.

Run with bash start.sh resident TUNING_DIR FIRST_ORDER [--out NEW_DIR].
Orders may be WAV directories, a WAV file, CSV tables or existing JSONL manifests.
Wait for an order receipt before sending the next path. Close stdin to drain.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import csv
from functools import cache
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
import runpy
import signal
import sys
import tempfile
from types import SimpleNamespace
import wave

HERE = Path(__file__).resolve().parent
BATCH = runpy.run_path(str(HERE / "auto_batch.py"))
read, sha, require = BATCH["read"], BATCH["sha"], BATCH["require"]
SHORT = BATCH["SHORT"]


def selection(root, rise=None, *, dhi_teacher=None):
    """Only consume typed evidence from a successful local Direct tuning. Never execute report strings."""
    root = root.resolve(strict=True)
    batch = root / "batch"
    report = read(root / "report.json")
    require(report["schema"] == "ascendvox-optimize-v1" and report["backend"] == "direct"
            and report["status"] == "selected" and report["route"] == "batch"
            and report["preview_only"] is False and report["inspected_registration"] is True
            and report["folder"] == str(root) and report["details"] == str(batch / "report.json"),
            "expected_selected_direct_batch")
    details = read(batch / "report.json")
    winner = report["selection"]
    model = report["model_id"]
    require(details["schema"] == "ascendvox-auto-batch-v1" and details["status"] == "selected"
            and details["model_id"] == model and winner == details["selection"]
            and winner["eligible"] is True and winner["exit_code"] == 0 and winner in details["trials"],
            "unmatched_batch_selection")
    policy = None
    if rise is not None:
        winner = BATCH["rescore"](details, rise)
        policy = dict(original_route=report["selection"]["route"], selected_route=winner["route"],
                      original_max_wer_rise_pp=details["max_wer_rise_pp"], max_wer_rise_pp=rise,
                      max_wer=details["max_wer"], measured_wer=winner["wer_percent"],
                      original_evidence=sha(batch/"report.json"), new_measurement=False)
    registered = Path(report["registered"])
    require(registered == registered.resolve(strict=True) and registered.name == model
            and re.fullmatch("(?:lv3|wsp)-[a-f0-9]{64}", model), "wrong_registration")
    card = read(registered / "model.json")
    require(card["model_id"] == model and card["files"]["model.safetensors"] == winner["weights_sha256"],
            "wrong_weights")
    route = winner["route"]
    require(route in ("ordinary", "full-dft", "full-graph", "dhi", *SHORT), "unknown_batch_route")
    calibration = batch / "dhi/calibration"
    if route == "dhi":
        data = read(calibration / "calibration_data.json")
        require(model.startswith("lv3-") and data["prepared_for"] == model
                and data["sha256"] == winner["calibration_sha256"], "wrong_calibration")
    else:
        width = winner["batch_size"]
        require(type(width) is int and 1 <= width <= 32, "invalid_width")
    if route in SHORT:
        fitted, compact = route != "short-graded", route == "short-fitted-256"
        require(winner["frames"] == (256 if compact else 288) and winner["repeat_guard"] is compact,
                "wrong_short_settings")
        if fitted:
            profile = Path(winner["profile"])
            require(profile.is_absolute() and sha(profile) == winner["profile_sha256"], "wrong_fit")
    return SimpleNamespace(out=batch, launcher=HERE.parent.parent / "start.sh", registered=registered,
                           expect_id=model, calibration=calibration, winner=winner, reselection=policy,
                           dhi_teacher=dhi_teacher or (10 if route == "dhi" else 2),
                           dhi_fit=winner.get("dhi_fit") if route == "dhi" and dhi_teacher is None else None,
                           prompts=list(card.get("spec",{}).get("prompts",{})))


@cache
def voice_table():
    return runpy.run_path(str(HERE/"voice_table.py"))


@cache
def phone_io():
    table = voice_table()
    return table["audio"], table["decoder"]()


def as_wave(source, codec, destination):
    """Keep native PCM WAVs in place. Use the tuner's decoder for phone orders."""
    if codec == "wav":
        require(source.suffix.lower() == ".wav", "expected_wav")
        try:
            with wave.open(str(source), "rb") as f:
                if f.getparams()[:3] == (1, 2, 16000):
                    return source, None
        except (EOFError, wave.Error):
            # wave does not handle A-law or mu-law RIFF headers on Python 3.11.
            pass
    audio, decoder = phone_io()
    pcm, _, _ = audio(source, codec, decoder)
    require(0 < len(pcm) <= 960000, "expected_at_most_30_s")
    destination.parent.mkdir(mode=0o700, exist_ok=True)
    with wave.open(str(destination), "wb") as f:
        f.setparams((1,2,16000,0,"NONE","NONE"))
        f.writeframes(pcm)
    return destination, hashlib.sha256(pcm).hexdigest()


def order_manifest(a, source, index):
    """Make a production manifest with every order row, without a calibration split."""
    source = source.resolve(strict=True)
    if source.is_file() and source.suffix.lower() not in (".wav", ".csv"):
        return source
    fallback = a.language or (a.prompts[0] if len(a.prompts)==1 else None)
    target = a.run / f"input-{index:03d}.jsonl"
    seen = set()
    with target.open("x",encoding="utf-8") as out:
        def check(path, key, lang, pin=None, codec="wav"):
            require(path.is_file(), "expected_audio_file")
            require(lang in a.prompts, "use_registered_language")
            require(key and key not in seen, "duplicate_request_id")
            seen.add(key)
            return path, key, lang, pin, codec, a.run/f"audio-{index:03d}"/f"{len(seen):06d}.wav"

        def convert(item):
            path, key, lang, pin, codec, destination = item
            path, converted = as_wave(path, codec, destination)
            if converted:
                require(not pin or pin == converted, "converted_pcm_mismatch")
                pin = converted
            row = dict(request_id=key, language=lang, path=str(path))
            if pin:
                row["pcm_sha256"] = pin
            return json.dumps(row, ensure_ascii=False)

        def add(path, key, lang):
            print(convert(check(path, key, lang)), file=out)

        if source.is_dir():
            for path in sorted(source.rglob("*")):
                if not path.is_file() or path.suffix.lower() != ".wav":
                    continue
                rel = path.relative_to(source)
                lang = voice_table()["folder_language"](rel, fallback, a.prompts)
                add(path,rel.as_posix(),lang)
        elif source.suffix.lower()==".csv":
            def inputs(f):
                for i,row in enumerate(csv.DictReader(f,strict=True),1):
                    require(row.get("role") in (None,"","test"), "supply_production_audio_only")
                    yield check(source.parent/row["path"], row.get("request_id") or f"clip-{i:06d}",
                        row.get("language") or fallback, row.get("pcm_sha256"), row.get("codec") or "wav")
            # Phone FIR filtering can run concurrently. Keep submission bounded
            # and emit in input order, including mixed WAV and raw phone rows.
            with source.open(encoding="utf-8-sig",newline="") as f, ExitStack() as stack:
                rows = inputs(f)
                pool = None
                while chunk := list(islice(rows, 32)):
                    if pool is None and sum(x[4] in ("pcma","pcmu","s16le") for x in chunk) >= 4:
                        phone_io()
                        pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
                    for line in (pool.map if pool else map)(convert, chunk):
                        print(line, file=out)
        else:
            add(source,source.name,fallback)
    require(seen, "empty_order")
    return target


def check_plan(a, plan):
    winner = a.winner
    route = winner["route"]
    require(plan["model_id"] == a.expect_id and plan["weights_sha256"] == winner["weights_sha256"]
            and plan["device"] == "910B3" and plan["dtype"] == "float16"
            and plan["batch_size"] == winner["batch_size"]
            and plan["eager_frontend"] == ("full" if route == "ordinary" else "npu-dft"),
            "changed_owner_or_width")
    if route == "ordinary" or route == "full-dft":
        require("encoder_trial" not in plan and "decoder_trial" not in plan
                and plan["batch_request"] == "auto", "unexpected_graph")
    else:
        require(plan["encoder_trial"]["mode"] == ("short-graph" if route in SHORT else "fused-graph")
                and plan["decoder_trial"]["mode"] == "vector-graph", "missing_graph")
    if route != "ordinary":
        require(plan["eos_interval"] == 4, "wrong_eos_interval")
    if route in SHORT:
        sw = plan["short_window"]
        require(sw["profile_sha256"] == winner["profile_sha256"] if route != "short-graded"
                else sw["method"] == "graded_5_2_v1" and sw.get("profile_sha256") is None, "wrong_positions")
        require(sw["rows"] == winner["frames"] and plan.get("short_repeat_guard") ==
                ("periodic_suffix_20_v1" if winner["repeat_guard"] else None), "wrong_window")
    else:
        require("short_window" not in plan and plan["context"]["encoder"] == 1500, "expected_full_window")


class CachedTail:
    """Use the smallest already captured width that fits an unseen tail.

    Duplicate only a row of this batch. The engine counts physical rows,
    while no padding can reach user outputs or their audio denominator.
    """
    def __init__(self, owner, policy="reuse"):
        self.infer = owner.transcribe_batch
        self.widths = owner.widths
        self.policy = policy
        self.reset()

    def reset(self):
        self.padding = self.probe = 0

    def __call__(self, requests):
        n = len(requests)
        width = min((k for k in self.widths if k >= n), default=n)
        if width == n or self.policy == "exact":
            return self.infer(requests)
        # On the first tail, compare the same PCM and prompts at both widths.
        # The exact answer is returned even if the probe changes a single token.
        exact = self.infer(requests) if self.policy == "auto" else None
        rows = self.infer(requests + [requests[0]] * (width - n))
        require(len(rows) == width, "incomplete_physical_batch")
        self.padding += width - n
        if exact is not None:
            self.probe += n
            self.policy = "reuse" if rows[:n] == exact else "exact"
            return exact
        return rows[:n]


@contextmanager
def resident_dispatch(args):
    """A measured resident handles one real WAV or more from the first order.

    RC3 estimates cold batch profitability from the initial list alone. The
    following orders are unknown to that dispatcher. Scope the lower size
    threshold to this measured session and keep its WAV and prompt checks.
    """
    import fast807
    from offline.orders import wav_orders
    from registered_rank import _bindings
    if wav_orders([args.manifest],args.prompts,minimum=10):
        yield
        return

    def eligible(orders,model,languages=None):
        return bool(model == args.expect_id and languages and list(orders)==[args.manifest]
                    and wav_orders([args.manifest],languages,minimum=1))

    with _bindings(fast807,eligible=eligible):
        yield


def session_type(q):
    """Reuse the reviewed DHI local protocol, lifecycle, idle deadline and lock. Only adapt the eager loop."""
    class Session(q.Session):
        def __init__(self, args, events, channel):
            super().__init__(args, events, channel)
            self.route = args.winner["route"]
            self.tail = None
            if self.route != "dhi":
                self.live = args.run / "batch"

        def next_path(self):
            path = super().next_path()
            if path is None:
                return
            try:
                return order_manifest(self.args, path, self.sent)
            except (ValueError, KeyError, TypeError, csv.Error) as exc:
                raise q.Invalid(str(exc) if type(exc) is ValueError else "invalid_order") from None

        def invoke(self):
            if self.route == "dhi":
                with resident_dispatch(self.args), ExitStack() as stack:
                    if self.args.dhi_teacher > 2:
                        teacher = runpy.run_path(str(HERE/"dhi_teacher.py"))
                        self.teacher = stack.enter_context(teacher["teacher_batches"](
                            self.args.calibration, self.args.dhi_teacher))
                        if self.args.dhi_fit is not None:
                            reuse = runpy.run_path(str(HERE/"dhi_fit.py"))["resident"]
                            self.fit = stack.enter_context(reuse(self.args.calibration, self.args.dhi_fit, teacher))
                    return super().invoke()
            import eager_backend
            import model_cli
            from registered_rank import _bindings
            original = eager_backend.offline
            a = self.args
            self.first_pin = sha(a.manifest)

            def stream(ctx, owner, orders, start):
                q.check(orders == [a.manifest] and start == q.START and ctx.key == a.expect_id
                        and ctx.run == self.live, "unexpected_owner")
                check_plan(a, ctx.plan)
                if a.tail != "exact":
                    self.tail = CachedTail(owner, a.tail)
                    with _bindings(owner, transcribe_batch=self.tail):
                        return original(ctx, owner, self.eager_orders(), start)
                return original(ctx, owner, self.eager_orders(), start)

            # Use the identical CLI path and typed settings as run-batch.sh for predeclared hot orders.
            cmd = BATCH["command"](a, self.route, a.winner["batch_size"], multiple=True, arm=a.winner)
            os.environ["ASCENDVOX_EAGER_FRONTEND"] = cmd[cmd.index("--frontend") + 1]
            argv = cmd[cmd.index("--") + 1:] + ["--manifest", str(a.manifest), "--run", str(self.live)]
            with _bindings(eager_backend, offline=stream):
                return model_cli.cli(argv, q.START)

        def orders(self, first, owner):
            # The native B1 tail handles 1–9 rows without padding or a model switch.
            ready = self.ready = read(self.live/"performance-ready.json")
            q.check(first == self.args.manifest and ready["native_ready"] is True and ready["profile"] == "fast"
                    and ready["route"] == "DHI" and ready["model_id"] == self.args.expect_id == owner.key
                    and ready["weights_sha256"] == owner.sha and ready["calibration_inputs"] == owner.data.digest
                    and ready["calibration_key"] == owner.result["calibration_key"], "owner_mismatch")
            extra = {}
            if hasattr(self, "fit"):
                q.check(self.fit["mode"] in ("restored", "refit")
                        and owner.result.get("fit_source") == self.fit.get("source")
                        and ready["graph_key"] == owner.plan["graph_key"], "fit_source_mismatch")
                extra["dhi_fit"] = self.fit["mode"]
            self.notify("ready", route="DHI", calibration_key=ready["calibration_key"], **extra)
            yield from self.stream_orders(owner)

        def eager_orders(self):
            # The original engine checks WAVs, language and optional PCM hashes
            # and enforces the short-window duration. Never decode a WAV twice.
            self.ready = True
            self.notify("ready", route=self.route, batch_size=self.args.winner["batch_size"])
            yield from self.stream_orders()

        def stream_orders(self, owner=None):
            path = self.args.manifest
            while path is not None and not self.stop and not self.broken:
                try:
                    q.check(path.is_file(), "missing_manifest")
                    pin = sha(path)
                    q.check(self.sent or pin == self.first_pin, "first_manifest_changed")
                    idx = self.sent
                    if owner is not None:
                        from offline.orders import wav_orders
                        q.check(wav_orders([path], owner.langs, minimum=1),"need_registered_wavs")
                except (q.Invalid, OSError) as exc:
                    self.reject(exc)
                    return
                if self.stop:
                    break
                self.sent += 1
                self.notify("accepted", index=idx, manifest_sha256=pin)
                if self.tail:
                    self.tail.reset()
                yield path
                q.check(sha(path) == pin, "manifest_changed")
                if owner is None:
                    self.eager_commit(idx, pin)
                else:
                    self.dhi_commit(idx, path, pin)
                try:
                    path = self.next_path()
                except (q.Invalid, OSError) as exc:
                    self.reject(exc)
                    return

        def dhi_commit(self, idx, path, pin):
            base = self.live / "outputs" / f"{idx:03d}"
            trace = read(base.with_suffix(".trace.json"))
            n = trace["count"]
            if n >= 10:
                return super().commit(idx, path, pin)
            # A genuine B1 remainder has no full-width projection calls.
            engine = read(base.with_suffix(".engine.json"))
            seconds = (trace["finish"] - trace["begin"]) / 1e9
            q.check(0 < n < 10 and engine["choice"] == "DHI" and engine["order_calls"] == 0 and not trace["schedule"]
                    and 0 <= trace["failed"] <= n and seconds == trace["elapsed_s"] > 0,
                    "invalid_remainder")
            ok = trace["failed"] == trace["empty"] == 0
            if ok:
                q.check(len(trace["trace"]) == n and all(x["b1"] is True for x in trace["trace"]),
                        "invalid_b1_remainder")
            receipt = dict(index=idx, manifest_sha256=pin, output_sha256=sha(base.with_suffix(".jsonl")),
                           count=n, failed=trace["failed"], empty=trace["empty"], fc1_calls=engine["order_calls"],
                           processing_s=seconds, tail="b1", state="complete" if ok else "incomplete",
                           complete_x=trace["complete_x"] if ok else None)
            if idx == 0:
                receipt["cold_s"] = trace["cold_s"]
            self.receipts.append(receipt)
            self.notify("order", **receipt)

        def eager_commit(self, idx, pin):
            prefix = self.live / "outputs" / f"{idx:03d}"
            output = prefix.with_suffix(".jsonl")
            trace = read(prefix.with_suffix(".trace.json"))["summary"]
            count, failed, empty = trace["count"], trace["failed"], trace["empty"]
            ns = trace["finish"] - trace["begin"]
            samples = trace["sample_count"]
            q.check(trace["number"] == idx and count > 0 and ns > 0 and trace["elapsed_s"] == ns / 1e9
                    and 0 <= failed <= count and 0 <= empty <= count, "wrong_order_receipt")
            ok = failed == empty == trace["no_eos"] == 0 and trace["all_complete"] is True
            if ok:
                q.check(trace["success_samples"] == samples, "wrong_audio_length")
            receipt = dict(index=idx, manifest_sha256=pin, output_sha256=sha(output), count=count,
                           failed=failed, empty=empty, no_eos=trace["no_eos"], processing_s=ns / 1e9,
                           padding_rows=self.tail.padding if self.tail else 0,
                           probe_rows=self.tail.probe if self.tail else 0,
                           tail=self.tail.policy if self.tail else "exact",
                           audio_s=samples / 16000, complete_x=samples / 16000 / (ns / 1e9) if ok else None,
                           state="complete" if ok else "incomplete")
            self.receipts.append(receipt)
            self.notify("order", **receipt)

        def complete(self, rc):
            if self.route == "dhi":
                result = super().complete(rc)
                if hasattr(self, "fit"):
                    summary = read(self.live / "summary.json")
                    plan = read(self.live / "metadata.json")["execution_plan"]
                    restored = self.fit["mode"] == "restored"
                    q.check(summary["new_calibration"] is (not restored) and plan["disk_replay"] is restored
                            and plan.get("fit_source") == self.fit.get("source")
                            and summary.get("dhi_fit") == (self.fit if restored else None), "fit_receipt_mismatch")
                    result["dhi_fit"] = self.fit
                if hasattr(self,"teacher") and self.teacher["mode"] != "not_called":
                    result["dhi_teacher"] = self.teacher
                return result
            s = read(self.live / "summary.json")
            check_plan(self.args, s["execution_plan"])
            q.check(rc in (0, 2) and self.ready and s["stopped_cleanly"] is True
                    and s["engine"] == "eager" and s["model"] == self.args.expect_id
                    and s["start_ns"] == q.START <= s["ready_ns"] <= s["exit_ns"]
                    and len(s["orders"]) == self.sent == len(self.receipts), "unfinished_session")
            for i, receipt in enumerate(self.receipts):
                order = s["orders"][i]
                q.check(order["number"] == i and order["elapsed_s"] == receipt["processing_s"]
                        and all(order[k] == receipt[k] for k in ("count", "failed", "empty", "no_eos")),
                        "mismatched_final_receipt")
            padding = sum(r["padding_rows"] for r in self.receipts)
            probes = sum(r["probe_rows"] for r in self.receipts)
            if rc == 0:
                q.check(s["calls"] == sum(r["count"] for r in self.receipts) + padding + probes,
                        "wrong_physical_row_count")
            return dict(padding_rows=padding, probe_rows=probes, tail=self.tail.policy if self.tail else "exact",
                        startup_s=(s["ready_ns"] - q.START) / 1e9, through_exit_s=(s["exit_ns"] - q.START) / 1e9,
                        native_exit=rc, summary_sha256=sha(self.live / "summary.json"))
    return Session


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("tuning_dir", type=Path)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--plan", action="store_true", help="inspect a measured choice without starting the device")
    parser.add_argument("--max-wer-rise-pp", type=float,
                        help="reselect from existing labelled trials with this group WER budget in percentage points")
    parser.add_argument("--dhi-teacher", type=int, choices=(2,4,10,20),
                        help="force a new DHI fit (2 for original). Default reuses a verified fit or tries width 10")
    parser.add_argument("--language", help="default prompt for WAV or CSV orders (e.g. en)")
    parser.add_argument("--out", type=Path, help="new private session folder")
    parser.add_argument("--idle-seconds", type=int, default=300)
    parser.add_argument("--tail", choices=("auto", "exact", "reuse"), default="auto",
                        help="auto checks one actual tail for identical output before reusing captured widths. "
                             "Use exact to avoid padding and possible token changes")
    opts = parser.parse_args()
    if opts.idle_seconds <= 0:
        parser.error("use a positive idle timeout")
    if not opts.plan and opts.manifest is None:
        parser.error("supply a first order")
    q = SimpleNamespace(**runpy.run_path(str(HERE.parent / "native/native_dhi_queue.py")))
    try:
        args = selection(opts.tuning_dir, opts.max_wer_rise_pp, dhi_teacher=opts.dhi_teacher)
        if args.dhi_teacher != 2 and args.winner["route"] != "dhi":
            parser.error("--dhi-teacher requires a selected DHI route")
        if opts.plan:
            print(json.dumps(dict(route=args.winner["route"], model_id=args.expect_id, reselection=args.reselection,
                                  device_checked=False, min_first_order=1,
                                  dhi_fit_requested=args.dhi_fit is not None,
                                  dhi_teacher=args.dhi_teacher if args.winner["route"]=="dhi" else None,
                                  short_window=args.winner["route"] in SHORT)))
            return 0
        app = q.direct()
        args.language = opts.language
        args.idle_seconds = opts.idle_seconds
        args.tail = opts.tail
        if args.winner["route"] not in (*SHORT, "full-graph"):
            if args.tail == "reuse":
                parser.error("--tail reuse requires a selected Direct graph route")
            args.tail = "exact"
        if opts.out is None:
            args.run = Path(tempfile.mkdtemp(prefix="session-", dir=args.out))
        else:
            args.run = opts.out.resolve()
            require(not opts.out.is_symlink() and not any(args.run.is_relative_to(p)
                    for p in (app.parent, args.registered, args.calibration)), "separate_output_required")
            args.run.mkdir(mode=0o700, parents=True, exist_ok=False)
        args.manifest = order_manifest(args,opts.manifest,0)
        channel = os.dup(1)
        with (args.run / "worker.log").open("xb") as log, (args.run / "events.jsonl").open("xb") as events:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            session = session_type(q)(args, events, channel)
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, session.request_stop)
            session.notify("session", folder=str(args.run), model_id=args.expect_id, route=session.route, tail=args.tail,
                           reselection=args.reselection,
                           output_dir=str(session.live / "outputs"), quality_approved=False)
            return session.run()
    except (q.Invalid, OSError, ValueError, TypeError, KeyError, AttributeError, csv.Error) as exc:
        print("Resident batch startup failed. Check the selected Direct report, model and paths.",
              str(exc) if type(exc) is ValueError else type(exc).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
