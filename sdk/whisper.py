"""Compose the generic SDK with the local Whisper workers and verified registries."""
from pathlib import Path
import json
import sys

from models.whisper.adapter import Work, registered, pinned, general_ref, python_ref
from . import Client


def runtime_path():
    here = Path(__file__).resolve().parents[1]
    app = here if (here / "launcher.py").is_file() else here / "app"
    if not (app / "av_paths.py").is_file():
        raise RuntimeError("missing local inference backend")
    if str(app) not in sys.path:
        sys.path.insert(0, str(app))
    return app


def fixed(name, calibration=""):
    release = json.loads((runtime_path() / "release.json").read_bytes())
    return pinned(name, release, calibration)


def pinned_online(model, weight, run, ports):
    ref = fixed(model)
    work = Work(ref, "online", weights=weight, root=run, ports=tuple(ports))
    return Client().online(ref, work, profile="direct")


def short(options):
    bound = options.bound
    if bound is not None:
        ref = registered(bound.ctx, bound.data.digest)
    else:
        from serving.short import load
        startup = load(options.calibration / "manifest.jsonl")
        ref = fixed("naijavox", startup.digest)
    work = Work(ref, "online", bound, options=options)
    return Client().online(ref, work, profile="short144", width=16)


def batch(orders, name, weights, root, started, policy=None, bound=None):
    if policy not in (None, "fast", "auto"):
        raise ValueError("invalid batch policy")
    if bound is not None:
        if bound.key != name or policy != "fast":
            raise ValueError("wrong registered batch owner")
        ref = registered(bound.ctx, bound.data.digest)
        profile = "fast"
    else:
        ref = fixed(name)
        # The original public 'auto' means the standard policy. A default or fast
        # public order can fall back for small or mixed input. Explicit registered
        # fast orders remain strict.
        profile = "standard" if policy == "auto" else "auto"
    work = Work(ref, "offline", bound, orders=orders, weights=weights, root=root, start=started)
    return Client().offline(ref, work, profile=profile, width=200)


def general(ctx, task, orders, ports, start):
    ref = general_ref(ctx)
    work = Work(ref, task, ctx, tuple(orders), tuple(ports), start=start)
    return Client().run(ref, task, work, profile=ctx.plan["engine"], width=ctx.plan.get("batch_size", 1))


def transcribe(model, audio, options):
    ref = python_ref(model)
    work = Work(ref, "transcribe", model, options=options, audio=audio)
    return Client().transcribe(ref, work, profile="eager", width=options["batch_size"])


class Backend:
    """Keep model execution imports lazy. Planning cannot start a worker."""
    fixed_identity = staticmethod(fixed)

    @staticmethod
    def batch_blockers(job):
        if job.model.model_id != "naijavox":
            return ("fixed checkpoint has no DHI profile",)
        from fast807 import eligible
        allowed = eligible([Path(p) for p in job.orders], job.model.model_id)
        return () if allowed else ("need WAV orders and ten supported rows in an order",)

    @staticmethod
    def pinned_online(job, plan):
        from models.whisper.pinned import online
        return online(runtime_path(), job.model.model_id, job.weights, job.root, job.ports)

    @staticmethod
    def short(job, plan):
        from serving.short import run_owner
        return run_owner(job.options, plan)

    @staticmethod
    def batch(job, plan):
        import fast807
        if plan.rejected:
            print("OFFLINE_FALLBACK", json.dumps(plan.rejected), flush=True)
        policy = "fast" if plan.profile == "fast" else "auto"
        return fast807._execute(job.orders, job.model.model_id, job.weights, job.root,
                                job.start, policy, registered=job.owner)

    @staticmethod
    def general(job, plan):
        from model_runtime import _execute
        return _execute(job.owner, job.operation, list(job.orders), list(job.ports), job.start)

    @staticmethod
    def transcribe(job):
        return job.owner._transcribe(job.audio, **job.options)
