"""Translate a verified Whisper owner into operations for the shared scheduler."""
from dataclasses import dataclass
from typing import Any
from core.contract import Candidate, ModelRef, Request
from core.graph import fingerprint
from . import ROUTES
from .operators import requirements
from .shape import execution_plan


@dataclass(frozen=True)
class Work:
    """Typed dispatch inputs. Only verified owners may supply a registration."""
    model: ModelRef
    operation: str
    owner: Any = None
    orders: tuple = ()
    ports: tuple = ()
    root: Any = None
    weights: Any = None
    start: int = 0
    options: Any = None
    audio: Any = None


def registered(ctx, calibration=""):
    card = ctx.card
    return ModelRef("whisper", card["model_id"], card["files"]["model.safetensors"],
                    fingerprint([card["spec"], card["files"]["tokenizer.json"], card["tensor_schema_sha256"]]),
                    ctx.plan["device"], "fp32" if ctx.plan.get("dtype") == "float32" else "fp16", calibration)


def pinned(name, release, calibration=""):
    if name not in ("naijavox", "large-v3"):
        raise ValueError("unknown pinned model")
    meta = release["models"][name]
    return ModelRef("whisper", name, meta["weights_sha256"], fingerprint(meta),
                    "910B3", "fp16", calibration)


def python_ref(model):
    return registered(model._ctx, fingerprint([model._ctx.cache_key, model.calibration]))


def general_ref(ctx):
    # A direct owner has already checked its build. An eager owner can additionally
    # select a trusted profile or train from a new manifest in this process.
    tuning = getattr(ctx, "tuning", {})
    calibration = ""
    if isinstance(tuning, dict) and tuning:
        from .shape import digest
        training, validation = tuning.get("train"), tuning.get("validation")
        calibration = fingerprint([tuning.get("pin"), digest(training) if training else "",
                                   digest(validation) if validation else ""])
    ref = registered(ctx, calibration)
    return ModelRef(ref.family, ref.model_id, ref.weights, fingerprint([ref.config, ctx.cache_key]),
                    ref.device, ref.precision, ref.calibration)


class WhisperAdapter:
    family = "whisper"
    capabilities = {"online": ("short144", "direct", "eager"),
                    "offline": ("fast", "direct", "eager", "standard"),
                    "transcribe": ("eager",)}

    routes = ROUTES

    @staticmethod
    def task_for(request, payload):
        if request.operation == "transcribe":
            options = getattr(payload, "options", None)
            return (options.get("task", "transcribe") if isinstance(options, dict) else "transcribe"), "single"
        return "transcribe", {"offline": "batch", "online": "stream"}[request.operation]

    def __init__(self, backend):
        self.backend = backend

    def candidates(self, request: Request, job: Work):
        if not isinstance(job, Work) or job.model != request.model or job.operation != request.operation:
            raise ValueError("model or workload changed after binding")
        m, op, owner = job.model, job.operation, job.owner
        if owner is None:
            if self.backend.fixed_identity(m.model_id, m.calibration) != m:
                raise ValueError("wrong pinned model identity")
        if op == "transcribe":
            if owner is None or python_ref(owner) != m:
                raise ValueError("incorrect Python model owner")
            if getattr(request, "task", None) == "translate" and not owner.is_multilingual:
                raise ValueError("translation requires a multilingual Whisper checkpoint")
            return (Candidate("eager"),)
        if op == "online" and job.options is not None:
            if job.options.bound is not owner:
                raise ValueError("short options changed owner")
            if owner is None:
                if m.model_id != "naijavox":
                    raise ValueError("short profile needs the pinned short model or a registration")
            else:
                self._verify_performance(owner, m, "short144")
            return (Candidate("short144", requirements("short144", request.width)),)
        if owner is not None:
            if op == "offline" and getattr(owner, "profile", None) == "fast":
                self._verify_performance(owner, m, "fast")
                return (Candidate("fast", requirements("fast", request.width)),)
            if general_ref(owner) != m or owner.key != m.model_id:
                raise ValueError("general model owner mismatch")
            plan = execution_plan(owner.card, m.device, owner.plan["engine"])
            if plan["engine"] == "eager":
                if request.width != owner.plan.get("batch_size", 1):
                    raise ValueError("mismatched eager batch width")
                return (Candidate("eager"),)
            return (Candidate("direct", requirements("direct", request.width)),)
        if m.model_id not in ("large-v3", "naijavox"):
            raise ValueError("a registration requires its verified owner")
        if op == "online":
            return (Candidate("direct", requirements("direct", request.width)),)
        why = self.backend.batch_blockers(job)
        return (Candidate("fast", requirements("fast", request.width), tuple(why)),
                Candidate("standard", requirements("direct", 1)))

    @staticmethod
    def _verify_performance(bound, model, profile):
        if (bound.profile != profile or bound.key != model.model_id or bound.sha != model.weights
                or registered(bound.ctx, bound.data.digest) != model
                or execution_plan(bound.ctx.card)["engine"] != "direct"):
            raise ValueError("accelerated registration mismatch")

    def invoke(self, plan, job):
        if plan.request.operation == "transcribe":
            return self.backend.transcribe(job)
        if plan.profile == "short144":
            return self.backend.short(job, plan)
        if plan.profile in ("fast", "standard"):
            return self.backend.batch(job, plan)
        if job.owner is None:
            return self.backend.pinned_online(job, plan)
        if job.owner.plan["engine"] != plan.profile:
            raise ValueError("selected engine differs from the verified owner")
        return self.backend.general(job, plan)
