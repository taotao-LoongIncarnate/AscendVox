"""An adapter declares candidates. The framework owns selection and isolation."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelRef:
    family: str
    model_id: str
    weights: str
    config: str
    device: str
    precision: str
    calibration: str = ""

    def __post_init__(self):
        for name in ("family", "model_id", "weights", "config", "device", "precision"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"missing model identity field: {name}")
        if not isinstance(self.calibration, str):
            raise ValueError("invalid calibration identity")


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", value) is not None


@dataclass(frozen=True)
class Request:
    model: ModelRef
    operation: str
    profile: str = "auto"
    width: int = 1

    def __post_init__(self):
        if not identifier(self.operation):
            raise ValueError("invalid operation")
        if not isinstance(self.profile, str) or not self.profile.strip():
            raise ValueError("invalid profile")
        if type(self.width) is not int or self.width < 1:
            raise ValueError("invalid physical width")


@dataclass(frozen=True, kw_only=True)
class TaskRequest(Request):
    """A semantic route bound to one of the adapter's existing entry points."""
    task: str
    mode: str

    def __post_init__(self):
        super().__post_init__()
        if not identifier(self.task) or self.mode not in ("single", "batch", "stream"):
            raise ValueError("invalid task or mode")


@dataclass(frozen=True)
class Need:
    """An exact operator contract. Empty precision inherits the model precision."""
    op: str
    layout: tuple[int, ...]
    width: int
    abi: str = ""
    precision: str = ""

    def __post_init__(self):
        if (not isinstance(self.op, str) or not self.op.strip()
                or not isinstance(self.layout, tuple) or any(type(i) is not int or i < 1 for i in self.layout)
                or type(self.width) is not int or self.width < 1
                or not all(isinstance(s, str) and (not s or s.strip()) for s in (self.abi, self.precision))):
            raise ValueError("invalid operator requirement")


@dataclass(frozen=True)
class Candidate:
    name: str
    requirements: tuple[Need, ...] = ()
    blocked_by: tuple[str, ...] = ()
    # Optional model-owned key for shape/context/decoder policies that affect
    # compiled execution without changing the checkpoint. Never put user input here.
    specialization: str = ""

    def __post_init__(self):
        if not isinstance(self.specialization, str):
            raise ValueError("invalid graph specialization")


@dataclass(frozen=True)
class Plan:
    request: Request
    profile: str
    kernels: tuple[str, ...]
    rejected: tuple[str, ...]
    graph_key: str


class Adapter(Protocol):
    family: str
    capabilities: dict[str, tuple[str, ...]]

    def candidates(self, request: Request, payload: Any) -> tuple[Candidate, ...]: ...
    def invoke(self, plan: Plan, payload: Any) -> Any: ...
