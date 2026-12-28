"""Lightweight discovery. Only explicit registration can add a provider."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path
import re
import sys
from threading import RLock
from types import MappingProxyType
from typing import Any, Callable, Mapping


class Unavailable(RuntimeError):
    """An installation, dependency or task is missing. Never substitutes weights."""


HERE = Path(__file__).resolve().parent
ROOT = HERE / "_runtime" if (HERE / "_runtime").is_dir() else HERE.parent
APP = ROOT if (ROOT / "av_paths.py").is_file() else ROOT / "app"
_LOCK = RLock()
TASKS = ("transcribe", "translate", "synthesize")
COMMANDS = frozenset(("models", "doctor", "inspect", "prepare", "preview", "serve", "batch", *TASKS))
_FAMILY = re.compile(r"[a-z][a-z0-9]*(?:_[a-z][a-z0-9]*)*")


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise Unavailable("duplicate release field")
        result[name] = value
    return result


def _record(path):
    if path.is_symlink() or path.resolve(strict=True) != path or path.stat().st_size > 1024**2:
        raise Unavailable("invalid SDK record: " + path.name)
    record = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if (not isinstance(record, dict) or record.get("schema") != 2 or not record.get("files")
            or not isinstance(record["files"], dict)
            or not all(name.startswith("ascendvox/") and isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin)
                       for name, pin in record["files"].items())
            or not all(isinstance(record.get(k), str) and record[k]
                       for k in ("family", "sdk", "core_sha256", "version"))):
        raise Unavailable("invalid SDK record: " + path.name)
    return record


@lru_cache(maxsize=1)
def _release():
    path = HERE / "_build.json"
    if not path.exists() and not path.is_symlink():
        if any((HERE / name).exists() for name in ("_providers", "_libraries", "_runtime")):
            raise Unavailable("the AscendVox core record is missing")
        return None
    build = _record(path)
    for key in ("bundled", "bundled_libraries"):
        names = build.get(key)
        if (not isinstance(names, list) or not all(isinstance(f, str) and _FAMILY.fullmatch(f) for f in names)
                or names != sorted(set(names))):
            raise Unavailable("invalid AscendVox build selection")
    if (build["family"] != "core" or (build["bundled_libraries"] and not build["bundled"])
            or set(build["bundled"]) & set(build["bundled_libraries"])):
        raise Unavailable("invalid AscendVox build selection")
    return build


def _components(build, role):
    """A sealed bundle uses an explicit list. A component core accepts installed records."""
    shared = role == "library"
    directory = HERE / ("_libraries" if shared else "_providers")
    bundled = bool(build["bundled"])
    names = (build["bundled_libraries" if shared else "bundled"] if bundled
             else sorted(p.stem for p in directory.glob("*.json")))
    for family in names:
        if not _FAMILY.fullmatch(family) or family in COMMANDS or family == "core":
            raise Unavailable("invalid provider name")
        path = directory / (family + ".json")
        record = _record(path)
        owner = "ascendvox" if bundled else "ascendvox-" + family.replace("_", "-")
        if (record["family"] != family or record.get("owner") != owner or record.get("role") != role
                or any(record[k] != build[k] for k in ("sdk", "core_sha256"))
                or not isinstance(record.get("libraries"), dict)
                or not isinstance(record.get("inventory"), str) or not re.fullmatch("[0-9a-f]{64}", record["inventory"])
                or (shared and record["libraries"])
                or (not shared and f"ascendvox/_{family}.py" not in record["files"])):
            raise Unavailable("incompatible component for this SDK: " + family)
        yield family, path, record


def _providers(build, shared=None):
    """Require the exact library release and native inventory before importing a provider."""
    if shared is None:
        shared = list(_components(build, "library"))
    installed = {name: [item["version"], item["inventory"]] for name, _, item in shared}
    required = set()
    for family, path, record in _components(build, "model"):
        if family in installed:
            raise Unavailable("ambiguous component: " + family)
        for library, identity in record["libraries"].items():
            if library not in installed or installed[library] != identity:
                raise Unavailable(f"{family} needs a compatible {library} library")
            required.add(library)
        yield family, path, record
    if build["bundled"] and required != installed.keys():
        raise Unavailable("unexpected shared library in bundle")


def verify_installation():
    """Check installed code and data against the wheel records, on explicit request only."""
    from base64 import urlsafe_b64encode
    from hashlib import sha256
    from importlib.metadata import Distribution, distribution

    build = _release()
    if build is None:
        raise Unavailable("file verification requires an installed AscendVox wheel")
    if _record(HERE / "_build.json") != build:
        raise Unavailable("core record changed, restart after installing an update")
    libraries = list(_components(build, "library"))
    providers = list(_providers(build, libraries))
    records = [("core", HERE / "_build.json", build), *libraries, *providers]
    seen, owners, declared = set(), {}, {}
    for family, marker, record in records:
        owner = record.get("owner", "ascendvox")
        version = build["version"] if owner == "ascendvox" else record["version"]
        if owner not in owners:
            dist = distribution(owner)
            if dist.version != version or Path(dist.locate_file("ascendvox")).resolve() != HERE:
                raise Unavailable("another installation owns " + owner)
            owners[owner] = {str(entry): entry.hash for entry in dist.files or ()}
            declared[owner] = set()
        for name, pin in {**record["files"], marker.relative_to(HERE.parent).as_posix(): None}.items():
            path = HERE.parent / name
            if (not name.startswith("ascendvox/") or name.casefold() in seen or not path.is_file()
                    or path.resolve() != path or path.relative_to(HERE.parent).as_posix() != name):
                raise Unavailable("missing or ambiguous installed file: " + name)
            seen.add(name.casefold())
            declared[owner].add(name)
            digest = sha256(path.read_bytes())
            key = owners[owner].get(name)
            expected = urlsafe_b64encode(digest.digest()).decode("ascii").rstrip("=")
            if ((path != marker and digest.hexdigest() != pin)
                    or not key or key.mode != "sha256" or key.value != expected):
                raise Unavailable("installed file differs from release: " + name)
    for owner, entries in owners.items():
        package_files = {n for n in entries if n.startswith("ascendvox/") and not n.endswith(".pyc")}
        if declared[owner] != package_files:
            raise Unavailable("incomplete provider records for " + owner)
    # Removing a component's marker must not look like a successful pip
    # uninstall. Other distributions, e.g. a standalone HTTP client, may
    # use the same project prefix while owning no files in this package.
    for metadata in HERE.parent.glob("ascendvox_*-*.dist-info"):
        dist = Distribution.at(metadata)
        if dist.name not in owners and any(str(p).startswith("ascendvox/") for p in dist.files or ()):
            raise Unavailable("unregistered or overlapping component: " + dist.name)
    declared_names = set().union(*declared.values())
    for path in HERE.rglob("*"):
        name = path.relative_to(HERE.parent)
        if path.is_symlink():
            raise Unavailable("linked file in SDK: " + name.as_posix())
        if path.is_dir() or (path.suffix == ".pyc" and path.parent.name == "__pycache__"):
            continue
        if name.as_posix() not in declared_names:
            raise Unavailable("unregistered installed file: " + name.as_posix())
    return dict(files=len(seen), versions={"core": build["version"], **{k: r["version"] for k, _, r in providers}},
                libraries={k: r["version"] for k, _, r in libraries})


def _owner(name, origin):
    if not origin or Path(origin).resolve() != ROOT.joinpath(*name.split("."), "__init__.py"):
        raise Unavailable(f"another {name!r} package is already loaded, use a clean environment")


def _routes(family):
    """Read family-owned descriptors without activating the legacy workers."""
    if ROOT == HERE / "_runtime":
        return import_module(f"._runtime.models.{family}", __package__).ROUTES
    for name in ("models", f"models.{family}"):
        module = sys.modules.get(name)
        origin = getattr(find_spec(name), "origin", None) if module is None else getattr(module, "__file__", None)
        _owner(name, origin)
    return import_module(f"models.{family}").ROUTES


def _activate():
    """Use legacy absolute imports only when opening a worker or its tools."""
    with _LOCK:
        for name in ("core", "kernels", "models", "sdk", "audio", "offline", "serving", "tools"):
            module = sys.modules.get(name)
            if module is not None and (ROOT / name / "__init__.py").exists():
                _owner(name, getattr(module, "__file__", None))
        if not sys.path or sys.path[0] != str(ROOT):
            if str(ROOT) in sys.path:
                sys.path.remove(str(ROOT))
            sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class Endpoint:
    """One Python call. Streaming endpoints return a closeable iterator."""
    call: Callable[..., Any]
    streaming: str | None = None
    validate: Callable[..., None] | None = None


@dataclass(frozen=True)
class TaskCommand:
    """Configure one family's task arguments and return its JSON-ready result."""
    arguments: Callable[..., None]
    run: Callable[..., dict]


@dataclass(frozen=True)
class Provider:
    """One model family. The provider retains ownership of loading and inference."""
    name: str
    routes: Mapping[tuple[str, str], str]
    dependencies: tuple[tuple[str, str], ...]
    open: Callable[..., Any]
    inspect: Callable[..., dict]
    command: Callable[[list[str]], int] | None = None
    open_task: Callable[..., Any] | None = None
    prepare: Callable[..., dict] | None = None
    prepare_arguments: Callable[[Any], None] | None = None
    endpoints: Mapping[tuple[str, str], Endpoint] = field(default_factory=dict)
    workflows: Mapping[str, str] = field(default_factory=dict)
    clients: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    commands: Mapping[str, TaskCommand] = field(default_factory=dict)
    preview_text: Callable[..., str] | None = None

    def __post_init__(self):
        # Do not expose mutable class attributes from the model adapter. Each
        # catalog may share this immutable provider without leaking edits.
        object.__setattr__(self, "routes", MappingProxyType(dict(self.routes)))
        object.__setattr__(self, "dependencies", tuple(tuple(row) for row in self.dependencies))
        object.__setattr__(self, "endpoints", MappingProxyType(dict(self.endpoints)))
        object.__setattr__(self, "workflows", MappingProxyType(dict(self.workflows)))
        object.__setattr__(self, "clients", MappingProxyType(dict(self.clients)))
        object.__setattr__(self, "commands", MappingProxyType(dict(self.commands)))

    def missing(self):
        return tuple(dist for module, dist in self.dependencies if find_spec(module) is None)

    def describe(self):
        tasks = {}
        for task, mode in self.routes:
            tasks.setdefault(task, []).append(mode)
        calls = [{"task": task, "mode": mode, "streaming": endpoint.streaming}
                 for (task, mode), endpoint in self.endpoints.items()]
        return {"family": self.name, "tasks": tasks, "python": calls, "workflows": dict(self.workflows),
                "clients": list(self.clients), "commands": list(self.commands),
                "preview_text": self.preview_text is not None, "missing_packages": self.missing()}

    def endpoint(self, task, mode, *, require=None):
        endpoint = self.endpoints.get((task, mode))
        if endpoint is None:
            raise Unavailable(f"{self.name} has no Python endpoint for {task}/{mode}")
        if require is not None and endpoint.streaming != require:
            raise Unavailable(f"{self.name} offers {endpoint.streaming} streaming for {task}, requested {require}")
        return endpoint


class Registry:
    """A caller-owned catalog. Discovery never opens weights or starts a device."""
    def __init__(self):
        self._providers = {}

    def register(self, provider: Provider):
        def valid(value):
            return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", value) is not None

        if (not isinstance(provider, Provider) or not valid(provider.name) or provider.name in COMMANDS
                or provider.name in self._providers or not provider.routes
                or not callable(provider.inspect) or not callable(provider.open)
                or (provider.command is not None and not callable(provider.command))
                or any(value is not None and not callable(value)
                       for value in (provider.open_task, provider.prepare, provider.prepare_arguments, provider.preview_text))
                or (provider.prepare_arguments is not None and provider.prepare is None)):
            raise ValueError("invalid or duplicate model provider")
        for dep in provider.dependencies:
            if (len(dep) != 2 or not isinstance(dep[0], str) or not dep[0].isidentifier()
                    or not isinstance(dep[1], str) or not dep[1].strip()):
                raise ValueError("use a top-level Python module and a distribution name")
        for key, operation in provider.routes.items():
            if (not isinstance(key, tuple) or len(key) != 2 or not valid(key[0])
                    or key[1] not in ("single", "batch", "stream") or not valid(operation)):
                raise ValueError("invalid model route")
        for key, endpoint in provider.endpoints.items():
            if (key not in provider.routes or not isinstance(endpoint, Endpoint) or not callable(endpoint.call)
                    or (endpoint.validate is not None and not callable(endpoint.validate))
                    or (key[1] == "stream" and endpoint.streaming not in ("windowed", "native", "output", "duplex"))
                    or (key[1] != "stream" and endpoint.streaming is not None)):
                raise ValueError("invalid Python endpoint or stream semantics")
        for action, native in provider.workflows.items():
            if action not in ("serve", "batch") or not valid(native) or provider.command is None:
                raise ValueError("invalid worker command")
        for protocol, factory in provider.clients.items():
            if not valid(protocol) or not callable(factory):
                raise ValueError("invalid client protocol or factory")
        for task, command in provider.commands.items():
            if (task not in TASKS or (task, "single") not in provider.endpoints
                    or not isinstance(command, TaskCommand)
                    or not callable(command.arguments) or not callable(command.run)):
                raise ValueError("invalid task command or missing single-request endpoint")
        self._providers[provider.name] = provider
        return self

    def get(self, family, *, task=None, mode="single"):
        provider = self._providers.get(family)
        if provider is None:
            raise Unavailable(f"family {family!r} is absent from this build, run 'ascendvox models'")
        if task is None and mode != "single":
            raise Unavailable("choose a task when selecting an execution mode")
        if task is not None and (task, mode) not in provider.routes:
            raise Unavailable(f"{family} does not implement {task}/{mode}")
        return provider

    def describe(self):
        return [item.describe() for item in self._providers.values()]

    def dispatch(self, family, workflow, argv):
        """Forward an entire argv to one worker, preserving its validation and exit status."""
        provider = self.get(family)
        native = provider.workflows.get(workflow)
        if native is None:
            raise Unavailable(f"{family} does not implement {workflow}")
        return provider.command([native, *argv])

    def open_client(self, family, *args, protocol="http", **options):
        """Choose a transport independently of engine and weight availability."""
        factory = self.get(family).clients.get(protocol)
        if factory is None:
            raise Unavailable(f"{family} has no client for {protocol!r}")
        return factory(*args, **options)

    def open(self, family, source, *, task=None, mode="single", **options):
        provider = self.get(family, task=task, mode=mode)
        try:
            if task is not None and provider.open_task is not None:
                return provider.open_task(source, task=task, mode=mode, **options)
            return provider.open(source, **options)
        except ModuleNotFoundError as exc:
            raise Unavailable(f"{family} needs {exc.name!r}, check the {family} installation") from exc

    def inspect(self, family, source, **options):
        provider = self.get(family)
        try:
            return provider.inspect(source, **options)
        except ModuleNotFoundError as exc:
            raise Unavailable(f"{family} inspection requires {exc.name!r}") from exc

    def prepare(self, family, source, *, output=None, **options):
        """Use only the selected family's verifier. A missing destination means read-only."""
        provider = self.get(family)
        if provider.prepare is None:
            raise Unavailable(f"{family} has no checkpoint preparation tool")
        try:
            return provider.prepare(source, output=output, **options)
        except ModuleNotFoundError as exc:
            raise Unavailable(f"{family} preparation requires {exc.name!r}") from exc


@lru_cache(maxsize=1)
def _installed():
    """Provider modules live for the process lifetime. Never cache a mutable Registry."""
    build = _release()
    if build is None:
        # Native kits and the source checkout predate Python distribution metadata.
        names = [name for name in ("whisper", "cosyvoice2", "parakeet", "nemotron", "canary")
                 if (HERE / ("_" + name + ".py")).is_file() and (ROOT / "models" / name / "__init__.py").is_file()]
    else:
        names = [family for family, _, _ in _providers(build)]
    providers = []
    for name in names:
        provider = import_module("._" + name, __package__).PROVIDER
        if provider.name != name:
            raise Unavailable("provider identity differs from its release: " + name)
        providers.append(provider)
    return tuple(providers)


def registry():
    """Create a fresh catalog with only the providers present in this package."""
    result = Registry()
    for provider in _installed():
        result.register(provider)
    return result
