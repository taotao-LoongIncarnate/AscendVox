"""Select a reproducible Python distribution without importing a model or scanning its neighbors."""
import ast
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import runpy
import tomllib

CORE = "deployment/sdk/core.sha256"
CORE_SHA256 = "cac062f55cbf96e89dcad94d4545a265d9c49885d199b8583c829fa7f7def7ba"
LAYOUT = "deployment/layout.json"
SUPPORT = ("deployment/sdk_wheel.py", "deployment/sdk_backend.py", "deployment/sdk_manifest.py",
           "deployment/profiles.py", "tools/check_dist.py", CORE, LAYOUT, "pyproject.toml")
# Legacy native kits retain these three example contracts. The Python SDK
# describes reservations in models/__init__.py without importing their sources.
RESERVED = {"models/" + name + "/__init__.py" for name in ("paraformer", "qwen_asr", "sensevoice")}
NAME = re.compile(r"[a-z][a-z0-9]*(?:_[a-z][a-z0-9]*)*")
COMMANDS = {"models", "doctor", "inspect", "prepare", "preview", "serve", "batch",
            "transcribe", "translate", "synthesize"}
VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:\.dev(?:0|[1-9][0-9]*))?")
SYSTEM = {"requires": ["hatchling==1.27.0"], "build-backend": "sdk_backend", "backend-path": ["deployment"]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def local(root, name):
    require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_./+-]+", name), "invalid input name")
    rel = PurePosixPath(name)
    require(not rel.is_absolute() and rel.parts and ".." not in rel.parts and rel.as_posix() == name,
            "unsafe SDK path: " + name)
    path = root / name
    require(path.is_file() and path.resolve(strict=True) == path, "missing or linked SDK source: " + name)
    return path


def constant(root, file, name):
    tree = ast.parse(local(root, file).read_bytes())
    values = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(lhs, ast.Name) and lhs.id == name for lhs in node.targets)]
    require(len(values) == 1, "missing or ambiguous " + name)
    return values[0]


def canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("ascii")


def digest(data):
    return sha256(data).hexdigest()


def selection(config, settings=None):
    """PEP 517 settings choose one frozen component or a nonempty independent bundle."""
    require(settings is None or isinstance(settings, dict) and set(settings) <= {"models", "component"},
            "supported build settings: models or component")

    def parse(data):
        require(set(data) in ({"models"}, {"component"}), "select models or component, never both")
        key = next(iter(data))
        value = data[key]
        if isinstance(value, str):
            value = value.split(",")
        require(isinstance(value, list) and value
                and all(isinstance(v, str) and NAME.fullmatch(v) and v not in COMMANDS for v in value)
                and len(value) == len(set(value)), "invalid or duplicate SDK selection")
        if key == "component":
            require(len(value) == 1, "choose one component")
            return {"component": value[0]}
        require("core" not in value, "the common SDK is already included in a bundle")
        return {"models": sorted(value)}

    frozen = config.get("frozen", False)
    require(type(frozen) is bool, "invalid SDK freeze marker")
    configured = {key: v for key, v in config.items() if key != "frozen"}
    selected = parse(settings or configured)
    if frozen:
        require(selected == parse(configured), "a source distribution cannot change its selected models")
    return selected


def descriptor(root, name):
    """A family owns its version, requirements, non-code files and native inventory authority."""
    require(NAME.fullmatch(name) and name != "core" and name not in COMMANDS, "invalid SDK family name")
    file = f"deployment/sdk/{name}.json"
    spec = json.loads(local(root, file).read_bytes(), object_pairs_hook=unique)
    required = {"name", "version", "inventory", "data", "layout_sha256", "requirements", "licenses"}
    require(isinstance(spec, dict) and set(spec) - {"role", "libraries", "profiles"} - required in (
        {"authority", "constant"}, {"inventory_sha256"}) and required <= spec.keys() and name == spec["name"]
        and all(isinstance(spec[k], str) for k in ("version", "inventory", "layout_sha256"))
        and VERSION.fullmatch(spec["version"])
        and re.fullmatch("[0-9a-f]{64}", spec["layout_sha256"]),
        "invalid SDK descriptor: " + name)
    if "inventory_sha256" in spec:
        require(isinstance(spec["inventory_sha256"], str) and re.fullmatch("[0-9a-f]{64}", spec["inventory_sha256"]),
                "invalid inventory pin")
    else:
        require(isinstance(spec["authority"], str) and isinstance(spec["constant"], str)
                and re.fullmatch(r"[A-Z][A-Z0-9_]*", spec["constant"]), "invalid inventory authority")
    spec.setdefault("role", "model")
    spec.setdefault("libraries", [])
    for key in ("data", "requirements", "licenses", "libraries"):
        values = spec[key]
        require(isinstance(values, list) and all(isinstance(v, str) and v for v in values)
                and len(set(values)) == len(values), "invalid " + key)
    require(spec["role"] in ("model", "library")
            and (spec["role"] == "model" or not (spec["libraries"] or spec["requirements"]))
            and all(NAME.fullmatch(v) and v not in COMMANDS and v not in ("core", name)
                    for v in spec["libraries"]), "invalid shared library requirements")
    require(all(v.startswith("licenses/") for v in spec["licenses"]), "unexpected notice source")
    constraint = r"(?:==|>=|<=|<|>)[0-9]+(?:\.[0-9]+)*"
    pattern = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?" + constraint + "(?:," + constraint + ")*"
    profiles = spec.get("profiles", {})
    require(isinstance(profiles, dict) and (not profiles or spec["role"] == "model")
            and all(NAME.fullmatch(k) and isinstance(v, list) and v for k, v in profiles.items()),
            "invalid inference profiles")
    for group in (spec["requirements"], *profiles.values()):
        require(all(isinstance(dep, str) and re.fullmatch(pattern, dep) for dep in group),
                "only versioned index packages are allowed")
        requirements(group)
    return file, spec


def requirements(group):
    """Replace constraints only by exact normalized package name within one profile."""
    indexed = {re.sub("[-_.]+", "-", re.split("[=<>]", item, 1)[0]).lower(): item for item in group}
    require(len(indexed) == len(group), "duplicate dependency name")
    return indexed


def extras(specs, component):
    groups = {}
    for family, spec in specs.items():
        if spec["role"] != "model":
            continue
        base = requirements(spec["requirements"])
        for profile, changes in {"": [], **spec.get("profiles", {})}.items():
            # Keep legacy extras. Components also support [cpu] and [ascend].
            # Bundles qualify all groups, so models can choose independent stacks.
            name = profile if component and profile else "-".join(filter(None, (family, profile)))
            key = name.replace("_", "-")
            require(key not in groups, "ambiguous dependency group: " + key)
            groups[key] = list((base | requirements(changes)).values())
    return groups


def inventory_pin(root, spec):
    if "inventory_sha256" in spec:
        return spec["inventory_sha256"]
    return constant(root, spec["authority"], spec["constant"])


def components(root, names, *, allow_library=False):
    """Resolve named, independently owned libraries. Never scan adjacent model files."""
    selected = {name: descriptor(root, name) for name in names}
    require(allow_library or all(spec["role"] == "model" for _, spec in selected.values()),
            "select a shared library with component, not models")
    dependencies = {key for _, spec in selected.values() for key in spec["libraries"]}
    for key in sorted(dependencies):
        if key not in selected:
            selected[key] = descriptor(root, key)
        require(selected[key][1]["role"] == "library", "expected a shared library: " + key)
    return dict(sorted(selected.items()))


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate descriptor field")
        result[key] = value
    return result


def metadata(base, choice, specs, sdk_version):
    project = {k: base[k] for k in ("description", "readme", "requires-python", "keywords", "classifiers",
                                   "license", "urls")}
    project["name"] = "ascendvox"
    project["version"] = sdk_version
    component = choice.get("component")
    if component:
        role = "core SDK" if component == "core" else specs[component]["role"] + " component"
        project["description"] = f"AscendVox {role} ({component}) for local speech inference"
    if component is None:
        # Keep archive and dist-info names bounded as more providers arrive.
        # Hash only the ordered release identities so reusing a version with
        # different bytes still fails the independent release comparison.
        releases = {k: v["version"] for k, v in specs.items()}
        label = ".".join(k.replace("_", ".") + "." + version for k, version in releases.items())
        if len(label) > 96:
            label = "bundle.h" + digest(canonical(releases))
        project["version"] += "+" + label
    if component in (None, "core"):
        project["scripts"] = {"ascendvox": "ascendvox.cli:console"}
    else:
        project["name"] += "-" + component.replace("_", "-")
        project["version"] = specs[component]["version"]
        # Exact public core only. Ordinary == would also match a local bundle
        # which already owns its providers' paths.
        project["dependencies"] = ["ascendvox===" + sdk_version, *(
            "ascendvox-" + key.replace("_", "-") + "===" + specs[key]["version"]
            for key in sorted(specs[component]["libraries"]))]
    project["license-files"] = sorted({"LICENSE", "NOTICE.md", "licenses/Apache-2.0.txt",
                                       *(f for spec in specs.values() for f in spec["licenses"])})
    project["optional-dependencies"] = extras(specs, component)
    return project


def pyproject(project, choice):
    """Generate static packaging metadata for a portable, selection-locked sdist."""
    def table(title, entries):
        return ["[" + title + "]", *(k + " = " + json.dumps(v, ensure_ascii=False)
                                     for k, v in entries.items()), ""]
    lines = table("build-system", SYSTEM)
    lines += table("project", {k: v for k, v in project.items() if not isinstance(v, dict)})
    for name in ("scripts", "optional-dependencies", "urls"):
        if project.get(name):
            lines += table("project." + name, project[name])
    lines += table("tool.ascendvox", {"frozen": True, **choice})
    lines += table("tool.hatch.build", {"reproducible": True, "ignore-vcs": True,
                                        "only-include": ["__sdk_explicit_files_only__"]})
    lines += table("tool.hatch.build.hooks.custom", {"path": "deployment/sdk_wheel.py"})
    return "\n".join(lines).encode("utf8")


@dataclass(frozen=True)
class Build:
    project: dict
    choice: dict
    files: dict           # Real source -> installed name.
    sources: set          # Required sdist members, including the two projections.
    projections: dict     # Frozen project metadata and filtered native layout.
    markers: dict         # Generated wheel-only ownership and content records.
    libraries: tuple      # Explicit shared implementation components, never providers.

    def source(self, root, name):
        return self.projections[name] if name in self.projections else local(root, name).read_bytes()

    def stage(self, root, target):
        for name in sorted(self.sources):
            output = target / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as stream:
                stream.write(self.source(root, name))


def plan(root, settings=None):
    root = Path(root).resolve(strict=True)
    config = tomllib.loads(local(root, "pyproject.toml").read_text("utf8"))
    require(config["build-system"] == SYSTEM, "unexpected SDK build backend")
    options = dict(config["tool"]["ascendvox"])
    base = config["project"] if options.get("frozen") else options.pop("project")
    choice = selection(options, settings)
    component = choice.get("component")
    families = choice.get("models", [] if component == "core" else [component])
    sdk_version = constant(root, "ascendvox/__init__.py", "__version__")
    require(isinstance(sdk_version, str) and VERSION.fullmatch(sdk_version), "invalid SDK release")
    if not options.get("frozen"):
        require(base["name"] == "ascendvox" and base["version"] == sdk_version,
                "SDK version differs from project metadata")

    profiles = runpy.run_path(str(local(root, "deployment/profiles.py")))
    require(digest(local(root, CORE).read_bytes()) == CORE_SHA256, "unexpected common SDK manifest")
    core = profiles["read_pins"](root / CORE)
    inventories = {"core": core}
    specs, support = {}, set(SUPPORT)
    selected = components(root, families, allow_library=component is not None)
    libraries = tuple(k for k, (_, v) in selected.items() if v["role"] == "library")
    for family, (file, spec) in selected.items():
        inventory = local(root, spec["inventory"])
        require(digest(inventory.read_bytes()) == inventory_pin(root, spec),
                "unexpected manifest: " + spec["inventory"])
        pins = profiles["read_pins"](inventory)
        if family == "whisper":
            pins = {k: v for k, v in pins.items() if k not in RESERVED}
        # Older native kit manifests include the common SDK. New components
        # pin only what they own and use the independently checked core.
        if "inventory_sha256" in spec:
            require(not pins.keys() & core.keys(), "component duplicates common SDK paths: " + family)
        else:
            require(all(pins.get(k) == v for k, v in core.items()), "common SDK inputs differ for " + family)
        if spec["role"] == "model":
            require(f"ascendvox/_{family}.py" in pins and f"models/{family}/__init__.py" in pins,
                    "missing provider or model for " + family)
        else:
            require(pins.keys() - core.keys(), "empty shared library: " + family)
        require(set(spec["data"]) <= pins.keys(), "unverified package data")
        support.update((file, spec["inventory"]))
        if "authority" in spec:
            support.add(spec["authority"])
        specs[family], inventories[family] = spec, pins

    targets = {k for pins in inventories.values() for k in pins}
    layout = profiles["read_layout"](local(root, LAYOUT), targets=targets)
    for family, spec in specs.items():
        view = {k: layout[k] for k in inventories[family] if k in layout}
        require(digest(canonical(view)) == spec["layout_sha256"], "unexpected layout for " + family)
    require(all(layout.get(k) == k for k in core), "invalid common SDK mapping")
    # This performs the same verification as the native builders, including
    # non-Python mapped sources. Only the selected projection is in scope.
    profiles["verify_profiles"](root, layout, inventories)
    project = metadata(base, choice, specs, sdk_version)
    projections = {"pyproject.toml": pyproject(project, choice), LAYOUT: canonical(layout)}
    if options.get("frozen"):
        for name, expected in projections.items():
            require(local(root, name).read_bytes() == expected, "changed sdist projection: " + name)

    owners, files, markers, paths = {}, {}, {}, set()
    for family, pins in inventories.items():
        common = family == "core"
        installed = {}
        items = {name: (layout[name], pin) for name, pin in pins.items() if name in layout}
        data = set(specs[family]["data"]) if not common else set()
        if family == "whisper":
            legacy = {name: ("app/" + name, pin) for name, pin in pins.items()
                      if name not in layout and (name.endswith(".py") or name in data)
                      and not name.startswith(("checks/", "reference/"))}
            items = profiles["compose"](items, legacy)
            items["SHA256SUMS"] = ("app/SHA256SUMS", digest(local(root, "app/SHA256SUMS").read_bytes()))
            data.add("SHA256SUMS")
        for target, (name, pin) in sorted(items.items()):
            if not common and target in core:
                continue
            require(target not in owners, "multiple owners for " + target)
            owners[target] = family
            require(not target.startswith("models/") or common or target.startswith(f"models/{family}/"),
                    "foreign model in " + family)
            if not target.endswith(".py") and target not in data:
                continue
            require(digest(local(root, name).read_bytes()) == pin, "SDK input changed: " + name)
            dest = target if target.startswith("ascendvox/") else "ascendvox/_runtime/" + target
            require(not target.startswith(("ascendvox/_runtime/", "ascendvox/_providers/", "ascendvox/_libraries/"))
                    and dest != "ascendvox/_build.json" and dest.casefold() not in paths,
                    "ambiguous SDK file: " + name)
            paths.add(dest.casefold())
            support.add(name)
            if component is None or component == family:
                require(name not in files, "duplicate SDK file: " + name)
                files[name] = dest
                installed[dest] = pin
        if installed:
            record = dict(schema=2, family=family, sdk=sdk_version, core_sha256=CORE_SHA256, files=installed)
            if common:
                record.update(version=project["version"], bundled=families, bundled_libraries=list(libraries))
                markers["ascendvox/_build.json"] = canonical(record)
            else:
                spec = specs[family]
                required = {key: [specs[key]["version"], inventory_pin(root, specs[key])]
                            for key in spec["libraries"]}
                record.update(version=spec["version"], owner=project["name"], role=spec["role"],
                              inventory=inventory_pin(root, spec), libraries=required)
                directory = "_libraries" if family in libraries else "_providers"
                markers[f"ascendvox/{directory}/{family}.json"] = canonical(record)
    support.update(layout.values())
    support.update((project["readme"], *project["license-files"]))
    for name in support:
        local(root, name)
    return Build(project, choice, files, support, projections, markers, libraries)


def inputs(root, settings=None):
    """Compatibility view of real input paths for source review."""
    build = plan(root, settings)
    return build.project, build.files, build.sources
