"""Review or update pins for named inputs. A single-family review never re-signs the core."""
import argparse
import json
from pathlib import Path
import re
import tomllib

if __package__:
    from .profiles import read_layout, read_pins as entries, verify_profiles
    from . import sdk_manifest as sdk
else:
    from profiles import read_layout, read_pins as entries, verify_profiles
    import sdk_manifest as sdk

ROOT = Path(__file__).resolve().parents[1]
KIT_MANIFESTS = {"app/kit/SHA256SUMS", "app/kit/app/fullserve157/SHA256SUMS",
                 "app/kit/app/fullserve157/private.sha256",
                 "app/reference/fullserve143/SHA256SUMS", "app/reference/fullserve143/private.sha256"}


def pack(table):
    return "".join(pin + "  " + name + "\n" for name, pin in sorted(table.items())).encode("ascii")


def replace_constant(path, name, new_pin):
    code, count = re.subn(r'(?m)^' + name + r' = "[0-9a-f]{64}"$', f'{name} = "{new_pin}"',
                          path.read_text("utf-8"))
    if count != 1:
        raise ValueError("unexpected pin format: " + path.name)
    return code


def whisper_files(inventory, changed):
    # Never re-sign inner manifests here. Verify every nested pin against
    # the *proposed* outer table, including the externally provided assets.
    for name in sorted(KIT_MANIFESTS):
        path = sdk.local(ROOT, name)
        if pack(entries(path)) != path.read_bytes():
            raise ValueError("noncanonical manifest: " + name)
        for child, pin in entries(path).items():
            key = (path.parent / child).relative_to(ROOT / "app").as_posix()
            if inventory.get(key) != pin:
                raise ValueError("review nested pin: " + key)
    live = sdk.local(ROOT, "app/live812/sources812.sha256")
    release = sdk.local(ROOT, "app/release.json")
    for path in (live, release):
        if sdk.digest(path.read_bytes()) != inventory[path.relative_to(ROOT / "app").as_posix()]:
            raise ValueError("unexpected derived input: " + path.name)
    live_data = pack(entries(live) | changed)
    meta = json.loads(release.read_bytes())
    meta["registration"]["sources812"] = sdk.digest(live_data)
    metadata = sdk.canonical(meta)
    inventory["live812/sources812.sha256"] = sdk.digest(live_data)
    inventory["release.json"] = sdk.digest(metadata)
    return {live: live_data, release: metadata}


def mapping_digest(family, pins, layout):
    omit = sdk.RESERVED if family == "whisper" else ()
    return sdk.digest(sdk.canonical({k: layout[k] for k in pins if k in layout and k not in omit}))


def refresh(names, write, add_to=(), family=None):
    config = None
    if family is not None:
        families = [family]
    else:
        config = tomllib.loads(sdk.local(ROOT, "pyproject.toml").read_text("utf8"))
        matrix = config["tool"].get("ascendvox-matrix", config["tool"]["ascendvox"])
        families = matrix["models"] + matrix.get("libraries", [])
        if len(set(families)) != len(families):
            raise ValueError("duplicate SDK component")
    if set(add_to) - set(families):
        raise ValueError("--add-to must name a selected family")
    core_path = sdk.local(ROOT, sdk.CORE)
    if sdk.digest(core_path.read_bytes()) != sdk.CORE_SHA256:
        raise ValueError("unexpected common SDK manifest")
    core = entries(core_path)
    profiles, descriptors = {}, {}
    for key in families:
        file, spec = descriptors[key] = sdk.descriptor(ROOT, key)
        listing = sdk.local(ROOT, spec["inventory"])
        if sdk.digest(listing.read_bytes()) != sdk.inventory_pin(ROOT, spec):
            raise ValueError("unexpected inventory for " + key)
        pins = profiles[key] = entries(listing)
        if "inventory_sha256" in spec:
            if core.keys() & pins.keys():
                raise ValueError("component overlaps the core: " + key)
        elif not core.items() <= pins.items():
            raise ValueError("unexpected common pins for " + key)
    bundled_core = {k for k, (_, spec) in descriptors.items() if "authority" in spec}
    layout = read_layout(ROOT / sdk.LAYOUT, targets=profiles[family] if family and not add_to else None)
    for key, pins in profiles.items():
        if mapping_digest(key, pins, layout) != descriptors[key][1]["layout_sha256"]:
            raise ValueError("review existing layout for " + key)
    paths = {k: layout.get(k, "app/" + k) for k in profiles.get("whisper", {})}
    paths.update(layout)
    protected = {"live812/sources812.sha256", "release.json", "SHA256SUMS"}
    short = {}
    for name in names:
        path = sdk.local(ROOT, name)
        targets = [target for target, source in paths.items() if source == name]
        if (not targets or not (path.suffix in (".py", ".asc", ".cpp", ".h", ".sh") or name in KIT_MANIFESTS
                                or name in ("models/whisper/public_checkpoints.json", "tools/cv2_studio.html"))):
            raise ValueError("review source mappings first: " + name)
        data = path.read_bytes()
        data.decode("utf-8")
        for target in targets:
            if target in protected:
                raise ValueError("derived file: " + name)
            pin = sdk.digest(data)
            owners = {key for key, pins in profiles.items() if target in pins}
            if target in layout:
                owners.update(add_to)
            if not owners:
                raise ValueError("name the runtime(s) with --add-to for " + name)
            if family and target in core:
                raise ValueError("use a full review for shared SDK code: " + name)
            if not family and len(owners) > 1:
                if owners != bundled_core or layout[target] != target or not target.endswith(".py"):
                    raise ValueError("review shared SDK ownership: " + name)
                core[target] = pin
            for key in sorted(owners):
                profiles[key][target] = pin
            print(name, "->", target, sorted(owners), pin)
            if "whisper" in owners and target.startswith("live812/"):
                short[target.removeprefix("live812/")] = pin

    updates = whisper_files(profiles["whisper"], short) if "whisper" in profiles else {}
    selected = {k: v for k, v in layout.items() if k in profiles[family]} if family else layout
    verify_profiles(ROOT, selected, profiles)
    for key, pins in profiles.items():
        file, spec = descriptors[key]
        if "inventory_sha256" in spec:
            if core.keys() & pins.keys():
                raise ValueError("component overlaps the core: " + key)
        elif not core.items() <= pins.items():
            raise ValueError("review shared SDK file: " + key)
        listing = sdk.local(ROOT, spec["inventory"])
        updates[listing] = pack(pins)
        digest = sdk.digest(updates[listing])
        if "inventory_sha256" in spec:
            if spec["inventory_sha256"] != digest:
                spec["inventory_sha256"] = digest
                updates[sdk.local(ROOT, file)] = (json.dumps(spec, indent=2) + "\n").encode()
        else:
            builder = sdk.local(ROOT, spec["authority"])
            code = replace_constant(builder, spec["constant"], digest)
            if key == "whisper":
                code, size = re.subn(r'len\(members\) == \d+', f'len(members) == {len(pins)+1}', code)
                if size != 1:
                    raise ValueError("unexpected Whisper builder format")
            updates[builder] = code.encode()
        print(key, "entries", len(pins), "inventory", digest)
        projected = mapping_digest(key, pins, layout)
        if projected != spec["layout_sha256"]:
            # Pre-existing mappings were checked above. Only explicitly
            # added paths can extend this family's source projection.
            if key not in add_to:
                raise ValueError("review new mappings for " + key)
            spec["layout_sha256"] = projected
            updates[sdk.local(ROOT, file)] = (json.dumps(spec, indent=2) + "\n").encode()
            print(key, "layout", projected)
    if not family:
        manifest = sdk.local(ROOT, "deployment/sdk_manifest.py")
        updates[core_path] = pack(core)
        digest = sdk.digest(updates[core_path])
        updates[manifest] = replace_constant(manifest, "CORE_SHA256", digest).encode()
        print("SDK shared entries", len(core), "inventory", digest)
        for kit, members in config["tool"].get("ascendvox-matrix", {}).get("kits", {}).items():
            if not sdk.NAME.fullmatch(kit) or not members or len(members) != len(set(members)):
                raise ValueError("invalid combined native kit")
            listing = sdk.local(ROOT, f"deployment/{kit}/sources.sha256")
            builder = sdk.local(ROOT, f"deployment/{kit}/package.py")
            if sdk.digest(listing.read_bytes()) != sdk.constant(ROOT, str(builder.relative_to(ROOT)), "SOURCES_SHA256"):
                raise ValueError("unexpected native kit inventory: " + kit)
            combined = core.copy()
            for key in members:
                if key not in profiles or profiles[key].keys() & combined.keys():
                    raise ValueError("missing or duplicate native kit owner: " + key)
                combined.update(profiles[key])
            updates[listing] = pack(combined)
            digest = sdk.digest(updates[listing])
            updates[builder] = replace_constant(builder, "SOURCES_SHA256", digest).encode()
            print(kit, "entries", len(combined), "inventory", digest)
    if write:
        for path, data in updates.items():
            if path.read_bytes() != data:
                path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--family", help="review private model files without reading any other model")
    parser.add_argument("--add-to", action="append", default=[],
                        help="explicitly assign new mapped paths to a runtime (repeatable)")
    args = parser.parse_args()
    refresh(args.paths, args.write, args.add_to, args.family)
