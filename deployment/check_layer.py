"""Build and inspect only the runtime layer and check pinned ARM64 dependencies offline."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
import tempfile


def check_wheel_metadata(dependencies, pins, check):
    """Exercise the lock contract without requiring downloaded wheels or another interpreter."""
    from build_field_kit import ARM_DIFF_ID
    from packaging.requirements import Requirement

    check(ARM_DIFF_ID == dependencies.ARM_DIFF_ID, "image builder and field kit use different ARM64 layers")
    rendered = {}
    for name, pin in pins.items():
        observed = dict(pin, requires=[str(Requirement(r)) for r in pin["requires"]])
        if name == "ml-dtypes":
            # The leading blank line in this wheel's folded License header is
            # stripped in some Python releases and retained in others.
            for excerpt in ("", "Apache License"):
                check(dependencies.verified_description(name, pin, name, dict(observed, license=excerpt)) == pin,
                      "interpreter-dependent license rendering")
            observed["license"] = "Apache License"
        rendered[name] = dependencies.verified_description(name, pin, name, observed)
    check(len(rendered) == 38 and dependencies.raw(rendered) ==
          (dependencies.ROOT / "dependencies.json").read_bytes(), "wheel metadata drift")
    name = "ml-dtypes"
    pin = pins[name]
    for key, value in (("filename", "wrong.whl"), ("bytes", pin["bytes"] + 1), ("sha256", "0" * 64),
                       ("version", "0"), ("base", "other.dist-info"), ("requires", []),
                       ("requires", ["numpy>=999"]), ("unexpected", True)):
        try:
            dependencies.verified_description(name, pin, name, dict(pin, **{key: value}))
        except ValueError:
            continue
        raise ValueError("unverified wheel field accepted: " + key)


def main(stage):
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    stage = stage.resolve(strict=True)
    sys.path.insert(0, str(stage / "tools"))
    from build_release import IMAGE, ROOT, application, check, manifest, source_file
    import verify_release
    check(ROOT == stage and IMAGE == stage / "deployment/image", "wrong builder")
    sys.path.insert(0, str(IMAGE))
    import build_image
    import dependencies
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.version import Version

    check(build_image.APP == stage / "app", "unexpected app root")
    base = json.loads((IMAGE / "cann-arm64.json").read_bytes())
    check(verify_release.BASE == base["ref"] == build_image.PIN and
          verify_release.base_layers_pin(base["image"]["layers"]) == verify_release.BASE_LAYERS_PIN and
          verify_release.ARM_DIFF_ID == dependencies.ARM_DIFF_ID,
          "standalone verifier disagrees with CANN or dependency layer pins")
    code = "torch_npu/__init__.py"
    record = "torch_npu-2.9.0.dist-info/RECORD"
    body = f"{code},sha256=demo,12\r\n{record},,\r\n".encode()
    check(dependencies.installed_name("torch", code) == code
          and dependencies.installed_name("torch-npu", "torch_npu.libs/x.so") == "_ascend/torch_npu.libs/x.so"
          and dependencies.install_record("torch-npu", body) == b"_ascend/" + body,
          "incorrect placement of optional torch_npu code or metadata")
    deps = json.loads((IMAGE / "dependencies.json").read_bytes())
    check_wheel_metadata(dependencies, deps, check)
    edges = 0
    for name, desc in deps.items():
        wheel, version, _, tags = parse_wheel_filename(desc["filename"])
        check(name == wheel and version == Version(desc["version"]), "wheel mismatch")
        check(any(t.platform == "any" or t.platform.endswith("_aarch64") for t in tags),
              "non-ARM64 dependency")
        for spec in desc["requires"]:
            req = Requirement(spec)
            actual = deps[canonicalize_name(req.name)]["version"]
            check(req.specifier.contains(actual), "unresolved dependency " + spec)
            edges += 1

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        application(out / "app.tgz")
        path, meta = build_image.build_app(out, source_file)
        expected = {"opt/whisper/app/" + k: v for k, v in manifest().items()}
        entry = (IMAGE / "entrypoint.sh").read_bytes().replace(b"\r\n", b"\n")
        expected["opt/whisper/bin/whisper-entry"] = sha256(entry).hexdigest()
        check(meta["entrypoint_sha256"] == sha256(entry).hexdigest(), "entry point metadata mismatch")
        stamp = sha256((out / "app.tgz").read_bytes()).hexdigest() + "  app.tgz\n"
        expected["opt/whisper/app.sha256"] = sha256(stamp.encode()).hexdigest()
        with tarfile.open(path, "r:gz") as archive:
            for item in archive:
                check(item.isfile() and item.name in expected, "unknown or duplicate layer item")
                executable = item.name.endswith((".sh", "/whisper-entry"))
                check(item.mode == (0o755 if executable else 0o644), "permission mismatch: " + item.name)
                check(sha256(archive.extractfile(item).read()).hexdigest() == expected.pop(item.name),
                      "layer mismatch: " + item.name)
        check(not expected, "missing files in application layer")
        print(f"PASS {meta['files']} runtime files plus entry point and checksum, "
              f"{len(deps)} package pins and {edges} dependency edges. No container started.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -B deployment/check_layer.py STAGE")
    main(Path(sys.argv[1]))
