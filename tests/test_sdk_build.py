"""Check the SDK's trusted input set independently of Hatchling and pip."""
from base64 import urlsafe_b64encode
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.cpu import prepare
from deployment import refresh
from deployment.sdk_manifest import canonical, digest, inputs, plan
from tools.check_dist import check_metadata, check_names, record
from tools.check_models import STAGED, installed_inputs
from tools.check_sdk_builds import compare_releases


def bundle_extras(names):
    return {name + suffix for name in names for suffix in ("", "-cpu", "-ascend")}


class BuildTests(unittest.TestCase):
    def test_independent_installed_suites_need_only_their_test_programs(self):
        for family, cases in STAGED.items():
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                files = installed_inputs(family)
                self.assertEqual(files, sorted(set(files)))
                for name in files:
                    self.assertTrue(name.startswith(("tests/", "tools/")))
                    self.assertTrue(name.endswith(".py"))
                    self.assertNotIn("cv2" if family == "whisper" else "whisper", name)
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / name, root / name)
                for option, expected in (("--list", cases), ("--inputs", files)):
                    out = subprocess.check_output(
                        [sys.executable, "-IBS", "tools/check_models.py", family, "--installed", option],
                        cwd=root, text=True, timeout=30)
                    self.assertEqual(out.splitlines(), expected)
                self.assertTrue(all(f"tests/test_{name}.py" in files for name in cases))

    def test_immutable_releases_allow_independent_updates_and_partial_checks(self):
        def pair(version, value):
            return {"ascendvox_whisper-" + version + ext: {"sha256": digest(value)}
                    for ext in ("-py3-none-any.whl", ".tar.gz")}

        old = {"provider-whisper": pair("1.0.1", b"installed"), "unrelated": pair("1.0.0", b"earlier")}
        same = {"only": pair("1.0.1", b"installed")}
        self.assertEqual(compare_releases(old, same), sorted(same["only"]))
        self.assertEqual(compare_releases(old, {"next": pair("1.0.2", b"new")}), [])
        with self.assertRaisesRegex(ValueError, "different contents"):
            compare_releases(old, {"only": pair("1.0.1", b"wrong")})
        with self.assertRaisesRegex(ValueError, "wheel and one sdist"):
            compare_releases({"empty": {}}, same)

    def copy_inputs(self, build, root):
        for name in sorted(build.sources):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)

    def test_shared_implementations_are_disjoint_and_not_models(self):
        families = ["whisper", "cosyvoice2", "canary", "parakeet", "nemotron"]
        joined = plan(ROOT, {"models": families})
        self.assertEqual(joined.libraries, ("fastconformer", "transducer"))
        self.assertEqual(plan(ROOT, {"models": list(reversed(families))}), joined)
        self.assertEqual(set(joined.project["optional-dependencies"]), bundle_extras(set(families)))
        self.assertRegex(joined.project["version"], r"\+bundle\.h[0-9a-f]{64}$")
        self.assertNotEqual(joined.project["version"], plan(ROOT, {"models": families[:-1]}).project["version"])
        owners = {}
        for name in ("core", *joined.libraries, *families):
            part = plan(ROOT, {"component": name})
            self.assertFalse(set(owners) & part.files.keys())
            self.assertFalse(set(owners.values()) & set(part.files.values()))
            owners.update(part.files)
            if name in joined.libraries:
                with self.assertRaisesRegex(ValueError, "shared library"):
                    plan(ROOT, {"models": name})
                self.assertEqual(part.project["optional-dependencies"], {})
                self.assertEqual(list(part.markers), ["ascendvox/_libraries/" + name + ".json"])
        self.assertEqual(owners, joined.files)

    def test_sparse_provider_sources_do_not_need_an_aggregate_or_its_builder(self):
        for family in ("parakeet", "nemotron", "canary"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                root, options = Path(tmp), {"component": family}
                part = plan(ROOT, options)
                self.copy_inputs(part, root)
                for file in ("deployment/nvidia_speech/sources.sha256", "deployment/nvidia_speech/package.py"):
                    self.assertFalse((root / file).exists())
                    (root / file).write_bytes(b"!not reviewed!")
                for sibling in {"parakeet", "nemotron", "canary", "whisper", "cosyvoice2"} - {family}:
                    self.assertFalse((root / "models" / sibling).exists())
                    (root / "deployment/sdk" / (sibling + ".json")).write_bytes(b"{")
                self.assertEqual(part, plan(root, options))
                libraries = {"fastconformer"} if family == "canary" else {"fastconformer", "transducer"}
                self.assertEqual(set(part.libraries), libraries)
                self.assertEqual(len(part.project["dependencies"]), len(libraries) + 1)
                for library in libraries:
                    release = plan(root, {"component": library})
                    marker, = release.markers.values()
                    record = json.loads(marker)
                    binding = json.loads(next(iter(part.markers.values())))["libraries"][library]
                    self.assertEqual(binding, [record["version"], record["inventory"]])
                    self.assertIn(release.project["name"] + "===" + record["version"], part.project["dependencies"])
                target = root / "kernels/fusion/decision.asc"
                target.write_bytes(target.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "unverified runtime source"):
                    plan(root, options)

    def test_descriptor_cannot_make_a_provider_an_implicit_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.copy_inputs(plan(ROOT, {"models": "parakeet,canary"}), root)
            descriptor = root / "deployment/sdk/parakeet.json"
            original = json.loads(descriptor.read_bytes())
            for libraries in (["parakeet"], ["canary"], ["core"], ["../other"], ["transducer", "transducer"]):
                descriptor.write_bytes(canonical(dict(original, libraries=libraries)))
                with self.subTest(libraries=libraries), self.assertRaises(ValueError):
                    plan(root, {"component": "parakeet"})
            descriptor.write_bytes(canonical(dict(original, inventory_sha256="0" * 64)))
            with self.assertRaisesRegex(ValueError, "manifest"):
                plan(root, {"component": "parakeet"})
            self.assertEqual(plan(root, {"component": "canary"}), plan(ROOT, {"component": "canary"}))
            descriptor.write_bytes(canonical(original))
            helper = root / "deployment/sdk/fastconformer.json"
            helper.write_bytes(canonical(dict(json.loads(helper.read_bytes()), libraries=["transducer"])))
            with self.assertRaisesRegex(ValueError, "shared library"):
                plan(root, {"component": "parakeet"})

    def test_explicit_bundles_cannot_silently_change(self):
        both = plan(ROOT)
        self.assertEqual(plan(ROOT, {"models": "whisper,cosyvoice2"}), both)
        self.assertEqual(plan(ROOT, {"models": ["cosyvoice2", "whisper"]}), both)
        for options in ({"models": ""}, {"models": []}, {"models": "core"}, {"models": "Whisper"},
                        {"models": "whisper,"}, {"component": "whisper,cosyvoice2"},
                        {"models": "whisper,whisper"}, {"models": "../secret"}, {"model": "whisper"},
                        {"component": "core", "models": "whisper"}, {"models": "whisper,missing"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(ROOT, options)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            both.stage(ROOT, root)
            self.assertEqual(plan(root), both)
            with self.assertRaisesRegex(ValueError, "cannot change"):
                plan(root, {"models": "whisper"})
            config = root / "pyproject.toml"
            config.write_bytes(config.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "projection"):
                plan(root)

    def test_only_owners_ship_files_and_each_provider_owns_its_release(self):
        both = plan(ROOT)
        core = plan(ROOT, {"component": "core"})
        self.assertFalse(core.project["optional-dependencies"])
        self.assertFalse(any(k.startswith("models/") and k != "models/__init__.py" for k in core.sources))
        self.assertEqual(list(core.markers), ["ascendvox/_build.json"])
        self.assertEqual(list(core.project["scripts"]), ["ascendvox"])
        installed = dict(core.files)
        for family in both.choice["models"]:
            provider = plan(ROOT, {"component": family})
            standalone = plan(ROOT, {"models": family})
            self.assertFalse(set(installed) & provider.files.keys())
            self.assertFalse(set(installed.values()) & set(provider.files.values()))
            self.assertFalse(provider.project.get("scripts"))
            self.assertEqual(provider.project["name"], "ascendvox-" + family)
            self.assertEqual(provider.project["dependencies"], ["ascendvox===" + core.project["version"]])
            self.assertEqual(set(provider.project["optional-dependencies"]), {family, "cpu", "ascend"})
            self.assertEqual(standalone.files, core.files | provider.files)
            self.assertNotEqual(standalone.project["version"], both.project["version"])
            installed.update(provider.files)
        self.assertEqual(installed, both.files)

    def test_minimal_checkouts_missing_unfinished_models_and_bad_neighbors(self):
        for family, absent in (("whisper", "cosyvoice2"), ("cosyvoice2", "whisper")):
            options = {"models": family}
            selected = plan(ROOT, options)
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                self.copy_inputs(selected, root)
                self.assertEqual(plan(root, options), selected)
                self.assertEqual(plan(root, {"component": family}), plan(ROOT, {"component": family}))
                self.assertEqual(plan(root, {"component": "core"}), plan(ROOT, {"component": "core"}))
                for path in (f"ascendvox/_{absent}.py", f"deployment/sdk/{absent}.json",
                             "app/SHA256SUMS" if family == "cosyvoice2" else "deployment/cosyvoice2/sources.sha256",
                             "tools/build_release.py" if family == "cosyvoice2" else "deployment/cosyvoice2/package.py"):
                    target = root / path
                    self.assertFalse(target.exists())
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("broken package")
                for name in (absent, "paraformer", "sensevoice", "qwen_asr"):
                    self.assertFalse((root / "models" / name).exists())
                self.assertEqual(plan(root, options), selected)
                with self.assertRaises(ValueError):
                    plan(root)
                for name in ("deployment/sdk/core.sha256", f"ascendvox/_{family}.py",
                             f"models/{family}/__init__.py", "core/runtime.py",
                             "app/SHA256SUMS" if family == "whisper" else "deployment/cosyvoice2/sources.sha256"):
                    path = root / name
                    path.write_bytes(path.read_bytes() + b"\n")
                    with self.assertRaises(ValueError):
                        plan(root, options)
                    shutil.copyfile(ROOT / name, path)
                layout = root / "deployment/layout.json"
                mapping = json.loads(layout.read_bytes())
                mapping[f"ascendvox/_{absent}.py"] = "not/a/release"
                layout.write_bytes(canonical(mapping))
                self.assertEqual(plan(root, options), selected)
                mapping[f"ascendvox/_{family}.py"] = "not/a/release"
                layout.write_bytes(canonical(mapping))
                with self.assertRaisesRegex(ValueError, "layout"):
                    plan(root, options)

    def test_new_family_is_opt_in_and_does_not_change_default_or_other_components(self):
        original = plan(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.copy_inputs(original, root)
            folder = root / "deployment/sdk"
            spec = folder / "fixture.json"
            spec.write_text("{")
            self.assertEqual(plan(root), original)
            layout_path = root / "deployment/layout.json"
            layout = json.loads(layout_path.read_bytes())
            core = (folder / "core.sha256").read_text()
            view = {row[66:]: row[66:] for row in core.splitlines()}
            entries = core
            provider = """
from contextlib import nullcontext
from .registry import Endpoint, Provider, _routes
PROVIDER = Provider("fixture", _routes("fixture"), (), nullcontext, lambda source: {},
                    endpoints={("classify", "single"): Endpoint(lambda owner, x, task: (owner, len(x), task))})
"""
            for name, code in (("models/fixture/__init__.py", 'ROUTES = {("classify", "single"): "label"}'),
                               ("ascendvox/_fixture.py", provider)):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(code)
                entries += digest(target.read_bytes()) + "  " + name + "\n"
                view[name] = name
            layout_path.write_bytes(canonical(layout | view))
            (folder / "fixture.sha256").write_bytes(entries.encode("utf-8"))
            (folder / "fixture.py").write_text(f'PIN = "{digest(entries.encode())}"\n')
            spec.write_bytes(canonical(dict(name="fixture", version="2.0.0", data=[], requirements=[],
                                            licenses=[], inventory="deployment/sdk/fixture.sha256",
                                            authority="deployment/sdk/fixture.py", constant="PIN",
                                            layout_sha256=digest(canonical(view)))))
            self.assertEqual(plan(root), original)
            build = plan(root, {"component": "fixture"})
            self.assertEqual(set(build.files), {"models/fixture/__init__.py", "ascendvox/_fixture.py"})
            self.assertEqual(build.project["version"], "2.0.0")
            mixed = plan(root, {"models": "fixture,whisper"})
            self.assertEqual(mixed.files, build.files | plan(ROOT, {"models": "whisper"}).files)
            # Assemble just the two disjoint payloads in a clean directory.
            # No changes to the core's built-in source list or CLI are needed.
            site = root / "site"
            for release in (plan(root, {"component": "core"}), build):
                for source, dest in release.files.items():
                    (site / dest).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(root / source, site / dest)
                for dest, data in release.markers.items():
                    (site / dest).parent.mkdir(parents=True, exist_ok=True)
                    (site / dest).write_bytes(data)
            (site / "ascendvox/_unfinished.py").write_text("raise AssertionError('stray import')")
            script = """
import sys
sys.path.insert(0,sys.argv[1])
import ascendvox as av
assert [r['family'] for r in av.list_models()] == ['fixture']
assert av.run('fixture', 'local', [1, 2], task='classify') == ('local', 2, 'classify')
from ascendvox.cli import main
raise SystemExit(main(['models']))
"""
            cli = subprocess.check_output([sys.executable, "-IBS", "-c", script, str(site)], timeout=30)
            self.assertEqual([i["family"] for i in json.loads(cli)], ["fixture"])

    def test_independent_pin_review_cannot_rewrite_the_core_or_hide_an_unrelated_change(self):
        for family in ("whisper", "cosyvoice2"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                root = Path(tmp).resolve()
                options = {"models": family}
                selected = plan(ROOT, options)
                self.copy_inputs(selected, root)
                if family == "whisper":
                    # Native pin maintenance also verifies nested native manifests.
                    for name in refresh.KIT_MANIFESTS | {"app/live812/sources812.sha256"} | refresh.sdk.RESERVED:
                        (root / name).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(ROOT / name, root / name)
                core = root / "deployment/sdk/core.sha256"
                original = core.read_bytes()
                path = f"ascendvox/_{family}.py"
                listing = root / ("app/SHA256SUMS" if family == "whisper" else "deployment/cosyvoice2/sources.sha256")
                before = listing.read_bytes()
                (root / path).write_bytes((root / path).read_bytes() + b"\n")
                with patch.object(refresh, "ROOT", root):
                    refresh.refresh([path], False, family=family)
                    self.assertEqual(listing.read_bytes(), before)
                    with self.assertRaisesRegex(ValueError, "shared SDK"):
                        refresh.refresh(["core/runtime.py"], True, family=family)
                    other = root / f"models/{family}/__init__.py"
                    other.write_bytes(other.read_bytes() + b"\n")
                    with self.assertRaisesRegex(ValueError, "unverified"):
                        refresh.refresh([path], True, family=family)
                    self.assertEqual(listing.read_bytes(), before)
                    shutil.copyfile(ROOT / other.relative_to(root), other)
                    refresh.refresh([path], True, family=family)
                    self.assertNotEqual(listing.read_bytes(), before)
                    self.assertEqual(core.read_bytes(), original)
                    self.assertEqual(plan(root, options).files, selected.files)

    def test_refresh_extends_only_the_reviewed_projection(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            options = {"component": "cosyvoice2"}
            self.copy_inputs(plan(ROOT, options), root)
            path = "models/cosyvoice2/fixture.py"
            (root / path).write_bytes(b"# fixture\n")
            layout = root / "deployment/layout.json"
            mapping = json.loads(layout.read_bytes())
            mapping[path] = path
            layout.write_bytes(canonical(mapping))
            with patch.object(refresh, "ROOT", root):
                refresh.refresh([path], True, ["cosyvoice2"], "cosyvoice2")
                self.assertIn(path, plan(root, options).files)
                mapping[path] = "models/cosyvoice2/__init__.py"
                layout.write_bytes(canonical(mapping))
                with self.assertRaisesRegex(ValueError, "review existing layout"):
                    refresh.refresh([path], True, ["cosyvoice2"], "cosyvoice2")

    def test_metadata_binds_every_dependency_to_the_requested_family_and_version(self):
        project = dict(name="demo", version="1", readme="docs/package.md")
        project.update({"requires-python": ">=3.11", "license-files": ["NOTICE.md"],
                        "optional-dependencies": {"asr": ["Foo_Bar>=1.2,<2"], "tts": ["baz==3"]}})
        headers = ("Name: demo\nVersion: 1\nRequires-Python: >=3.11\nLicense-File: NOTICE.md\n"
                   "Provides-Extra: asr\nProvides-Extra: tts\n"
                   "Requires-Dist: foo-bar<2,>=1.2; extra == 'asr'\n"
                   "Requires-Dist: baz==3; extra == 'tts'\n\n")
        body = (ROOT / project["readme"]).read_bytes()
        check_metadata(headers.encode() + body, project)
        for bad in (headers.replace("baz", "other"), headers.replace("==3", "==4"),
                    headers.replace("'asr'", "'tts'"), headers.replace("; extra == 'asr'", ""),
                    headers.replace(">=3.11", ">=3.9"), "Version: 1\n" + headers):
            with self.assertRaises(ValueError):
                check_metadata(bad.encode() + body, project)

    def test_manifest_shape(self):
        project, wheel, source = inputs(ROOT)
        self.assertEqual(set(project["optional-dependencies"]), bundle_extras({"whisper", "cosyvoice2"}))
        self.assertFalse(project.get("dependencies"))
        self.assertNotIn("ascendvox/_nvidia_speech.py", wheel)
        speech = plan(ROOT, {"models": "parakeet,nemotron,canary"})
        self.assertIn("ascendvox/_nvidia_speech.py", speech.files)
        self.assertIn("sdk/nvidia_speech.py", speech.files)
        self.assertEqual(set(speech.project["optional-dependencies"]), bundle_extras({"parakeet", "nemotron", "canary"}))
        self.assertIn("ascendvox/_whisper.py", wheel)
        self.assertIn("ascendvox/_cosyvoice2.py", wheel)
        self.assertIn("app/faster_whisper/__init__.py", wheel)
        self.assertIn("tools/cv2_fetch.py", wheel)
        self.assertLess(set(wheel), source)
        self.assertEqual(len(set(wheel.values())), len(wheel))
        for path, dest in wheel.items():
            self.assertTrue(dest.startswith("ascendvox/"))
            self.assertTrue(path.endswith((".py", ".json", ".html", "SHA256SUMS")))
        self.assertIn("LICENSE", source)
        self.assertIn("LICENSE", project["license-files"])
        roots = {"LICENSE", "NOTICE.md", "app", "ascendvox", "audio", "benchmarks", "core", "deployment", "docs",
                 "evaluation", "kernels", "licenses", "models", "offline", "pyproject.toml", "sdk", "serving", "tools"}
        for path in source:
            self.assertIn(Path(path).parts[0], roots)
            self.assertNotIn(Path(path).suffix, {".bin", ".so", ".tgz", ".whl", ".pem", ".wav", ".npy"})

    def test_changed_inputs_and_stray_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            self.copy_inputs(plan(ROOT), root)
            for name in ("ascendvox/untested.py", "app/key.txt", "tools/unknown.py", ".gitignore"):
                (root / name).write_text("unlisted")
            self.assertEqual(inputs(root), inputs(ROOT))
            for name in ("ascendvox/registry.py", "app/av_paths.py", "tools/cv2_fetch.py",
                         "app/SHA256SUMS", "deployment/cosyvoice2/sources.sha256", "tools/build_release.py"):
                with self.subTest(name=name):
                    path = root / name
                    if name == "tools/build_release.py":
                        path.write_text('INVENTORY = "wrong"\n')
                    else:
                        path.write_bytes(path.read_bytes() + b"\n")
                    with self.assertRaises(ValueError):
                        inputs(root)
                    shutil.copyfile(ROOT / name, path)
            (root / "NOTICE.md").rename(root / "copy")
            (root / "NOTICE.md").symlink_to("copy")
            with self.assertRaises(ValueError):
                inputs(root)

    def test_record_rejects_stale_content_and_unexpected_entries(self):
        pin = urlsafe_b64encode(sha256(b"ok").digest()).rstrip(b"=")
        members = {"a": b"ok", "RECORD": b"a,sha256=" + pin + b",2\nRECORD,,\n"}
        record(members, "RECORD")
        members["a"] = b"no"
        with self.assertRaises(ValueError):
            record(members, "RECORD")
        for names in (["x", "x"], ["x", "X"], ["x", "../x"], []):
            with self.assertRaises(ValueError):
                check_names(names, {"x"})

    def test_cpu_pins_are_separate(self):
        a = prepare.requirements("whisper")
        b = prepare.requirements("cosyvoice2")
        c = prepare.requirements("parakeet")
        self.assertIn("sentencepiece", c)
        self.assertNotIn("transformers", c)
        self.assertEqual(c["torch"], b["torch"])
        self.assertIn("transformers", a)
        self.assertNotIn("transformers", b)
        self.assertIn("torchaudio", b)
        self.assertNotIn("torchaudio", a)
        self.assertEqual(b["torchaudio"][0], b["torch"][0])
        self.assertNotIn("torch-npu", set(a) | set(b))

    def test_offline_context_no_clobber_or_extra_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            version = "0.1.0.dev0+whisper.0.1.0.dev0"
            sdk = root / f"ascendvox-{version}-py3-none-any.whl"
            with zipfile.ZipFile(sdk, "w") as archive:
                archive.writestr("ascendvox/_build.json",
                                 json.dumps(dict(schema=1, version=version, bundled=["whisper"])))
                archive.writestr("ascendvox/_providers/whisper.json", "{}")
                archive.writestr("ascendvox/_whisper.py", "")
            original = sdk.read_bytes()
            package = root / "demo-1-py3-none-any.whl"
            package.write_bytes(b"package")
            (root / "other-2-py3-none-any.whl").write_bytes(b"unused")
            target = root / "out"
            with patch.object(prepare, "requirements", return_value={"demo": ("1", prepare.digest(package))}):
                with self.assertRaises(ValueError):
                    prepare.prepare("whisper", sdk, "0" * 64, target, root)
                self.assertFalse(target.exists())
                pin = prepare.digest(sdk)
                with self.assertRaisesRegex(ValueError, "does not bundle"):
                    prepare.prepare("cosyvoice2", sdk, pin, target, root)
                prepare.prepare("whisper", sdk, pin, target, root)
                self.assertEqual({p.name for p in (target / "wheels").iterdir()},
                                 {package.name, "requirements.lock"})
                self.assertEqual({p.name for p in (target / "sdk").iterdir()},
                                 {sdk.name, "family", "requirements.lock"})
                self.assertEqual((target / "sdk/requirements.lock").read_text(),
                                 prepare.line("ascendvox[whisper]", version, pin))
                with zipfile.ZipFile(sdk, "a") as archive:
                    archive.writestr("ascendvox/extra.py", "")
                prepare.prepare("whisper", sdk, prepare.digest(sdk), root / "next", root)
                for entry in (target / "wheels").iterdir():
                    self.assertEqual(entry.read_bytes(), (root / "next/wheels" / entry.name).read_bytes())
                sdk.write_bytes(original)
                with self.assertRaises(ValueError):
                    prepare.prepare("whisper", sdk, pin, target, root)
                package.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    prepare.prepare("whisper", sdk, pin, root / "other", root)
                self.assertFalse((root / "other").exists())


if __name__ == "__main__":
    unittest.main()
