"""Synthetic, unprivileged OCI tests. No credentials, external inputs, Docker or network."""
import base64
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deployment.cosyvoice2 import oci, oci_base as cann, oci_layers as layers
from deployment.cosyvoice2.verify import ARCHIVE, digest, verify


def _tiny_layer(path, name):
    def write(tar, source):
        layers.add(tar, "opt/ascendvox/" + source, b"test")
        return {}
    return layers.layer(path, name, write)


class OCI(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        self.src = self.work / "base.tar"
        self.wire = self.work / "tiny.gz"
        self.info, diff, _ = _tiny_layer(self.wire, "base")
        self.base = {"architecture": "arm64", "os": "linux", "history": [{}],
                     "config": {"Env": ["LANG=C"]}, "rootfs": {"type": "layers", "diff_ids": [diff]}}
        stub = patch.object(cann, "BASE", {"layers": [self.info]})
        stub.start()
        self.addCleanup(stub.stop)

    def prefix(self):
        content = self.wire.read_bytes()
        self.src.write_bytes(cann.header(self.info) + content + bytes(-len(content) % 512 + 1024))

    def tail(self, name):
        deps = self.work / ("deps-" + name)
        app = self.work / ("app-" + name)
        additions = [(deps, _tiny_layer(deps, "dependencies")), (app, _tiny_layer(app, "app-" + name))]
        path = self.work / name
        oci.write_tail(path, self.base, sha256(name.encode()).hexdigest(), additions)
        return path

    def test_resume_and_corrupt_partial(self):
        data = self.wire.read_bytes()
        out = io.BytesIO(cann.header(self.info) + data[:13])
        with patch.object(cann, "read_range", side_effect=lambda d, a, b: data[a:b+1]) as request:
            cann.append_layer(out, self.info)
        request.assert_called_once_with(self.info, 13, len(data)-1)
        self.assertEqual(out.getvalue(), cann.header(self.info) + data + bytes(-len(data) % 512))
        for corrupt in (b"invalid", cann.header(self.info) + bytes(len(data))):
            self.assertRaises(ValueError, cann.append_layer, io.BytesIO(corrupt), self.info)

    def test_shared_cann_cache_is_read_only_and_never_uses_network(self):
        cache = self.work / "cache"
        cache.mkdir()
        config = oci.raw(self.base)
        cann.BASE["config"] = oci.descriptor(config, "config.v1+json")
        meta = cache / cann.BASE["config"]["digest"][7:]
        layer = cache / self.info["digest"][7:]
        meta.write_bytes(config)
        build = self.work / "offline"
        with patch.object(cann.ascend_base, "request", side_effect=AssertionError):
            for invalid in (None, b"short", bytes(self.info["size"])):
                if invalid is not None:
                    layer.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    cann.prepare(build, cache=cache)
                self.assertFalse((build / "base.tar").exists())
                self.assertFalse((build / "cann.config").exists())
            layer.unlink()
            layer.symlink_to(self.wire)
            with self.assertRaises(ValueError):
                cann.prepare(build, cache=cache)
            layer.unlink()
            layer.write_bytes(self.wire.read_bytes())
            meta.write_bytes(config.replace(b"arm64", b"amd64"))
            with self.assertRaises(ValueError):
                cann.prepare(build, cache=cache)
            meta.write_bytes(config)
            for target in (cache, cache / "build"):
                with self.assertRaises(ValueError):
                    cann.prepare(target, cache=cache)
            self.assertEqual(cann.prepare(build, cache=cache), self.base)
            self.prefix()
            self.assertEqual((build / "base.tar").read_bytes(), self.src.read_bytes())
            self.assertEqual((build / "cann.config").read_bytes(), config)
            self.assertEqual(layer.read_bytes(), self.wire.read_bytes())
            self.assertEqual(set(cache.iterdir()), {meta, layer})
            with self.assertRaises(ValueError):
                cann.prepare(build, cache=cache)
            with self.assertRaises(ValueError):
                oci.build(build, self.work, "x", "y", base_cache=cache)

    def test_dual_archive_load_and_replace(self):
        self.prefix()
        size = oci.prefix_length(self.src)
        expected = self.src.read_bytes()[:size]
        identity = oci.publish(self.work, self.src, self.tail("app1"), {}, False)
        out = self.work / "image"
        config = verify(out, identity, image_id=True)
        self.assertEqual(oci.validate(out / ARCHIVE)["config"], config)
        with tarfile.open(out / ARCHIVE, "r:") as archive:
            self.assertIn("oci-layout", archive.getnames())
            self.assertIn("manifest.json", archive.getnames())
            self.assertEqual(len(archive.getnames()), 8)
        # Send only to the Bash test double, never a host Docker service.
        shell = """
        uname() { if [[ $1 == -m ]]; then echo aarch64; else echo Linux; fi; }
        docker() {
            if [[ $1 == image && $3 != -f ]]; then return 1; fi
            if [[ $1 == load && $2 == --input && $3 == "$base/ascendvox-cosyvoice2-arm64.tar" ]]; then
                loaded=1
            elif [[ $1 == image && $2 == inspect && $3 == -f && $5 == "$image" && "$loaded" == 1 ]]; then
                echo "$image linux/arm64"
            else
                exit 4
            fi
        }
        source "$0" load
        """
        result = subprocess.run(["bash", "-c", shell, out / "deploy.sh"], check=True,
                                text=True, timeout=15, capture_output=True)
        self.assertEqual(result.stdout.strip(), config)
        previous = digest(out / ARCHIVE)
        new = self.tail("app2")
        with patch.object(oci, "validate", side_effect=ValueError("bad layer")):
            self.assertRaises(ValueError, oci.publish, self.work, out / ARCHIVE, new, {}, True)
        self.assertEqual(digest(out / ARCHIVE), previous)
        self.assertEqual(verify(out), identity)
        current = oci.publish(self.work, out / ARCHIVE, new, {}, True)
        self.assertNotEqual(current, identity)
        self.assertEqual((out / ARCHIVE).read_bytes()[:size], expected)
        self.assertEqual(verify(out, current), current)
        self.assertRaises(ValueError, verify, out, identity)

    def test_voice_mount_selection_before_device_checks(self):
        self.prefix()
        oci.publish(self.work, self.src, self.tail("app"), {}, False)
        launcher = self.work / "image" / "deploy.sh"
        # Exercise the verified launcher's actual input checks on a machine
        # without drivers. Stop immediately before querying native hardware.
        prefix, marker, _ = launcher.read_text().partition("    [[ -d /usr/local/Ascend/driver ]]")
        self.assertTrue(marker)
        command = """
        uname() { if [[ $1 == -m ]]; then echo aarch64; else echo Linux; fi; }
        docker() { exit 4; }
        """ + prefix + """
        echo "${voice_args[@]}"
        fi
        """
        inputs = self.work / "input"
        model = self.work / "model"
        token = self.work / "auth"
        inputs.mkdir()
        model.mkdir()
        token.write_bytes(b"test")
        manifest = inputs / "voices.json"
        pack = inputs / "voices.safetensors"

        def check(expected=None, *options):
            result = subprocess.run(["bash", "-c", command, launcher, "up", model, inputs, token,
                                     "3", "8124", *options], text=True, timeout=15, capture_output=True)
            self.assertEqual(result.returncode, 0 if expected else 2, result.stderr)
            self.assertEqual(result.stdout.strip(), expected or "")

        check()
        manifest.write_bytes(b"{}")
        check("--voices /voices/voices.json")
        pack.touch(mode=0o600)
        check()
        manifest.unlink()
        check("--voice-pack /voices/voices.safetensors", "--", "--voice-pack-sha256", "e" * 64)
        check(None, "--", "--voice-pack", "/model/forged.safetensors")
        manifest.symlink_to("missing")
        check()
        manifest.unlink()
        pack.unlink()
        pack.symlink_to(token)
        check()

    def test_wrong_diff_id_or_layer_is_rejected(self):
        self.prefix()
        self.base["rootfs"]["diff_ids"] = ["sha256:" + "0" * 64]
        before = digest(self.src)
        self.assertRaises(ValueError, oci.publish, self.work, self.src, self.tail("broken"), {}, False)
        self.assertEqual(digest(self.src), before)
        data = bytearray(self.src.read_bytes())
        data[512] ^= 1
        self.src.write_bytes(data)
        self.assertRaises(ValueError, oci.prefix_length, self.src)

    def test_first_image_is_only_visible_after_validation(self):
        self.prefix()
        original = digest(self.src)
        tail = self.tail("inspection")

        def fail_inspection(folder):
            self.assertFalse((self.work / "image").exists())
            self.assertTrue((folder / ARCHIVE).is_file())
            raise ValueError("rejected")

        with patch.object(oci, "verify", fail_inspection):
            self.assertRaises(ValueError, oci.publish, self.work, self.src, tail, {}, False)
        self.assertEqual(digest(self.src), original)
        self.assertFalse((self.work / "image").exists())
        self.assertFalse((self.work / "previous.tail").exists())

    def test_offline_rebuild_requires_exact_release(self):
        self.prefix()
        folder = self.work / "package"
        config = oci.raw(self.base)
        (self.work / "cann.config").write_bytes(config)
        cann.BASE["config"] = oci.descriptor(config, "config.v1+json")

        def fixture(code):
            app = {"app/sdk/cosyvoice2.py": code, "entrypoint.sh": b"exit 0"}
            wheels = {"wheels/example.whl": b"offline test"}

            def listing(table):
                return oci.package.rows({k: sha256(v).hexdigest() for k, v in table.items()})

            items = {**app, **wheels, "runtime.sha256": listing(app), "wheels.sha256": listing(wheels)}
            for license in oci.package.LICENSES:
                items["licenses/" + license] = b"license"
            items["SHA256SUMS"] = listing(items)
            for name, data in items.items():
                file = folder / name
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
            return digest(folder / "SHA256SUMS")

        def fake_deps(archive, package):
            layers.add(archive, "opt/ascendvox/site/example.py", b"# fixture")
            return {}

        with patch.object(layers, "dependencies", fake_deps), patch("urllib.request.urlopen", side_effect=AssertionError):
            before = oci.build(self.work, folder, fixture(b"# a"))
            next_pin = fixture(b"# b")
            self.assertRaises(ValueError, oci.build, self.work, folder, next_pin)
            self.assertRaises(ValueError, oci.build, self.work, folder, next_pin, "0" * 64)
            self.assertEqual(verify(self.work / "image"), before)
            after = oci.build(self.work, folder, next_pin, before)
            self.assertNotEqual(before, after)
            self.assertEqual(verify(self.work / "image"), after)

    def test_wheel_record_and_elf_checks(self):
        wheel = self.work / "data.whl"
        member = "dummy.so"
        notes = "example-1.0.dist-info/RECORD"

        def write(machine, corrupt=False):
            data = b"\x7fELF\x02\x01" + bytes(12) + machine.to_bytes(2, "little")
            pin = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            with zipfile.ZipFile(wheel, "w") as output:
                output.writestr(member, b"bad" if corrupt else data)
                output.writestr(notes, f"{member},sha256={pin},{len(data)}\n{notes},,\n")

        write(183)
        files = list(layers.wheel_files(wheel, set()))
        self.assertEqual(sum(row[2] for row in files), 1)
        self.assertRaises(ValueError, list, layers.wheel_files(wheel, {layers.SITE + member}))
        for machine, invalid in ((62, False), (183, True)):
            write(machine, invalid)
            self.assertRaises(ValueError, list, layers.wheel_files(wheel, set()))
        with tarfile.open(fileobj=io.BytesIO(), mode="w:") as archive:
            self.assertRaises(ValueError, layers.add, archive, "opt/../unsafe", b"")


if __name__ == "__main__":
    unittest.main()
