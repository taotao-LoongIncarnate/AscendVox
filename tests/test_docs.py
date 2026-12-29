"""Offline documentation checks. Only the packages in docs/site/requirements.lock are needed."""
import json
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
import tempfile
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_docs as docs
import demo_media


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.refs, self.ids, self.outgoing, self.players = [], [], [], []
        self.feed(path.read_text("utf-8"))
        self.close()

    def handle_starttag(self, tag, raw):
        attrs = dict(raw)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if "data-events" in attrs:
            self.players.append(json.loads(attrs["data-events"]))
        for key in ("href", "src", "poster", "action"):
            if key in attrs:
                ref = urlsplit(attrs[key])
                if ref.scheme or ref.netloc:
                    self.outgoing.append((tag, key, ref.scheme))
                else:
                    self.refs.append((unquote(ref.path), unquote(ref.fragment)))


def inspect_site(root):
    pages = {path: Page(path) for path in root.rglob("*.html")}
    refs = 0
    for path, page in pages.items():
        if len(page.ids) != len(set(page.ids)):
            raise ValueError("duplicate fragment in " + str(path))
        for tag, key, scheme in page.outgoing:
            if tag != "a" or key != "href" or scheme not in {"https", "http", "mailto"}:
                raise ValueError("unexpected external content in " + str(path))
        for rel, anchor in page.refs:
            dest = (path.parent / rel).resolve() if rel else path
            if not dest.is_relative_to(root) or not dest.is_file():
                raise ValueError(f"missing local file {rel} in {path}")
            if anchor and (dest not in pages or anchor not in pages[dest].ids):
                raise ValueError(f"missing local fragment {rel}#{anchor} in {path}")
            refs += 1
    for lang in ("", ".zh-CN"):
        player = pages[root / ("docs/demo" + lang + ".html")]
        if player.players != [demo_media.inventory()["events"]]:
            raise ValueError("missing stream replay")
    return dict(pages=len(pages), internal_links=refs)


class OfflineSite(unittest.TestCase):
    def test_build_navigation_and_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "site with spaces"
            report = docs.build(folder)
            self.assertEqual(report["audio"], 0)
            self.assertEqual(report["version"], docs.version())
            self.assertGreater(report["guides"], 100)
            result = inspect_site(folder)
            self.assertEqual(report["pages"], result["pages"])
            self.assertGreater(result["internal_links"], 1000)
            self.assertTrue((folder / "zh/index.html").is_file())
            self.assertIn(docs.GIT, (folder / "index.html").read_text())
            self.assertFalse(any(p.suffix in (".wav", ".nemo", ".pt") for p in folder.rglob("*")))
            self.assertNotIn("<!DOCTYPE html>\n<html", (folder / "code/deployment/cosyvoice2/VOICE.html.html").read_text())
            with self.assertRaisesRegex(ValueError, "new output"):
                docs.build(folder)

    def test_source_boundary_and_anchors(self):
        pages = {"README.md": {"sections": [("h1", "Guide", "guide")]}}
        self.assertEqual(docs.resolve("README.md", "#guide", pages), "index.html#guide")
        for bad in ("#lost", "../private.txt", "//example.org/asset", "/abs", "%2Fabs", "file:///etc/passwd"):
            with self.subTest(link=bad), self.assertRaises(ValueError):
                docs.resolve("README.md", bad, pages)
        with self.assertRaises(ValueError):
            docs.build(ROOT / "fake-docs-output")

    def test_media_allowlist_and_trace(self):
        data = demo_media.inventory()
        self.assertEqual(set(data["files"]), set(demo_media.MEDIA))
        self.assertEqual(sum(e["final"] for e in data["events"]), 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "input.wav").symlink_to(ROOT / "README.md")
            with self.assertRaisesRegex(ValueError, "untrusted"):
                demo_media.verify(root)
        data["events"][-1]["text"] = "another recording"
        with self.assertRaisesRegex(ValueError, "native stream"):
            demo_media.validate(data)

    def test_version_matrix_and_translations(self):
        for en, zh in docs.EN_ZH.items():
            for file in (en, zh):
                self.assertIn(file, docs.files())
        specs = {"ascendvox": docs.version()}
        for family in ("fastconformer", "transducer", "whisper", "cosyvoice2", "nemotron", "parakeet", "canary"):
            descriptor = json.loads((ROOT / f"deployment/sdk/{family}.json").read_bytes())
            specs["ascendvox-" + family] = descriptor["version"]
        for language in ("", ".zh-CN"):
            body = (ROOT / f"docs/components{language}.md").read_text()
            for name, version in specs.items():
                self.assertIn(f"| `{name}` | {version} |", body)
        for stem in ("start", "components", "installation"):
            def shell(lang):
                content = (ROOT / f"docs/{stem}{lang}.md").read_text("utf-8")
                return re.findall(r"```bash\n(.*?)\n```", content, re.S)
            en, zh = shell(""), shell(".zh-CN")
            self.assertGreaterEqual(len(zh), 2)
            for left, right in zip(en, zh):
                self.assertEqual(re.sub(r"\?[^}]+}", "?}", left), re.sub(r"\?[^}]+}", "?}", right))

    def test_reviewed_source_list_is_complete(self):
        listed = set(docs.files())
        for name in ("README.md", "README.zh-CN.md", "CONTRIBUTING.md", "CHANGELOG.md"):
            self.assertIn(name, listed)
        entries = set(str(p.relative_to(ROOT)) for p in (ROOT / "docs").rglob("*.md"))
        self.assertFalse(entries - listed, "review new documents and add them to docs/site/pages.txt")


if __name__ == "__main__":
    unittest.main()
