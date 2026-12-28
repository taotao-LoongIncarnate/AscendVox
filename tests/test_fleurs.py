"""Corpus ordering, pinning and reference boundaries using no recordings or extra packages."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import prepare_fleurs as prep


def item(value=1, prompt=42, n=2, label="hello"):
    return {"num_samples": n, "audio": value, "id": prompt, "transcription": label}


def decode(value, size):
    return bytes([value, 0])*size, value == 3


class Corpus(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_pins(self):
        for lang, (code, *pins) in prep.PINS.items():
            self.assertRegex(lang, r"^[a-z]{2,3}$")
            self.assertRegex(code, r"^[a-z0-9_]+$")
            self.assertEqual(len(pins), 2)
            for size, digest in pins:
                self.assertGreater(size, 0)
                self.assertRegex(digest, r"^[0-9a-f]{64}$")
        path = self.root/"source.parquet"
        path.write_bytes(b"controls")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        prep.check(path, 8, digest)
        for size, pin in ((9, digest), (8, "0"*64)):
            with self.assertRaises(ValueError):
                prep.check(path, size, pin)
        path.write_bytes(b"mutated!")
        with self.assertRaises(ValueError):
            prep.check(path, 8, digest)

    def test_interleaved_coverage(self):
        seen = set()
        a, counts = prep.convert([item(), item(n=480001), item(), item(2)], "zh", self.root, seen, 0, decode=decode)
        self.assertEqual(counts, dict(scanned=4, clips=2, samples=4, over_30s=1, duplicates=1,
                                      saturated_samples=0, distinct_prompts=1))
        b, stats = prep.convert([item(), item(3), item(4)], "es", self.root, seen, 1, decode=decode)
        self.assertEqual((stats["scanned"], stats["duplicates"], stats["saturated_samples"]), (2,1,1))
        self.assertEqual(len(seen), 3)
        files = prep.write_order(self.root, [a,b])
        self.assertEqual(set(files), {"order.jsonl","refs.jsonl"})
        for name, pin in files.items():
            self.assertEqual(pin, prep.signature(self.root/name))
        order = [json.loads(line) for line in (self.root/"order.jsonl").read_text().splitlines()]
        labels = [json.loads(line) for line in (self.root/"refs.jsonl").read_text().splitlines()]
        self.assertEqual([r["language"] for r in order], ["zh","es","zh"])
        self.assertEqual(labels[0]["cluster"], labels[2]["cluster"])
        self.assertNotEqual(labels[0]["cluster"], labels[1]["cluster"])
        for r, ref in zip(order, labels, strict=True):
            self.assertEqual(set(r), {"request_id","path","language"})
            self.assertEqual(set(ref), {"request_id","reference","cluster"})
            self.assertEqual(r["request_id"], ref["request_id"])
            with wave.open(str(self.root/r["path"])) as f:
                self.assertEqual(f.getparams()[:4], (1, 2, 16000, 2))

    def test_partition_keeps_prompt_groups(self):
        rows = [item(i+1, prompt=i//2) for i in range(100)]
        groups, requests = {}, set()
        for key in ("development","holdout"):
            results, counts = prep.convert(rows,"en",self.root,set(),0,decode=decode,subset=key)
            self.assertEqual(counts["clips"] + counts["outside_subset"], len(rows))
            groups[key] = {ref["cluster"] for _,ref in results}
            self.assertEqual(2*len(groups[key]), len(results))
            requests.update(r["request_id"] for r,_ in results)
        self.assertFalse(groups["development"] & groups["holdout"])
        self.assertEqual(len(requests), len(rows))
        test, _ = prep.convert([item()],"en",self.root,set(),0,decode=decode,split="test")
        self.assertNotIn(test[0][0]["request_id"], requests)

    def test_shared_prompt_scope_changes_only_private_grouping(self):
        sources = [[item(1, 1), item(2, 1), item(3, 2)],
                   [item(4, 1, label="hola"), item(5, 3, label="adios")]]
        original = prep.convert

        def convert(*args, **kwargs):
            return original(*args, **kwargs, decode=decode)

        outputs = {}
        for scope, flags in (("default", []), ("language", ["--prompt-scope", "language"]),
                             ("source", ["--prompt-scope", "source"])):
            folder = self.root/scope
            with (patch.object(prep, "check"), patch.object(prep, "parquet_rows", side_effect=sources),
                  patch.object(prep, "convert", side_effect=convert), patch.object(prep.metadata, "version", return_value="0"),
                  patch.object(prep.os, "umask"), patch("builtins.print")):
                prep.main(["--source", str(self.root), "--output", str(folder), "--languages", "en", "es", *flags])
            outputs[scope] = {f.name: f.read_bytes() for f in folder.iterdir()}
        old, new = outputs["default"], outputs["source"]
        self.assertEqual(old, outputs["language"])
        self.assertEqual({k for k in old if old[k] != new[k]}, {"refs.jsonl", "provenance.json"})
        meta = json.loads(new["provenance.json"])
        self.assertEqual((meta["clusters"], meta["shared_clusters"]), (3, 1))
        self.assertEqual(meta["cluster_namespace"], "fleurs.source-prompt.v1")
        self.assertEqual(meta["counts"], json.loads(old["provenance.json"])["counts"])
        before, after = ([json.loads(line) for line in d["refs.jsonl"].splitlines()] for d in (old, new))
        self.assertNotEqual(before[0]["cluster"], before[1]["cluster"])
        self.assertEqual([r["cluster"] for r in after[:3]], ["prompt-source-1"]*3)
        for x, y in zip(before, after, strict=True):
            self.assertEqual(dict(x, cluster=y["cluster"]), y)
        with self.assertRaisesRegex(ValueError, "prompt scope"):
            prep.convert([], "en", self.root, set(), 0, prompt_scope="bad")

    def test_fail_closed(self):
        cases = [[], [item(n=0)], [item(n=480001)], [item(label=" ")], [item(prompt=True)],
                 [item(), item(2, label="different")]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                prep.convert(rows, "en", self.root, set(), 0, decode=decode)
        with self.assertRaises(ValueError):
            prep.convert([item()], "zh", self.root, set(), 2, decode=decode)
        with self.assertRaises(ValueError):
            prep.convert([item()], "fr", self.root, set(), 0, decode=lambda *args: (b"", 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
