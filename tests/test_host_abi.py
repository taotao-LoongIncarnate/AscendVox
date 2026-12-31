"""CPU-only packaging, diagnostic and error redaction checks."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import check_dhi_abi as abi

failure = runpy.run_path(str(ROOT/'tools/auto_batch.py'))['loader_failure']


class ABI(unittest.TestCase):
    def test_expected_digests(self):
        self.assertEqual(set(abi.RELEASE), set(abi.FOCAL))
        self.assertEqual(set(abi.RELEASE), set(abi.SYMBOLS))
        for name in abi.RELEASE:
            self.assertNotEqual(abi.RELEASE[name], abi.FOCAL[name])

    def test_failed_precheck_includes_both_minima(self):
        files = {k: k.encode() for k in abi.SYMBOLS}
        pins = {k: sha256(b).hexdigest() for k,b in files.items()}
        with patch.object(abi, 'RELEASE', pins), patch.object(abi, 'installed', return_value=files):
            reply = abi.check(kit=Path('kit'))
            self.assertFalse(reply['ok'])
            self.assertFalse(reply['device_verified'])
            message = abi.explain(reply)
            for name in (*files, 'GLIBC_2.34', 'GLIBCXX_3.4.29'):
                self.assertIn(name, message)

    def test_mismatched_installer(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'Direct').mkdir()
            (root/'Direct'/(abi.DIRECT+'.run')).write_bytes(b'wrong installer')
            with self.assertRaisesRegex(ValueError, 'installer'):
                abi.check(kit=root)

    def test_no_loader_on_changed_artifact(self):
        with TemporaryDirectory() as temp, patch.object(abi, 'probe_folder') as probe:
            for k in abi.SYMBOLS:
                (Path(temp)/k).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'digest'):
                abi.check(portable=Path(temp))
            probe.assert_not_called()

    def test_nested_dhi_error_is_redacted(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'dhi').mkdir()
            (root/'dhi.log').write_text('engine failed')
            (root/'dhi/inference.log').write_text(
                "OSError: /private/libc.so.6: version `GLIBC_2.34' not found (required by /private/bucket8.so)\n")
            self.assertEqual(failure(root, 'dhi'),
                             dict(library='bucket8.so', missing='GLIBC_2.34', log='dhi/inference.log'))

    def test_full_graph_and_unrelated_errors(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'full-graph.log').write_text(
                "GLIBCXX_3.4.29' not found (required by /tmp/private/decode64.so)")
            self.assertEqual(failure(root, 'full-graph')['missing'], 'GLIBCXX_3.4.29')
            (root/'full-graph.log').write_text("Another error with private text")
            self.assertIsNone(failure(root, 'full-graph'))
            self.assertIsNone(failure(root, 'dhi'))

    def test_malformed_reply(self):
        with patch.object(abi.subprocess, 'run') as run:
            run.return_value.returncode = 0
            run.return_value.stdout = json.dumps({'checks': []})
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                abi.probe_folder(Path('/tmp'), abi.SYMBOLS)


if __name__ == '__main__':
    unittest.main()
