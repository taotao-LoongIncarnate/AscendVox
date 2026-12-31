"""Test stdlib import collisions, archive integrity and output ownership without a device."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from stage_speech import stage, shadows


class StageSpeech(unittest.TestCase):
    def test_detects_module_and_package(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/'profile.py').write_text('raise SystemExit(2)')
            (p/'wave').mkdir()
            (p/'wave/__init__.py').write_text('')
            self.assertEqual(shadows(p), ['profile','wave'])
            (p/'profile.py').rename(p/'run_profile.py')
            self.assertEqual(shadows(p), ['wave'])

    def test_rejects_unsigned_changes_before_unpack(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/'wrong.tar.gz').write_bytes(b'not the release')
            with self.assertRaisesRegex(ValueError,'digest'):
                stage(p/'wrong.tar.gz',p/'dir')
            self.assertFalse((p/'dir').exists())


if __name__ == '__main__':
    unittest.main()
