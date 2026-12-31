"""Exercise brief diagnostics without giving unverified receipts authority to start a service."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import live_review


class Notes(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.report=self.root/'report.json'
        self.run=self.root/'graded'/'run-002.json'
        self.run.parent.mkdir()
        self.model={'model_id':'trial-example'}
        self.waiting=dict(lanes=368,seed=1579,input=1,accepted=False,awaiting_confirmation=True,
                          reasons=['missing_seeds'])
        self.last=dict(lanes=368,seed=3141,input=2,accepted=False,batch_size=16,wait_ms=0,
                       reasons=['stream_miss'])
        self.summary=dict(self.model,lanes=368,seed=3141,events=1001,failed=0,batch_size=16,
                          batch_wait_ms=0,clock_and_counts=True,dedicated_counts_verified=True)

    def describe(self,*arms):
        self.report.write_text(json.dumps(dict(self.model,trials=arms)))
        return live_review.issues(self.report,self.model)

    def test_native_and_waiting(self):
        hints=self.describe(dict(lanes=136,seed=1579,passed=False,reasons=['window_miss']),
                            dict(lanes=192,seed=3141,passed=True))
        self.assertEqual(hints,['136 lanes, seed 1579, checks window_miss'])
        hints=self.describe(dict(tests=[self.waiting]))
        self.assertEqual(hints,['368 lanes, seed 1579, awaiting confirmation'])

    def test_real_failure_has_priority(self):
        self.run.write_text(json.dumps(self.summary))
        hints=self.describe(dict(variant='graded',tests=[self.waiting,self.last]))
        self.assertEqual(len(hints),1)
        self.assertIn('368 lanes, seed 3141, checks stream_miss',hints[0])
        self.assertIn('failed 0 of 1001 requests',hints[0])
        self.assertNotIn('missing_seeds',hints[0])

    def test_unrelated_counters_are_not_quoted(self):
        for change in [dict(seed=714),dict(failed=-1),dict(model_id='unrelated'),
                       dict(batch_wait_ms=1),dict(dedicated_counts_verified=False)]:
            self.run.write_text(json.dumps(dict(self.summary,**change)))
            hints=self.describe(dict(variant='graded',tests=[self.last]))
            self.assertIn('stream_miss',hints[0])
            self.assertNotIn('requests',hints[0])
        self.run.write_text('incomplete')
        self.assertIn('stream_miss',self.describe(dict(variant='graded',tests=[self.last]))[0])
        self.assertIn('baseline_WER',self.describe(dict(excluded=['baseline_WER']))[0])


if __name__=='__main__':
    unittest.main()
