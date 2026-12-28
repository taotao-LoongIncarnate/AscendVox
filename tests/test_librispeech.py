"""Reproducible speaker quotas, split exclusions and labels with no real speech."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import prepare_librispeech as prep


def row(n, speaker=4):
    return dict(id="clip-%03d"%n, text=f"Utterance {n}", speaker_id=speaker)


def data(n):
    return n.to_bytes(2, "little")*80


class Cohort(unittest.TestCase):
    def test_extra_development_cannot_change_previously_drawn_cohorts(self):
        base = [("dev",4),("clean",9),("other",9)]
        self.assertEqual(list(prep.quotas(9,False).items()),base)
        self.assertEqual(list(prep.quotas(9,True).items()),base+[("devother",4)])
        self.assertEqual(prep.EXTRA_DEV[0],"other/validation")
        with TemporaryDirectory() as folder:
            path=Path(folder)/"devother.parquet"
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError,"pinned LibriSpeech"):
                prep.prepare(Path(folder),Path(folder),"devother",prep.Cohorts(),4)

    def test_order_and_speaker_quota(self):
        source = [row(n,n//4) for n in range(12)]
        def sampled(meta):
            ordered, counts = prep.Cohorts().select(meta, lambda i: data(int(meta[i]["id"][-3:])), 3)
            self.assertEqual(counts, dict(total=12,eligible=12,speakers=3,clips=9,samples=720))
            self.assertEqual({meta[i]["speaker_id"] for i,_,_ in ordered[:3]}, {0,1,2})
            return [(meta[i]["id"], pin) for i,pin,_ in ordered]
        self.assertEqual(sampled(source),sampled(source[::-1]))

    def test_exclusions_include_unselected_rows_and_all_prior_readers(self):
        table=prep.Cohorts()
        table.select([row(1), row(2)], lambda i: data(i+1), 1)
        source=[row(8),row(1,7),dict(row(20,7),text="  uTtErancE... 2!"),row(3,7),row(4,7),row(5,7)]
        ordered, counts = table.select(source,lambda i:[None,None,None,data(1),bytes(960002),data(8)][i],1)
        self.assertEqual(ordered,[(5,sha256(data(8)).hexdigest(),80)])
        self.assertEqual(counts,dict(total=6,eligible=1,speakers=1,clips=1,samples=80,prior_speaker=1,
                                     duplicate_id_or_label=2,duplicate_pcm=1,over_window=1))
        with self.assertRaises(ValueError):
            table.select([row(8,7)],lambda i:data(5),1)

    def test_reject_invalid_metadata_and_insufficient_quota(self):
        for meta in ([row(1),row(1)], [row(1,True)], [dict(row(1),text=" ... ")], [row(1)], []):
            with self.subTest(n=len(meta)), self.assertRaises(ValueError):
                prep.Cohorts().select(meta,data,2)
        for limit in (False,0,1.5):
            with self.assertRaises(ValueError):
                prep.Cohorts().select([row(1)],data,limit)
        for raw in (b"",b"1"):
            with self.assertRaises(ValueError):
                prep.Cohorts().select([row(1)],lambda i:raw,1)

    def test_pins_and_private_separation(self):
        with TemporaryDirectory() as d:
            path=Path(d)
            files=prep.write(path,"test",[(dict(request_id="a",language="en",path="one.wav"),
                                           dict(request_id="a",reference="Text",cluster="reader"))])
            order=path/"test.jsonl"
            self.assertEqual(set(json.loads(order.read_text())),{"request_id","language","path"})
            prep.check(order,order.stat().st_size,files["test.jsonl"])
            with self.assertRaises(ValueError):
                prep.check(order,None,"0"*64)
            with self.assertRaises(FileExistsError):
                prep.write(path,"test",[])
            alias=path/"alias"
            alias.symlink_to(order)
            with self.assertRaises(ValueError):
                prep.check(alias,None,files["test.jsonl"])


if __name__=="__main__":
    unittest.main(verbosity=2)
