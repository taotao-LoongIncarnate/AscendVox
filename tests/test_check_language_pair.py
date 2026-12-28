"""Private synthetic evidence only. No model, hardware or external dependency required."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_language_pair as check


def part(tag):
    clips = [dict(request_id=tag+lang, language=lang, pcm_sha256=tag+str(i)) for i, lang in enumerate(("en","es","fr"))]
    p = dict(plan_id=tag, clips=clips, labels_sha256=tag+"labels", cluster=dict(unit="speaker", namespace="v1", count=3),
             language_detection=dict(max_error_percent=5), policy=dict(metric="wer", max_error_percent=12))
    return p, [[tag, str(i)] for i in range(3)], [tag+"g"+str(i) for i in range(3)]


def sample():
    p, _, names = part("held")
    model = dict(pair=["en","es"], binding=dict(languages=["en","es","fr"]), weights=[0.,0.,1.],
                 midpoint=[0.,0.,-1.])
    outputs = []
    for a,b,c in ((.85,.14,.01),(.51,.04,.45),(.1,.2,.7)):
        rank = sorted(zip(("en","es","fr"),(a,b,c)),key=lambda pair: -pair[1])
        outputs.append(dict(error=None, prediction=dict(code=rank[0][0],probability=rank[0][1],rank=rank)))
    quality = {k:dict(planned_finals=n,valid_finals=n,wer=dict(percent=1.))
               for k,n in (("en",1),("es",1),("fr",1),("overall",3))}
    return model, p, dict(quality=quality), outputs, names


class Validation(unittest.TestCase):
    def test_claimed_history_is_rebuilt(self):
        a, b = part("train"), part("test")
        prior = dict(plan_id="train", cluster_checked=True, inputs=3, clusters=3, labels_sha256="trainlabels")
        b[0]["exclusions"] = [prior]
        self.assertFalse(any(check.distinct(b,[a]).values()))
        for field in ("plan_id","inputs","cluster_checked","clusters","labels_sha256"):
            changed = deepcopy(b)
            changed[0]["exclusions"][0][field] = None
            with self.assertRaises(ValueError):
                check.distinct(changed,[a])
        for bad in ([],[a,a]):
            with self.assertRaises(ValueError):
                check.distinct(b,bad)
        for field in ("request_id","pcm_sha256"):
            changed = deepcopy(b)
            changed[0]["clips"][0][field] = a[0]["clips"][1][field]
            self.assertEqual(check.distinct(changed,[a])[field],1)
        b[1][1] = a[1][2]
        b[2][1] = a[2][0]
        self.assertEqual(check.distinct(b,[a]),dict(request_id=0,pcm_sha256=0,cluster=1,normalized_reference=1))
        b[0]["cluster"]["namespace"]="other"
        self.assertIsNone(check.compare_sets(b,a)["cluster"])
        with self.assertRaises(ValueError):
            check.distinct(b,[a])

    def test_pair_correction_preserves_third_language(self):
        sample_data = sample()
        before = deepcopy(sample_data)
        answer = check.score(*sample_data)
        self.assertEqual(answer["issues"],[])
        self.assertEqual(answer["groups"]["overall"]["correct_and_delivered"],3)
        self.assertEqual(answer["groups"]["overall"]["original_correct"],2)
        self.assertEqual(answer["groups"]["fr"]["outside_pair"],1)
        self.assertEqual(answer["clusters"],dict(total=3, with_miss=0, improved=1, regressed=0))
        self.assertEqual(sample_data,before)

    def test_failures_outside_pair_and_missing_predictions_keep_denominator(self):
        for index,original in ((0,True),(1,False),(2,False)):
            obj, p, summary, data, names = sample()
            data[index]["error"]="no_eos"
            if not original:
                data[index].pop("prediction")
            code=p["clips"][index]["language"]
            for k in (code,"overall"):
                summary["quality"][k]["valid_finals"] -= 1
            answer=check.score(obj,p,summary,data,names)
            self.assertIn([code,"incomplete_transcription"],answer["issues"])
            self.assertIn(["overall","joint_error"],answer["issues"])
            self.assertIsNone(answer["groups"][code]["transcript_error_percent"])
            self.assertEqual(answer["groups"]["overall"]["total"],3)
            self.assertEqual(answer["groups"]["overall"]["unavailable"],int(not original))
            self.assertEqual(answer["clusters"]["with_miss"],1)

    def test_transcript_limits_ranks_and_no_improvement(self):
        obj, p, summary, data, names = sample()
        summary["quality"]["en"]["wer"]["percent"]=13.
        self.assertEqual(check.score(obj,p,summary,data,names)["issues"],[["en","transcript_error"]])
        data[1] = deepcopy(data[0])
        self.assertIn(["overall","no_improvement"],check.score(obj,p,summary,data,names)["issues"])
        for mutate in ("no_prediction","truth","rank","limits","nan"):
            args=deepcopy(sample())
            pred=args[3][0]["prediction"]
            if mutate=="no_prediction":
                args[3][0].pop("prediction")
            elif mutate=="truth":
                pred["code"]="es"
            elif mutate=="rank":
                pred["rank"].reverse()
            elif mutate=="limits":
                args[1]["policy"]["max_error_percent"]=None
            else:
                pred["rank"][0]=("en",float("nan"))
            with self.assertRaises(ValueError):
                check.score(*args)

    def test_waveform_pin_rejects_change_constant_and_reuse(self):
        with tempfile.TemporaryDirectory() as dest:
            root=Path(dest)
            m=root/"input.jsonl"
            f=root/"c.wav"
            def write(pcm):
                with wave.open(str(f),"wb") as w:
                    w.setparams((1,2,16000,0,"NONE",""))
                    w.writeframes(pcm)
                return hashlib.sha256(pcm).hexdigest()
            row=dict(request_id="test",language="en",path="c.wav")
            line=json.dumps(row)+"\n"
            m.write_text(line)
            clip=dict(request_id="test",language="en",samples=320,pcm_sha256=write(bytes(range(64))*10))
            p=dict(clips=[clip])
            self.assertEqual(check.inventory(p,m),check.digest(m))
            m.write_text(line+line)
            with self.assertRaises(ValueError):
                check.inventory(dict(clips=[clip,clip]),m)
            m.write_text(line)
            constant=write(bytes(640))
            with self.assertRaises(ValueError):
                check.inventory(p,m)
            clip["pcm_sha256"]=constant
            with self.assertRaises(ValueError):
                check.inventory(p,m)


if __name__=="__main__":
    unittest.main(verbosity=2)
