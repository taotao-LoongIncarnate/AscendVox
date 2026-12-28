"""Offline acceptance decisions, integrity and reproducible safe packaging. Standard library only."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import accept_whisper as review
import build_validation as kit


def report():
    arm = dict(binding=dict(route="registered_eager",batch_size=1),complete_x=2.5,warm_x=4.2,
               span_seconds=1.2,quality=dict(en=dict(wer=dict(percent=0.))),
               private_text="sensitive utterance",tokens=[47292])
    return dict(issues=[],drift=dict(paired_finals=3,different_text=0,different_tokens=0,different_normalized_words=0),
                text_verification=dict(status="verified"),paired_counts=True,paired_audit={},
                quality=dict(passes_frozen_limits=True,baseline_violations=[],delta_pp=dict(en=0.)),
                plan_id="a"*64,policy=dict(metric="wer"),baseline=arm,candidate=deepcopy(arm))


class LocalReview(unittest.TestCase):
    def test_scoring_is_explicit_and_deterministic(self):
        for langs, expected in [({"en","fr"},("wer",[])), ({"zh","ja"},("cer",[])),
                                ({"es","ja","zh"},("mixed",["ja","zh"]))]:
            self.assertEqual(review.metric_for("auto",langs,None), expected)
        self.assertEqual(review.metric_for("wer", {"zh"}, None), ("wer",[]))
        self.assertEqual(review.metric_for("mixed", {"hi","en"}, ["hi"]), ("mixed",["hi"]))
        for chars in ([],["de"],["en","en"],["hi","en"]):
            with self.assertRaises(ValueError):
                review.metric_for("mixed",{"en","hi"},chars)

    def test_explicit_hardware_and_separation(self):
        args = ["--device","cpu","--manifest","order","--source","model",
                "--references","labels","--output","work"]
        self.assertEqual(review.parse(args).orders, 2)
        bad = [["--orders","0"],["--orders","33"],["--max-error-percent","nan"],["--frontend","npu-dft"],
               ["--profile","tune-extended","--validation-manifest","cal"],
               ["--profile","graph"],["--profile","cross-graph"],["--profile","step-graph"],["--profile","mask-graph"],["--profile","tune"],["--validation-manifest","cal"],
               ["--metric","mixed"],["--cer-languages","es"],["--max-clip-percent","-1"]]
        with contextlib.redirect_stderr(io.StringIO()):
            for extra in bad:
                with self.assertRaises(SystemExit):
                    review.parse(args+extra)
            invalid = list(args)
            invalid[4] = "--registered"
            with self.assertRaises(SystemExit):
                review.parse(invalid)
            self.assertTrue(review.parse(invalid+["--expect-id","model"]).registered)
        gpu = ["--device","910B3",*args[2:],"--profile","tune-extended"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            review.parse(gpu)
        self.assertEqual(review.parse(gpu+["--validation-manifest","cal"]).profile,"tune-extended")
        self.assertEqual(review.tuning_widths(7,False),[4])
        self.assertEqual(review.tuning_widths(12,False),[8])
        self.assertEqual(review.tuning_widths(16,False),[8,16])
        self.assertEqual(review.tuning_widths(7,True),[2,4])
        with self.assertRaises(ValueError):
            review.tuning_widths(1,True)

    def test_explicit_graph_width_preserves_receiver_and_tuning_policy(self):
        base=["--device","910B3","--source","local","--manifest","m","--references","r","--output","o"]
        for mode in ("graph","cross-graph","step-graph","mask-graph"):
            for width in (1,16,32):
                args=review.parse([*base,"--profile",mode,"--graph-batch-size",str(width)])
                flags=review.candidate_flags(args.profile,args.graph_batch_size)
                self.assertEqual(flags[:2],["--batch-size",str(width)])
                self.assertEqual(flags[2:],review.candidate_flags(mode)[2:])
        for extra in ([],["--profile","tune","--validation-manifest","v"],
                      ["--profile","tune-extended","--validation-manifest","v"]):
            with self.assertRaises(SystemExit),contextlib.redirect_stderr(io.StringIO()):
                review.parse([*base,*extra,"--graph-batch-size","1"])
        for width in (0,33,True,"8"):
            with self.assertRaises(ValueError):
                review.candidate_flags("mask-graph",width)
        with self.assertRaises(ValueError):
            review.candidate_flags("auto",1)

    def test_explicit_cross_never_changes_auto_or_existing_graph(self):
        for profile, mode in (("graph","prefill-graph"), ("cross-graph","cross-graph"), ("step-graph","step-graph"), ("mask-graph","mask-graph")):
            args = ["--profile",profile,"--device","910B3","--source","model","--manifest","input",
                    "--references","labels","--output","work"]
            self.assertEqual(review.candidate_flags(review.parse(args).profile),
                             ["--batch-size","auto","--encoder-attention","fused-nd",
                              "--decoder-mode",mode,"--eos-interval","4"])
        self.assertEqual(review.candidate_flags("auto"), ["--batch-size","auto"])
        with self.assertRaises(ValueError):
            review.candidate_flags("tune")

    def test_vector_profiles_select_explicit_pairs(self):
        base = ["--source","model","--manifest","input","--references","labels","--output","work"]
        for profile, encoder in (("vector-graph","fused-graph"), ("short-graph","short-graph")):
            args = review.parse([*base,"--device","910B3","--profile",profile,"--graph-batch-size","8"])
            self.assertEqual(review.candidate_flags(args.profile, args.graph_batch_size),
                             ["--batch-size","8","--encoder-attention",encoder,
                              "--decoder-mode","vector-graph","--eos-interval","4"])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                review.parse([*base,"--device","cpu","--profile",profile])

    def test_raw_tuning_text_must_cover_the_entire_decision(self):
        s = dict(calls=48, owners=4, orders=12)
        proof = dict(status="verified", tuning=dict(owners=4, planned=48, matched=48, mismatched=0,
                                                    examples=["private"]))
        self.assertEqual(review.tuning_text_counts(proof,s), dict(owners=4,orders=12,matched=48))
        for key, value in (("owners",2), ("matched",47), ("planned",47), ("mismatched",1)):
            bad = deepcopy(proof)
            bad["tuning"][key] = value
            with self.assertRaises(ValueError):
                review.tuning_text_counts(bad,s)
        for bad in ({}, dict(proof,status="mismatch")):
            with self.assertRaises(ValueError):
                review.tuning_text_counts(bad,s)

    def test_public_summary_has_no_text_and_obeys_strict_mode(self):
        r = report()
        r["candidate"]["binding"].update(batch_size=8, encoder_work=dict(mode="fused-nd"),
                                          fixed_decoder=dict(mode="cross-graph"), physical_widths={"3":1})
        r["drift"]["different_tokens"] = 1
        doc = review.summarize(r,False)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["candidate"]["batch_size"],8)
        self.assertEqual(doc["candidate"]["physical_widths"],{"3":1})
        self.assertEqual(doc["candidate"]["decoder_mode"],"cross-graph")
        self.assertEqual(doc["candidate"]["encoder_attention"],"fused-nd")
        self.assertFalse(review.summarize(r,True)["ok"])
        self.assertEqual(r["issues"],[])
        self.assertNotIn("sensitive",json.dumps(doc))
        self.assertNotIn("47292",json.dumps(doc))

    def test_incomplete_or_failed_results_never_pass(self):
        for reason in ("quality","baseline_quality","candidate_delivery","incomplete_quality"):
            r = report()
            r["issues"].append(reason)
            self.assertFalse(review.summarize(r,False)["ok"])
        r = report()
        r["quality"]["passes_frozen_limits"] = None
        with self.assertRaises(ValueError):
            review.summarize(r,False)
        r = report()
        r["text_verification"]["status"] = "mismatch"
        with self.assertRaises(ValueError):
            review.summarize(r,False)

    def test_tuned_candidate_uses_only_its_pinned_selection(self):
        flags = ["--selection",Path("selection.json"),"--selection-sha256","b"*64]
        self.assertEqual(review.offline_flags(flags), flags)
        for extra in (["--engine", "eager"], ["--batch-size", "1"]):
            with self.assertRaises(ValueError):
                review.offline_flags(flags + extra)
        for width in ("1", "auto"):
            self.assertEqual(review.offline_flags(["--batch-size", width]),
                             ["--engine", "eager", "--batch-size", width])

    def test_new_workspace_only(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            p = Path(tmp)
            (p / "control").write_text("untouched")
            rc = review.main(["--device","cpu","--source",str(p/"control"),"--manifest",str(p/"control"),
                              "--references",str(p/"control"),"--output",str(p)])
            self.assertEqual(rc,1)
            self.assertEqual(list(p.iterdir()),[p/"control"])


class ValidationKit(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)
        self.src = {"app/SHA256SUMS":b"app","tools/accept_whisper.py":b"review",
                    "tools/whisper_bench.py":b"bench","tools/whisper_eval/paired_quality.py":b"q"}

    def extract(self):
        target = self.folder / "example.tgz"
        first = kit.write_bundle(self.src,target)
        self.assertEqual(first,kit.write_bundle(self.src,self.folder/"other.tgz"))
        with self.assertRaises(ValueError):
            kit.write_bundle(self.src,target)
        with tarfile.open(target) as t:
            for entry in t:
                self.assertTrue(entry.isfile() and entry.name.startswith("AscendVox/"))
                path = self.folder/entry.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(t.extractfile(entry).read())
        return self.folder / "AscendVox"

    def test_missing_modified_and_extra_files(self):
        base = self.extract()
        self.assertEqual(len(review.check_bundle(base)),64)
        hook = base/"tools/whisper_bench.py"
        hook.write_text("corrupt")
        with self.assertRaises(ValueError):
            review.check_bundle(base)
        hook.write_bytes(self.src["tools/whisper_bench.py"])
        extra = hook.with_name("unused.py")
        extra.write_text("aux")
        with self.assertRaises(ValueError):
            review.check_bundle(base)
        extra.unlink()
        hook.unlink()
        with self.assertRaises(ValueError):
            review.check_bundle(base)

    def test_reject_symlinks_and_repeated_inventory_entries(self):
        base = self.extract()
        inventory = base/"SHA256SUMS"
        saved = inventory.read_bytes()
        inventory.write_bytes(saved+saved)
        with self.assertRaises(ValueError):
            review.check_bundle(base)
        inventory.write_bytes(saved)
        (base/"extra").symlink_to(inventory)
        with self.assertRaises(ValueError):
            review.check_bundle(base)

    def test_no_ambiguous_or_escaping_names(self):
        for name in ("../outside", "/absolute", "has\nnewline", "alias//name", "SHA256SUMS"):
            with self.assertRaises(ValueError):
                kit.write_bundle({name:b"data"}, self.folder/"unsafe")
        self.assertFalse((self.folder/"unsafe").exists())


if __name__ == "__main__":
    unittest.main()
