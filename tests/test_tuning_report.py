"""Saved customer reports should stand alone without an accelerator or original recordings."""
import json
from pathlib import Path
import runpy
import shlex
import tempfile
import unittest

explain = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tools/tuning_report.py"))["explain"]


class Decision(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="customer's measurements ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.header = dict(schema="ascendvox-optimize-v1", preview_only=False, model_id="example",
                           backend="direct", input=dict(fit=25,test=155,labelled=True,workload="live"),
                           status="selected", launch_file="ignored", details="/path/on/source/machine",
                           command="do-not-execute")
        self.winner = dict(lanes=152,variant="fitted",seeds=[1579,3141],worst_first_p95_ms=100.132,
                           worst_final_p95_ms=114.2,wer_percent=11.636,p95_headroom_pct=13)

    def render(self, *, english=False, **details):
        folder = self.root/{"native":"native","general":"short","batch":"batch"}[self.header["route"]]
        folder.mkdir(exist_ok=True)
        (folder/"report.json").write_text(json.dumps(details))
        (self.root/"report.json").write_text(json.dumps(self.header))
        return explain(self.root, english=english)

    def test_live_choice_and_single_run(self):
        self.winner["prompt_scores"] = dict(en=dict(worst_percent=9.2,limit_percent=9.35),
                                             yo=dict(worst_percent=12.7,limit_percent=13.1))
        self.header.update(route="general",direct_mode="direct-select",selection=self.winner)
        out = self.render(seconds=300)
        self.assertIn("direct-select",out)
        self.assertIn("100.13 / 114.20",out)
        self.assertIn("11.64%",out)
        self.assertIn("300 s × 2",out)
        self.assertIn("yo 12.70% / 13.10%",out)
        self.assertNotIn("do-not-execute",out)
        self.assertEqual(shlex.split(out.splitlines()[-1]),["bash","start.sh","serve","--reuse",str(self.root),"--foreground"])
        self.winner["seeds"] = [1579]
        self.assertIn("Single run",self.render(english=True, seconds=120))

    def test_report_selected_timing_counts_and_leave_old_receipts_unlabelled(self):
        self.header.update(route="native",selection=self.winner)
        self.assertNotIn("迟到次数", self.render(seconds=300))
        self.winner["replay_counts"] = [
            dict(seed=seed, requests=1000+i, failed=0, late_first=3+i, late_final=i,
                 paired_pass=10, paired_total=10) for i,seed in enumerate(self.winner["seeds"])]
        out = self.render(seconds=300)
        self.assertIn("所选回放共 2001 次请求 · 失败 0 · 30 秒窗口通过 20/20",out)
        self.assertIn("迟到次数 · 首响 / 定稿 7 / 1",out)
        self.winner["replay_counts"].pop()
        self.assertNotIn("迟到次数", self.render(seconds=300))

    def test_native_group_review_and_no_launch(self):
        self.header.update(route="native",status="review",selection=None,reason="no_passing_trial")
        self.header["input"]["derived_calibration"] = dict(derived_fc1=20,short144_splice_indices=[3,7])
        item = dict(passed=False,wer_rise_pp=.893)
        out = self.render(trials=[dict(reasons=["group_wer"],quality_by=dict(group={"private name":item}))])
        self.assertIn("0.89 个百分点",out)
        self.assertIn("分组质量超限",out)
        self.assertIn("跨接缝前缀 2",out)
        self.assertNotIn("private name",out)
        self.assertNotIn("bash",out)

    def test_diagnose_distinct_inputs_not_repeated_decisions(self):
        self.header.update(route="batch",status="review",reason="ordinary failed",selection=None)
        diag = dict(no_eos=20,order_count=4,repeats_identical=True,unique_no_eos=5,
                    unique_by_language={"ha":5},diagnose="private command")
        trials = [dict(route="ordinary",eligible=False,reason="20 unfinished decodes")]
        out = self.render(recovery=diag,trials=trials)
        for item in ("4 轮共 20 次", "涉及 5 条输入", "ha 5", "无法核定质量"):
            self.assertIn(item,out)
        for item in ("private", "20 unfinished decodes","×","WER"):
            self.assertNotIn(item,out)
        diag["score"] = "private path"
        out = self.render(recovery=diag,trials=trials)
        self.assertIn("recover-batch --tuning",out)
        self.assertNotIn("private",out)
        del diag["unique_no_eos"],diag["unique_by_language"]
        self.assertIn("5 distinct inputs",self.render(recovery=diag,trials=trials,english=True))
        diag["repeats_identical"]=False
        self.assertNotIn("distinct inputs",self.render(recovery=diag,trials=trials,english=True))

    def assert_private_fields_absent(self, report):
        # A parent of TMPDIR can legitimately contain "private". Check the
        # exact, quoted reuse command separately from the redacted report.
        *lines, command = report.splitlines()
        self.assertEqual(shlex.split(command), ["bash", "start.sh", "api", str(self.root)])
        self.assertNotIn("private", "\n".join(lines))

    def test_batch_speed_and_worst_quality_slices_use_recorded_word_counts(self):
        self.header.update(route="batch",selection=dict(route="dhi"))
        def arm(name, warm, x, y, z, eligible=True):
            return dict(route=name,warm_x=warm,cold_x=2.,eligible=eligible,wer_percent=100*(x+y)/1000,
                        groups={"private group":dict(words=200,word_errors=x),"other":dict(words=800,word_errors=y)},
                        languages={"private language":dict(words=250,word_errors=z),"x":dict(words=750,word_errors=x+y-z)})
        a = arm("ordinary",40.,20,80,25)
        b = arm("dhi",320.,21,75,26)
        c = arm("full-graph",360.,19,75,27,False)
        c.update(critical_missed=1)
        args = dict(trials=[a,b,c],objective="warm",max_wer_rise_pp=.5,quality_tie_pct=1.)
        out = self.render(**args)
        for text in ("相对全窗 8.00×", "增量上限 0.5 个百分点", "分组最大变化 +0.500",
                     "语种最大变化 +0.400", "语种最大变化 +0.800", "关键词漏识 1", "1% 范围",
                     "语种最高 WER 10.40%", "分组最高 WER 10.50%", "未设置。需要时指定 --max-wer"):
            self.assertIn(text,out)
        self.assertIn("Absolute WER limit per group and language 18.00%",self.render(**args,max_wer=18,english=True))
        self.assert_private_fields_absent(out)
        en = self.render(english=True,**args)
        self.assertIn("Worst language change +0.800 pp",en)
        self.assertIn("vs ordinary 8.00×",en)
        self.assert_private_fields_absent(en)
        args["objective"] = "cold"
        b["groups"]["other"]["words"] = 0
        del b["languages"]["x"]
        line = next(line for line in self.render(**args).splitlines() if " · dhi · " in line)
        self.assertIn("相对全窗 1.00×",line)
        self.assertNotIn("最大变化",line)

    def test_unlabelled_warm_speed_and_differences(self):
        self.header.update(route="batch",selection=dict(route="full-graph"))
        self.header["input"].update(workload="batch",labelled=False)
        a = dict(route="full-graph",eligible=True,warm_x=1051.222,changed_text_or_tokens=0)
        b = dict(route="short-graded",eligible=False,warm_x=2100.,changed_text_or_tokens=11,
                 reason="Unlabelled results differ from ordinary text or tokens")
        out = self.render(objective="warm",trials=[a,b])
        self.assertIn("排除 · short-graded · 2100.00× · 输出不同 11",out)
        self.assertIn("选中 · full-graph · 1051.22×",out)
        self.assertNotIn("WER",out)
        self.assertEqual(shlex.split(out.splitlines()[-1]),["bash","start.sh","api",str(self.root)])

    def test_unlabelled_live_and_replay_exclusions(self):
        self.winner["prompt_scores"] = dict(ha=dict(worst_percent=.3,limit_percent=.5))
        self.header.update(route="general",selection=dict(self.winner,full_window_word_difference_percent=.22))
        self.header["input"]["labelled"] = False
        out = self.render(english=True,seconds=120,trials=[dict(excluded=["group_error_limit"]),
                          dict(tests=[dict(reasons=["stream_miss","missing_seeds"])])])
        self.assertIn("Difference from full window 0.22%",out)
        self.assertIn("Worst difference per language / limit",out)
        self.assertNotIn("WER",out)
        self.assertNotIn("missing_seeds",out)
        self.assertIn("stream_miss",out)
        self.assertIn("group_error_limit",out)

    def transcription(self, **extra):
        report = dict(schema="ascendvox-long-batch-v1", plan=False, model_id=self.header["model_id"], route="dhi",
                      source_counts={"complete":2,"flat":1},sources=3,rate_hz=16000,samples=160000,
                      flat_samples=32000,completed_samples=128000,orders=1,reported_orders=1,
                      preparation_s=.025,wall_s=.1,shared_resident=True,resident_exit=None,exit_code=0,
                      subtitles={"files":4,"failed":0},error="private user data")
        report.update(extra)
        return report

    def test_file_report_measures_completed_nonflat_audio_only(self):
        def read(**extra):
            (self.root/"report.json").write_text(json.dumps(self.transcription(**extra)))
            return explain(self.root)
        out = read()
        self.assertIn("接入常驻服务",out)
        self.assertIn("跳过的恒定信号 2.000 s",out)
        self.assertIn("文件处理总耗时 80.00×",out)
        self.assertIn("字幕文件 4",out)
        self.assertNotIn("private",out)
        self.assertNotIn("100.00×",out)
        self.assertIn("独立会话",read(shared_resident=False,resident_exit={"reported":1}))
        self.assertNotIn("×",read(completed_samples=0,flat_samples=160000,orders=0,reported_orders=0,
                                   source_counts={"flat":3},shared_resident=False))
        self.assertNotIn("×",read(plan=True,source_counts={"planned":3},completed_samples=0,reported_orders=0))
        self.assertIn("计划订单 1",explain(self.root))
        failure = read(exit_code=1,source_counts={"failed":1,"complete":2})
        self.assertIn("未完成",failure)
        self.assertIn("segments.jsonl",failure)
        self.assertNotIn("×",failure)
        self.assertNotIn("private",failure)

    def test_tune_with_recordings_reads_sibling_only_and_checks_identity(self):
        self.header.update(route="batch",selection=dict(route="dhi"),transcription_dir="/ignored/location")
        self.assertIn("No transcription receipt yet",self.render(english=True))
        receipt=self.root/"transcripts/report.json"
        receipt.parent.mkdir()
        receipt.write_text(json.dumps(self.transcription()))
        out=self.render(english=True)
        self.assertIn("Selected · dhi",out)
        self.assertIn("Shared service",out)
        self.assertIn("Transcribed duration / file processing time 80.00×",out)
        self.assertIn("Subtitle files 4",out)
        self.assert_private_fields_absent(out)
        for wrong in [dict(route="ordinary"),dict(model_id="another")]:
            receipt.write_text(json.dumps(self.transcription(**wrong)))
            with self.assertRaisesRegex(ValueError,"different transcription"):
                self.render()

    def test_no_preview_or_mismatched_detail(self):
        self.header.update(route="batch",selection=None,preview_only=True)
        with self.assertRaises(ValueError):
            self.render()
        self.header["preview_only"] = False
        with self.assertRaises(ValueError):
            self.render(model_id="another")


if __name__ == "__main__":
    unittest.main()
