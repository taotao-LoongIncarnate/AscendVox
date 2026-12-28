"""Read saved Direct results, or use --resident to inspect an existing local API."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import shlex
import sys


REASONS = {
    "Unlabelled results differ from ordinary text or tokens": "无标注，输出与对照不一致",
    "Missing, failed or empty output": "输出缺失、失败或为空",
    "no_passing_trial": "没有通过全部要求的档位",
    "no_eligible_short_setting": "没有通过全部要求的短窗配置",
    "confirmation_failed": "独立种子复测未通过",
    "group_wer": "分组质量超限", "language_wer": "分语种质量超限",
    "group_error_increase": "分组差异增量超限", "group_error_limit": "分组词错率超限",
    "relative_wer": "整体差异增量超限", "absolute_wer": "整体词错率超限",
    "missing_quality": "缺少完整质量结果", "missing_response_or_critical_phrase": "缺少响应或漏掉关键词",
    "lanes": "逐路未过", "stream_miss": "逐路未过", "latency": "时延未过",
    "insufficient_p95_headroom": "时延余量不足", "failed_requests": "请求失败",
    "incompatible_or_unverified_geometry": "模型结构不符合原生路径",
    "need_44_fit_including_16_short_and_20_long": "原生路径需 44 条拟合录音，含至少 16 短和 20 长",
}


def fmt(value, suffix=""):
    return "—" if value is None else f"{value:.2f}{suffix}"


def largest_rise(arm, ordinary, scope):
    """Use the same per-slice word counts as selection. Keep customer slice names local."""
    rows = arm.get(scope)
    base = ordinary.get(scope)
    if not rows or not base or rows.keys() != base.keys():
        return None
    deltas = []
    for key, row in rows.items():
        ref = base[key]
        if (not row.get("words") or row["words"] != ref.get("words")
                or row.get("word_errors") is None or ref.get("word_errors") is None):
            return None
        deltas.append(100 * (row["word_errors"] - ref["word_errors"]) / row["words"])
    return max(deltas)


def recording_report(data, english):
    """Count transcribed audio only. A plan or an incomplete job has no delivered rate."""
    def tr(zh,en):
        return en if english else zh

    if data.get("schema") != "ascendvox-long-batch-v1":
        raise ValueError("expected a transcription result / 请选择文件转写目录")
    counts = data["source_counts"]
    plan, code = data["plan"], data["exit_code"]
    done = counts.get("complete",0)
    flat = counts.get("flat",0)
    total, completed = data["samples"], data["completed_samples"]
    rate, wall = data["rate_hz"], data["wall_s"]
    if rate <= 0 or not 0 <= completed <= total or wall < 0:
        raise ValueError("invalid sample or timing totals / 音频样点或耗时有误")
    state = (tr("未完成", "Incomplete") if code else tr("仅预览", "Plan only") if plan
             else tr("转写完成", "Finished"))
    lines = [f"{state} · {data['route']} · {tr('退出码', 'exit')} {code}",
             tr("录音", "Files") + f" {data['sources']} · "
             + tr("完成", "Complete") + f" {done} · " + tr("恒定信号", "Flat") + f" {flat} · "
             + tr("失败", "Failed") + f" {counts.get('failed',0)}",
             tr("音频总长", "Input") + f" {total/rate:.3f} s · "
             + tr("已转写", "Transcribed") + f" {completed/rate:.3f} s · "
             + tr("跳过的恒定信号", "Skipped flat audio") + f" {data['flat_samples']/rate:.3f} s"]
    if plan:
        lines.append(tr("计划订单", "Planned orders") + f" {data['orders']}")
    else:
        source = (tr("接入常驻服务","Shared service") if data.get("shared_resident")
                  else tr("独立会话","New session") if data.get("resident_exit")
                  else tr("未确认服务回执","No service receipt") if data["orders"]
                  else tr("无需启动服务","No service needed"))
        lines.append(source + " · " + tr("已收回执 / 计划订单", "Receipts / planned orders")
                     + f" {data['reported_orders']}/{data['orders']}")
    lines.append(tr("文件处理总耗时", "File processing time") + f" {wall:.3f} s · "
                 + tr("其中准备", "including preparation") + f" {data['preparation_s']:.3f} s")
    if (not code and not plan and done and wall > 0 and completed > 0
            and completed + data["flat_samples"] == total and done + flat == data["sources"]
            and data["reported_orders"] == data["orders"]):
        lines.append(tr("已转写音频 / 文件处理总耗时", "Transcribed duration / file processing time")
                     + f" {completed/rate/wall:.2f}×")
    if sub := data.get("subtitles"):
        lines.append(tr("字幕文件", "Subtitle files") + f" {sub['files']} · "
                     + tr("字幕失败录音", "Files with subtitle errors") + f" {sub['failed']}")
    if code:
        lines.append(tr("在本地查看 sources.jsonl 和 segments.jsonl。",
                        "Check sources.jsonl and segments.jsonl locally."))
    return "\n".join(lines)


def resident_report(root, *, english=False, max_wer_rise_pp=None):
    """Read a single health snapshot without starting, warming up or stopping the API."""
    def tr(zh, en):
        return en if english else zh

    client = runpy.run_path(str(Path(__file__).with_name("resident_whisper.py")))["ResidentWhisper"]
    with client(root, require_resident=True, timeout=5, max_wer_rise_pp=max_wer_rise_pp) as model:
        info = model.health()
    stat = info["batches"]
    state = (tr("已加载", "Loaded") if info["warmed"]
             else tr("等待首批加载", "Waiting for first batch"))
    lines = [
        f"{tr('常驻服务', 'Resident API')} · {info['route']} · {state}",
        f"{tr('批次', 'Batches')} {stat['orders']} · {tr('音频行', 'Rows')} {stat['rows']} · "
        f"{tr('失败行', 'Failed rows')} {stat['failed_rows']} · "
        f"{tr('最近批量 / 每单上限', 'Last batch / limit')} {stat['last']}/{info['max_batch']}",
    ]
    if info.get("dhi_fit") == "restored":
        lines.append(tr("DHI 已复用校验通过的拟合参数。", "DHI reused the verified fit."))
    elif info.get("dhi_fit") == "refit":
        lines.append(tr("DHI 已重新拟合。", "DHI recomputed the fit."))
    if stat.get("active_x") is not None:
        lines += [
            f"{tr('成功音频', 'Successful audio')} {stat['completed_audio_s']:.3f} s · "
            f"{tr('累计处理', 'Active time')} {stat['active_s']:.3f} s · {fmt(stat['active_x'], '×')}",
            f"{tr('最近一批', 'Last batch')} {stat['last_audio_s']:.3f} s · "
            f"{tr('处理', 'Active')} {stat['last_active_s']:.3f} s · {fmt(stat['last_active_x'], '×')} · "
            f"{tr('最早请求等待', 'Oldest request waited')} {stat['last_wait_s']*1000:.1f} ms",
            tr("倍速不含预热单、排队和客户端传输。", "Rates exclude warmup orders, queueing and client transfer."),
        ]
    return "\n".join(lines)


def explain(root, *, english=False):
    root = Path(root).expanduser().resolve(strict=True)
    report = json.loads((root/"report.json").read_bytes())
    if report.get("schema") == "ascendvox-long-batch-v1":
        return recording_report(report,english)
    if (report.get("schema") != "ascendvox-optimize-v1" or report.get("backend") != "direct"
            or report.get("preview_only") is not False):
        raise ValueError("expected Direct tuning or transcription results / 请选择 Direct 调优或文件转写目录")
    mode = report.get("route")
    folder = {"native":"native", "general":"short", "batch":"batch"}.get(mode)
    details = {}
    if folder and report.get("details"):
        details = json.loads((root/folder/"report.json").read_bytes())
        if details.get("model_id", report["model_id"]) != report["model_id"]:
            raise ValueError("different model / 选型记录中的模型不一致")
    def tr(zh, en):
        return en if english else zh

    def reason(key):
        return key if english else REASONS.get(key, key)

    data = report["input"]
    labelled = data["labelled"]
    pick = report.get("selection")
    title = tr("已选中", "Selected") if pick else tr("未选中", "No selection")
    route = (pick or {}).get("route") or report.get("direct_mode") or mode or data["workload"]
    lines = [f"{title} · {route}",
             f"{tr('拟合', 'Fit')} {data['fit']} · {tr('测试', 'Test')} {data['test']} · "
             + (tr("有标注", "Labelled") if labelled else
                tr("无标注，仅核对输出差异，识别准确率未知", "Unlabelled. Output comparison only. Accuracy unknown."))]
    if fit := data.get("derived_calibration"):
        lines.append(tr("仅从拟合集拼接校准录音 ", "Joined calibration clips from fit data only ")
                     + str(fit["derived_fc1"]) + " · " + tr("跨接缝前缀 ", "prefixes crossing joins ")
                     + str(len(fit["short144_splice_indices"])))
    trials = details.get("trials", [])
    recovery = details.get("recovery") or report.get("recovery") or {}
    if mode == "batch":
        warm = details.get("objective") == "warm"
        if trials and not recovery.get("no_eos"):
            lines.append(tr("热单内部实时倍速，未含加载与传输", "Warm engine rate, excluding load and transfer")
                         if warm else tr("冷单实时倍速，计入命令耗时", "Cold rate including command time"))
        ordinary = next((arm for arm in trials if arm["route"] == "ordinary"), {})
        rate_key = "warm_x" if warm else "cold_x"
        budget = details.get("max_wer_rise_pp", report.get("max_wer_rise_pp"))
        if labelled and ordinary and budget is not None and not recovery.get("no_eos"):
            lines.append(tr("相对普通全窗，逐组和逐语种词错率增量上限 ",
                            "Maximum WER increase per group and language vs ordinary ")
                         + f"{budget:g}" + tr(" 个百分点", " pp"))
            absolute = details.get("max_wer")
            lines.append(tr("各组及各语种的 WER 上限 ", "Absolute WER limit per group and language ")
                         + (fmt(absolute,"%") if absolute is not None else
                            tr("未设置。需要时指定 --max-wer。", "not set. Use --max-wer to set one.")))
        for arm in trials:
            result = tr("候选", "Eligible") if arm.get("eligible") else tr("排除", "Excluded")
            if pick and arm["route"] == pick["route"]:
                result = tr("选中", "Selected")
            speed = fmt(arm.get(rate_key), "×")
            score = ("WER " + fmt(arm.get("wer_percent"), "%") if labelled else
                     tr("输出不同 ", "Differences ") + str(arm.get("changed_text_or_tokens", "—")))
            parts = [result, arm["route"], speed, score]
            if arm is not ordinary and ordinary.get(rate_key) and arm.get(rate_key):
                parts.append(tr("相对全窗 ", "vs ordinary ") + fmt(arm[rate_key] / ordinary[rate_key], "×"))
            if labelled and arm is not ordinary:
                for scope,title in (("groups",tr("分组最大变化", "Worst group change")),
                                    ("languages",tr("语种最大变化", "Worst language change"))):
                    change = largest_rise(arm, ordinary, scope)
                    if change is not None:
                        parts.append(f"{title} {change:+.3f}" + tr(" 个百分点", " pp"))
            if labelled and arm.get("critical_missed"):
                parts.append(tr("关键词漏识 ", "Missed phrases ") + str(arm["critical_missed"]))
            if arm is ordinary and recovery.get("no_eos"):
                count = recovery["no_eos"]
                rounds = recovery["order_count"]
                unique = recovery.get("unique_no_eos")
                if unique is None and recovery.get("repeats_identical") and rounds:
                    unique = count // rounds
                parts = [result, arm["route"], tr(f"{rounds} 轮共 {count} 次未生成结束词元",
                                                   f"{count} missing end tokens across {rounds} runs")]
                if unique is not None:
                    parts.append(tr(f"涉及 {unique} 条输入", f"{unique} distinct inputs"))
                parts.extend(f"{lang} {num}" for lang,num in recovery.get("unique_by_language",{}).items())
            elif not arm.get("eligible") and arm.get("reason"):
                parts.append(reason(arm["reason"]))
            lines.append("  " + " · ".join(parts))
            if labelled and arm.get("wer_percent") is not None and (
                    arm is ordinary or (pick and arm["route"] == pick["route"])):
                worst = []
                for key, heading in (("languages",tr("语种最高 WER", "Highest language WER")),
                                     ("groups",tr("分组最高 WER", "Highest group WER"))):
                    slices = arm.get(key) or {}
                    if len(slices)>1 and all(r.get("words") and r.get("word_errors") is not None
                                             for r in slices.values()):
                        rate = max(100*r["word_errors"]/r["words"] for r in slices.values())
                        worst.append(f"{heading} {rate:.2f}%")
                if worst:
                    lines.append("    "+" · ".join(worst))
        if warm and labelled and (tie := details.get("quality_tie_pct", report.get("quality_tie_pct"))) is not None:
            lines.append(tr(f"最快合格热单的 {tie:g}% 范围内优先较低词错率。",
                            f"Within {tie:g}% of the fastest eligible warm rate, lower WER wins."))
    elif mode in ("general", "native"):
        bad = Counter()
        gaps = []
        for arm in trials:
            bad.update(arm.get("excluded", []))
            for test in arm.get("tests", [arm]):
                if not test.get("awaiting_confirmation"):
                    bad.update(r for r in test.get("reasons", []) if r != "missing_seeds")
                if route == "direct-queue" and test.get("rejected_429"):
                    lines.append(f"{arm['variant']} · {test['lanes']} {tr('路', 'streams')} · "
                                 f"{tr('种子', 'seed')} {test.get('seed',details.get('seed','—'))} · "
                                 f"Q{test['queue_capacity']} · HTTP 429 × {test['rejected_429']}")
            for group in arm.get("quality_by", {}).get("group", {}).values():
                if not group["passed"]:
                    gaps.append(group["wer_rise_pp"])
        if pick:
            seconds = pick.get("seconds", details.get("seconds", "—"))
            seeds = pick["seeds"]
            lines.append(f"{pick['lanes']} {tr('路', 'streams')} · {pick['variant']} · "
                         f"{seconds} s × {len(seeds)} · {tr('种子', 'seeds')} " + ", ".join(map(str, seeds)))
            if route == "direct-queue":
                lines.append(tr("所选每进程队列容量 ", "Selected queue per worker ") + f"Q{pick['config']['queue_capacity']}")
            measurements = pick.get("replay_counts")
            if measurements and [m["seed"] for m in measurements] == seeds:
                def total(key):
                    return sum(m[key] for m in measurements)
                lines.append(tr("所选回放共 ", "Selected replays · requests ") + str(total("requests"))
                             + tr(" 次请求 · 失败 ", " · failed ") + str(total("failed"))
                             + tr(" · 30 秒窗口通过 ", " · 30 s windows passed ")
                             + f"{total('paired_pass')}/{total('paired_total')}")
                lines.append(tr("迟到次数 · 首响 / 定稿 ", "Late responses · first / final ")
                             + f"{total('late_first')} / {total('late_final')}")
            if len(seeds) == 1:
                lines.append(tr("仅单轮，尚未用独立种子确认。", "Single run. Independent confirmation pending."))
            lines.append(tr("最慢一路 P95 · 首响 / 定稿 ", "Worst stream P95 · first / final ")
                         + fmt(pick.get("worst_first_p95_ms")) + " / " + fmt(pick.get("worst_final_p95_ms"))
                         + " ms · " + tr("余量 ", "headroom ") + fmt(pick.get("p95_headroom_pct"), "%"))
            if labelled:
                lines.append(tr("所选回放最高词错率 ", "Highest selected WER ") + fmt(pick.get("wer_percent"), "%"))
            elif pick.get("full_window_word_difference_percent") is not None:
                lines.append(tr("相对全窗的词差异 ", "Difference from full window ")
                             + fmt(pick["full_window_word_difference_percent"], "%"))
            if pick.get("prompt_scores"):
                title = (tr("各语种最高词错率 / 上限", "Worst WER per language / limit") if labelled else
                         tr("各语种最高全窗词差异 / 上限", "Worst difference per language / limit"))
                lines.append(title + " · " + " · ".join(
                    f"{lang} {fmt(v['worst_percent'], '%')} / {fmt(v['limit_percent'], '%')}"
                    for lang,v in sorted(pick["prompt_scores"].items())))
            if pick.get("critical_phrases_requested") and not pick.get("critical_phrases_online_verified"):
                lines.append(tr("在线回放未核验关键词。", "Critical phrases unverified online."))
        if bad:
            lines.append(tr("各档排除原因 ", "Exclusions ") + " · ".join(f"{reason(k)} × {n}" for k,n in bad.most_common()))
        if gaps:
            lines.append(tr("未通过的分组最大增量 ", "Largest rise in failed groups ")
                         + fmt(max(gaps), tr(" 个百分点", " pp")))
    if not pick:
        if recovery.get("no_eos"):
            lines.append(tr("普通全窗未完成，无法核定质量。请查看本地报告的 recovery.diagnose。",
                            "Full-window baseline incomplete. Quality unverified. See recovery.diagnose in the local report."))
            if recovery.get("score"):
                lines.append(tr("检查候选前先阅读 recovery.retry。已有候选可用 recover-batch --tuning 调优目录 离线评分。",
                                "See recovery.retry first. Score existing proposals offline with recover-batch --tuning TUNING_DIR."))
        else:
            lines.append(tr("原因 ", "Reason ") + reason(report["reason"]))
        lines.extend("  " + reason(k) for k in report.get("native_skipped", []))
        if mode == "native" and gaps:
            lines.append(tr("检查未通过分组的独立标注、语种和拟合录音，保留全窗对照。",
                            "Check failed groups against independent labels, languages and fit audio. Keep the full-window control."))
    if pick and report.get("transcription_dir"):
        path = root/"transcripts/report.json"
        if path.is_file():
            transcription = json.loads(path.read_bytes())
            if transcription["model_id"] != report["model_id"] or transcription["route"] != route:
                raise ValueError("different transcription model or route / 转写模型或路径不一致")
            lines.append(recording_report(transcription,english))
        else:
            lines.append(tr("尚无文件转写回执。","No transcription receipt yet."))
    if pick and report.get("launch_file"):
        cmd = ["api", str(root)] if mode == "batch" else ["serve", "--reuse", str(root), "--foreground"]
        lines.append(tr("服务已停止时可复用", "Reuse after stopping the service"))
        lines.append("  " + shlex.join(["bash", "start.sh", *cmd]))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--en", action="store_true", help="print in English")
    parser.add_argument("--resident", action="store_true", help="read the running API for this tuning directory")
    parser.add_argument("--max-wer-rise-pp", type=float, help="match a reselected resident API")
    args = parser.parse_args()
    if args.max_wer_rise_pp is not None and not args.resident:
        parser.error("--max-wer-rise-pp requires --resident")
    try:
        if args.resident:
            print(resident_report(args.folder, english=args.en, max_wer_rise_pp=args.max_wer_rise_pp))
        else:
            print(explain(args.folder, english=args.en))
    except (ValueError, OSError, TypeError, KeyError, RuntimeError) as exc:
        sys.exit(f"Cannot read tuning report / 无法读取调优报告 · {exc}")
