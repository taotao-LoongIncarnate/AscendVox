"""用一条短人声 WAV 检查 stream_once.py 计数、修订和定稿。仅打印统计。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave


def check(ok, reason):
    if not ok:
        raise SystemExit(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--registered", required=True)
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--check-text", action="store_true", help="仅在内存中检查两个文本模式，不回显")
    args = parser.parse_args()
    with wave.open(args.audio, "rb") as audio:
        samples = audio.getnframes()
        check((audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
              and 48000 <= samples <= 160000, "请用 3 到 10 秒的 16 kHz 单声道 PCM16 人声 WAV")

    example = Path(__file__).resolve().with_name("stream_once.py")
    command = [sys.executable, "-PBu", "--", str(example), "--device", "cpu",
               "--registered", args.registered, "--expect-id", args.expect_id,
               "--audio", args.audio, "--language", args.language]
    base = transcript = None
    total = visible = 0
    for show in range(1 + args.check_text):
        for preview in (False, True):
            extra = (["--preview"] if preview else []) + (["--show-text"] if show else [])
            run = subprocess.run(command + extra, capture_output=True)
            check(run.returncode == 0, "子进程失败。请先在本机单独运行不显示文本的例子")
            events = [json.loads(line) for line in run.stdout.splitlines()]
            result = events.pop()
            if preview:
                rounds = result.pop("preview_rounds")
                check(0 <= result.pop("preview_exhaustions") <= rounds, "预览计数错误")
                check(rounds > 0, "未触发预览，请选用连续说话超过两秒的样本")
            if base is None:
                base = result
                check(set(base) == {"sdk", "device", "samples", "segments", "words"}
                      and base["sdk"] == "0+ascendvox" and base["device"] == "cpu"
                      and base["samples"] == samples and base["segments"] > 0 and base["words"] > 0,
                      "请核对模型、语言和录音，检查是否得到有效定稿")
            check(result == base and bool(events) == bool(show), "统计或默认输出发生变化")
            if show:
                rows, pending = [], []
                for i, event in enumerate(events, 1):
                    check(event["final"] == (i == len(events)), "结束标记错误")
                    rows.extend(event["append"])
                    pending = event["replace_preview"]
                    check(preview or not pending, "关闭预览后仍有临时文字")
                    visible += bool(pending)
                check(not pending and events[-1]["samples"] == samples, "尾段或预览未正确结束")
                check([row["id"] for row in rows] == list(range(1, base["segments"] + 1)),
                      "定稿序号不连续")
                if transcript is None:
                    transcript = rows
                check(rows == transcript, "开启预览后定稿发生变化")
            total += 1
    print(json.dumps(dict(modes=total, text_checked=args.check_text,
                          nonempty_preview_events=visible if args.check_text else None, **base)))


if __name__ == "__main__":
    main()
