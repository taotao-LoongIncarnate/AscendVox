"""用已注册的本地模型分块识别一条录音。默认仅输出统计。"""
import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--registered", type=Path, required=True)
    parser.add_argument("--expect-id", required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--device", choices=("cpu", "npu"), required=True)
    parser.add_argument("--preview", action="store_true", help="启用临时识别并统计预览轮次")
    parser.add_argument("--show-text", action="store_true", help="在本机标准输出显示识别文本")
    args = parser.parse_args()

    # 在导入前检查实际命中的 SDK。
    root = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]).resolve(strict=True)
    expected = root / "faster_whisper" / "__init__.py"
    entry = find_spec("faster_whisper")
    if entry is None or not entry.origin or Path(entry.origin).resolve() != expected:
        raise RuntimeError("没有找到打包的 AscendVox SDK，请检查脚本目录和导入路径")
    import faster_whisper as fw
    if fw.__version__ != "0+ascendvox":
        raise RuntimeError("导入的 SDK 版本不符")

    total = segments = words = 0
    last_end = 0.0
    displayed = ()

    def accept(update, final):
        nonlocal segments, words, last_end, displayed
        if update.samples != total or update.final != final or (final and update.preview):
            raise RuntimeError("音频位置或结束状态不一致")
        for row in update.committed:
            if row.id != segments + 1 or not 0 <= last_end <= row.start <= row.end:
                raise RuntimeError("定稿顺序异常")
            last_end = row.end
            segments += 1
            words += len(row.words or ())
        if args.show_text:
            current = tuple(row.text for row in update.preview)
            if update.committed or current != displayed or final:
                # 同一更新只提交一次。旧预览整体替换，包括清空。
                event = dict(samples=total, final=final,
                             append=[dict(id=s.id, start=s.start, end=s.end, text=s.text)
                                     for s in update.committed],
                             replace_preview=current)
                print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
            displayed = current

    precision = "float16" if args.device == "npu" else "float32"
    with fw.WhisperModel(str(args.registered), expected_id=args.expect_id,
                         device=args.device, compute_type=precision,
                         cpu_threads=1, local_files_only=True) as model:
        if str(model.device).split(":")[0] != args.device:
            raise RuntimeError("实际设备与请求设备不一致")
        previews = (dict(first_preview_interval=1.2, preview_interval=3.,
                         max_preview_tokens=min(48, model.max_length)) if args.preview else {})
        with model.stream(language=args.language, beam_size=1, temperature=0.,
                          word_timestamps=True, without_timestamps=True,
                          condition_on_previous_text=False, vad_filter=True,
                          feature_padding="faster_whisper", chunk_length=12,
                          max_feed_samples=1600, require_offsets=True, **previews) as stream:
            for chunk in fw.iter_audio(str(args.audio), chunk_samples=1600):
                update = stream.feed(chunk, start_sample=total)
                total += len(chunk)
                accept(update, False)
            accept(stream.flush(end_sample=total), True)
            result = dict(sdk=fw.__version__, device=str(model.device),
                          samples=total, segments=segments, words=words)
            if args.preview:
                result.update(preview_rounds=stream.preview_rounds,
                              preview_exhaustions=stream.preview_exhaustions)
            print(json.dumps(result))


if __name__ == "__main__":
    main()
