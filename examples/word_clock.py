"""Count timestamped utterances without printing a recording's text."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import faster_whisper as fw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='local registration or original CTranslate2 export')
    parser.add_argument('audio', type=Path, help='local WAV file, including 8 kHz')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--expected-id', help='trusted registration ID from AscendVox')
    source.add_argument('--upstream', action='store_true', help='use original faster-whisper 1.2.1 on CPU')
    parser.add_argument('--device', choices=['cpu', 'npu'], default='cpu')
    parser.add_argument('--language', default='en')
    parser.add_argument('--window', type=int, default=30, metavar='SECONDS')
    parser.add_argument('--vad', action='store_true', help='let this engine choose speech regions')
    args = parser.parse_args()
    if args.upstream:
        if fw.__version__ != '1.2.1' or args.device != 'cpu':
            parser.error('use an independent faster-whisper 1.2.1 CPU environment for --upstream')
    elif fw.__version__ != '0+ascendvox':
        parser.error('use the AscendVox interpreter for a registered model')
    if not 1 <= args.window <= 30:
        parser.error('window must be 1 to 30 seconds')
    source = str(args.model.resolve(strict=True))
    path = str(args.audio.resolve(strict=True))
    options = {} if args.upstream else dict(expected_id=args.expected_id)
    frontend = {} if args.upstream else dict(feature_padding='faster_whisper')
    model = fw.WhisperModel(source, device=args.device, cpu_threads=1, local_files_only=True,
                            compute_type='float32' if args.device == 'cpu' else 'float16', **options)
    count = 0
    with nullcontext(model) if args.upstream else model:
        segments, info = model.transcribe(path, language=args.language, beam_size=1, temperature=0.,
                                          without_timestamps=False, word_timestamps=True,
                                          condition_on_previous_text=False, no_speech_threshold=.6,
                                          chunk_length=args.window, vad_filter=args.vad, **frontend)
        for row in segments:
            count += 1
            words = row.words or []
            print(json.dumps(dict(event='segment', index=count, words=len(words),
                                  start_ms=round(float(row.start)*1000), end_ms=round(float(row.end)*1000))))
        print(json.dumps(dict(event='complete', segments=count, seconds=float(info.duration),
                              selected_seconds=float(info.duration_after_vad), engine=fw.__version__)))


if __name__ == '__main__':
    main()
