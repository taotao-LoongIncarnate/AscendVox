"""Transcribe a local audio file and write the original segment and word timeline."""
from pathlib import Path
import argparse,json,os
from dataclasses import asdict
from model_shape import emit

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,prog='asr.py transcribe',allow_abbrev=False)
    k=p.add_mutually_exclusive_group(required=True)
    k.add_argument('--registered',type=Path)
    k.add_argument('--source',type=Path)
    p.add_argument('--registry',type=Path)
    p.add_argument('--expect-id')
    p.add_argument('--device',choices=['cpu','910B3','auto'],default='910B3')
    p.add_argument('--run',required=True,type=Path,help='new run directory for transcript and load receipts')
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--language',help='omit to detect from model logits')
    p.add_argument('--task',choices=['transcribe','translate'],default='transcribe')
    p.add_argument('--vad-filter',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--min-silence-ms',type=int,default=600)
    p.add_argument('--speech-pad-ms',type=int,default=180)
    p.add_argument('--chunk-length',type=float,default=30.)
    p.add_argument('--word-timestamps',action='store_true')
    p.add_argument('--no-context',action='store_true')
    p.add_argument('--initial-prompt')
    p.add_argument('--beam-size',type=int,default=1)
    p.add_argument('--max-new-tokens',type=int,default=256)
    p.add_argument('--language-detection-segments',type=int,default=1)
    args=p.parse_args(argv)
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1")
    from faster_whisper import WhisperModel
    vad=dict(min_silence_duration_ms=args.min_silence_ms,speech_pad_ms=args.speech_pad_ms) if args.vad_filter else None
    path=args.audio.resolve(strict=True)
    if args.registered and not (args.registered/'model.json').is_file():
        p.error('--registered must name a registered model')
    with WhisperModel(args.registered or args.source, device=args.device, registry=args.registry,
                      expected_id=args.expect_id,run_dir=args.run) as model:
        rows,info=model.transcribe(path,language=args.language,task=args.task,beam_size=args.beam_size,
            vad_filter=args.vad_filter,vad_parameters=vad,word_timestamps=args.word_timestamps,
            condition_on_previous_text=not args.no_context,initial_prompt=args.initial_prompt,
            max_new_tokens=args.max_new_tokens,chunk_length=args.chunk_length,
            language_detection_segments=args.language_detection_segments)
        result=dict(model_id=model.model_id,info=asdict(info),segments=[asdict(r)for r in rows])
        emit(args.run/'transcript.json',result)
    print(json.dumps(dict(model_id=result['model_id'],language=info.language,
                          duration=info.duration,segments=len(result['segments']),output=str(args.run/'transcript.json')),
                     ensure_ascii=False))
    return 0
