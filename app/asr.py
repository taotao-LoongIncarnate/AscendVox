"""One CLI for the 910B3 performance distribution. Python 3.11, CANN 8.5.1."""
import os, sys, time, argparse
START=time.monotonic_ns()
from pathlib import Path
APP=Path(__file__).resolve().parent

def main():
    # Explicit registration path. Public names retain their original pinned entry.
    if not __debug__: raise RuntimeError("checks require neutral optimization flags")
    if sys.argv[1:2]==['doctor']:
        from diagnostics import main as doctor_main
        return doctor_main(sys.argv[2:])
    if sys.argv[1:2]==['merge-adapter']:
        import av_paths
        from models.whisper.lora import main as merge
        return merge(sys.argv[2:])
    if sys.argv[1:2]==['render']:
        from render_transcript import main as render
        return render(sys.argv[2:])
    if sys.argv[1:2]==['fetch']:
        import av_paths
        from models.whisper.sources import main as fetch
        return fetch(sys.argv[2:])
    if sys.argv[1:2]==['prepare-calibration']:
        from calibration_data import main as prepare_calibration
        return prepare_calibration(sys.argv[2:])
    if sys.argv[1:2]==['verify-model']:
        from verify_model import main as verify_model
        return verify_model(sys.argv[2:])
    if sys.argv[1:2]==['replay-registered']:
        from performance_check import main as replay
        return replay(sys.argv[2:])
    if sys.argv[1:2]==['compare-registered']:
        from performance_check import compare
        return compare(sys.argv[2:])
    if sys.argv[1:2]==['select']:
        from select_backend import main as compare
        return compare(sys.argv[2:])
    if sys.argv[1:2]==['tune-batch']:
        import av_paths
        from offline.selection import main as tune
        return tune(sys.argv[2:])
    if sys.argv[1:2]==['online']:
        from start_service import normalize
        sys.argv[1:]=normalize(sys.argv[1:])
    if sys.argv[1:2]==['online'] and any(x=='--profile' or x.startswith('--profile=') for x in sys.argv[2:]):
        mode=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
        mode.add_argument('--profile',choices=['short144','general'],required=True)
        if sum(x=='--profile' or x.startswith('--profile=') for x in sys.argv[2:])!=1:mode.error('specify one profile')
        route,rest=mode.parse_known_args(sys.argv[2:])
        if route.profile=='short144':
            if os.name=='nt':
                import subprocess
                return subprocess.call([sys.executable,'-Bu',str(APP/'live812/entry812.py'),*rest])
            os.execv(sys.executable,[sys.executable,'-Bu',str(APP/'live812/entry812.py'),*rest])
        sys.argv[2:]=rest
    if sys.argv[1:2]==['transcribe']:
        from transcribe_file import main as audio_main
        return audio_main(sys.argv[2:])
    if (len(sys.argv)>1 and sys.argv[1] in ('probe','register','inspect','calibrate','prepare-short','help-registered')) or any(
                a=='--registered' or a.startswith('--registered=') for a in sys.argv[1:]):
        from model_cli import cli
        args=sys.argv[1:]
        try:
            return cli(['--help'] if args==['help-registered'] else args,START)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            if args[0] not in ('probe','register','inspect'):
                raise
            print(f"Cannot {args[0]} model: {exc}", file=sys.stderr)
            return 2
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,epilog="See also doctor, fetch --list, render, merge-adapter, online --profile short144 --help, prepare-calibration, probe, register, inspect, verify-model, calibrate, prepare-short, select, tune-batch, transcribe, help-registered and offline --registered DIR --help. Use --calibration for registered performance profiles.")
    p.add_argument('task',choices=['online','offline'])
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True,help='New run directory')
    p.add_argument('--model',choices=['naijavox','large-v3'],default='naijavox')
    p.add_argument('--ports',nargs=2,type=int,metavar=('A','B'),help='Loopback listeners of one shared inference engine')
    p.add_argument('--manifest',type=Path,action='append',help='Repeat for multiple offline orders in one process')
    p.add_argument('--offline-policy', choices=['fast','auto'], help='Offline batching policy for NaijaVox. The default is fast.')
    args=p.parse_args()
    model=args.model
    run=args.run.resolve()
    weight=args.weights.resolve(strict=True)
    if not weight.is_file():p.error('weights must name a file')
    if run.exists():p.error('run directory must be new')
    os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',
                      ASR_ENC751='off',ASR_STREAM753='off',ASR_SCOPE751='all')
    if args.task=='offline':
        os.environ.update({'ASR_STREAM762': 'off', 'ASR_FIRST769': 'off', 'ASR_REVISE766': 'off'})
        if args.ports or not args.manifest:p.error('offline requires --manifest and no --ports')
        from fast807 import run as offline
        return offline(args.manifest, model, weight, run, START, args.offline_policy)
    if args.offline_policy is not None:p.error('online does not take --offline-policy')
    if args.manifest:p.error('online does not take a manifest')
    ports=args.ports or [0,0]
    if any(x<0 or x>65535 for x in ports) or (ports[0] and ports[0]==ports[1]):p.error('invalid listener ports')
    os.environ.update({'ASR_STREAM762': 'off', 'ASR_FIRST769': 'off', 'ASR_REVISE766': 'off'})
    import av_paths
    from sdk.whisper import pinned_online
    return pinned_online(model, weight, run, ports)
if __name__=='__main__':raise SystemExit(main())
