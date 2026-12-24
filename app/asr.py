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
    if sys.argv[1:2]==['prepare-calibration']:
        from calibration_data import main as prepare_calibration
        return prepare_calibration(sys.argv[2:])
    if sys.argv[1:2]==['verify-model']:
        from verify_model import main as verify_model
        return verify_model(sys.argv[2:])
    if sys.argv[1:2]==['select']:
        from select_backend import main as compare
        return compare(sys.argv[2:])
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
    if (len(sys.argv)>1 and sys.argv[1] in ('register','inspect','calibrate','help-registered')) or any(
                a=='--registered' or a.startswith('--registered=') for a in sys.argv[1:]):
        from model_cli import cli
        args=sys.argv[1:]
        return cli(['--help'] if args==['help-registered'] else args,START)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False,epilog="See also doctor, online --profile short144 --help, prepare-calibration, register, inspect, verify-model, calibrate, select, transcribe, help-registered and offline --registered DIR --help. Fast batch mode uses the pinned NaijaVox checkpoint.")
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
    if model=='naijavox':
        os.environ.update({'ASR_STREAM762': 'on', 'ASR_FIRST769': 'on', 'ASR_REVISE766': 'on'})
        os.environ.update(ASR_ENC751='512',ASR_SCOPE751='auto',ASR_STREAM753='mel')
    cmd=[sys.executable,'-Bu',str(APP/'serve275.py'),'--mode','joint','--profile','ready',
         '--prime-workers','--model',model,'--weights',str(weight),'--run',str(run),
         '--ports',*map(str,ports),'--active','5','--startup','slim','--encoder-scratch','reuse',
         '--prepare-queued','--reserve-next','--encoder-fc1','direct']
    os.chdir(APP)
    os.execv(sys.executable,cmd)
if __name__=='__main__':raise SystemExit(main())
