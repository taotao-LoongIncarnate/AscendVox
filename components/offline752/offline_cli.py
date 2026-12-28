"""Unified CLI. Each execution creates its own resident engine and exits after the last order."""
import time
START=time.monotonic_ns()
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--model',choices=('naijavox','large-v3'),default='naijavox')
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--manifest',type=Path,action='append',required=True,
                   help='UTF-8 JSONL, relative audio paths resolved next to the manifest; repeat for another order')
    p.add_argument('--policy',choices=('serial','fifo','duration','ranked','rank19','rank19-ahead','rank19-trim'),
                   default='ranked',help='Only explicit rank19* choices use compressed states and calibrated INT8 layers.')
    args=p.parse_args()
    if args.policy.startswith('rank19'):
        if args.model!='naijavox':
            p.error('Rank19 requires the calibrated NaijaVox checkpoint')
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parent/'rank752'))
        from batch752 import run
        name={'rank19':'rank','rank19-ahead':'ahead','rank19-trim':'trim'}[args.policy]
        return run([(m,name)for m in args.manifest],args.weights,args.run,START)
    from offline752 import run_orders
    return run_orders([(m,args.policy)for m in args.manifest],args.model,args.weights,args.run,START)
if __name__=='__main__':
    raise SystemExit(main())
