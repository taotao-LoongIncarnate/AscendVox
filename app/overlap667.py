"""Cold options independent of model content, reference transcripts and arrival rates."""
from os import environ

def options(args):
    queue=bool(args.prepare_queued)
    reserve=bool(args.reserve_next)
    if (queue or reserve) and (args.mode!='joint' or args.profile!='ready'):
        raise ValueError('queue extensions require --profile ready --mode joint')
    environ['ASR_PREPARE_667']='1' if queue else '0'
    environ['ASR_RESERVE_667']='1' if reserve else '0'

def cpu():
    return environ.get('ASR_PREPARE_667')=='1'

def reserve():
    return environ.get('ASR_RESERVE_667')=='1'

def flags():
    return dict(prepare_queued=cpu(),reserve_next=reserve(),maximum_ahead=2 if cpu()else 0)
