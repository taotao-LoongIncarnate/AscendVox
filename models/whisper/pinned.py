"""Launch the existing general fixed-weight process with the original preparation flags."""
import os
import sys


def online(app, model, weight, run, ports):
    if model=='naijavox':
        os.environ.update({'ASR_STREAM762': 'on', 'ASR_FIRST769': 'on', 'ASR_REVISE766': 'on'})
        os.environ.update(ASR_ENC751='512',ASR_SCOPE751='auto',ASR_STREAM753='mel')
    cmd=[sys.executable,'-Bu',str(app/'serve275.py'),'--mode','joint','--profile','ready',
         '--prime-workers','--model',model,'--weights',str(weight),'--run',str(run),
         '--ports',*map(str,ports),'--active','5','--startup','slim','--encoder-scratch','reuse',
         '--prepare-queued','--reserve-next','--encoder-fc1','direct']
    os.chdir(app)
    os.execv(sys.executable,cmd)
