"""Arbitrary-length WAV, bounded memory. Full 30 s greedy backend from the R19 source.
This is a functional path for external recordings, separate from fixed B200/B125 runs.
"""
from pathlib import Path
from types import SimpleNamespace
from array import array
from contextlib import nullcontext
import json,sys,tempfile,wave
from registry22 import D,unpack,REPLAYS,sha
from routes22 import LANGS,MODEL,require
RATE=16000
def splitpoint(pcm,low,high,target):
    """Select a cut between quiet 20ms blocks, using both sides of the boundary."""
    samples=array('h',pcm)
    if sys.byteorder!='little':samples.byteswap()
    hop=RATE//50
    first=max(2*hop,(low//hop)*hop)
    stop=min(len(samples)-2*hop,high)
    if first>=stop:return min(max(target,1),len(samples)-1)
    def key(i):
        return sum(z*z for z in samples[i-2*hop:i+2*hop]),abs(i-target)
    return min(range(first,stop+1,hop),key=key)
def chunks(reader):
    require(reader.getparams()[:3]==(1,2,RATE) and reader.getcomptype()=='NONE','expected 16 kHz mono PCM16 WAV')
    count=reader.getnframes()
    require(count>0,'empty recording')
    pos=0;pcm=b''
    while pos<count:
        need=min(count-pos,30*RATE)
        pcm+=reader.readframes(need-len(pcm)//2)
        require(len(pcm)==2*need,'incomplete WAV')
        n=need if pos+need==count else splitpoint(pcm,20*RATE,28*RATE,26*RATE)
        yield pos,pcm[:2*n]
        pos+=n
        pcm=pcm[2*n:]
def decode(engine,pcm,start,lang):
    frames=len(pcm)//2
    item=SimpleNamespace(pcm=pcm,lang=lang,duration=frames/RATE)
    results,stats=engine.infer([item])
    r=results[0]
    if not r['eos']:
        require(frames>RATE,'decoder token limit on a 1-second segment')
        n=splitpoint(pcm,frames//3,frames*2//3,frames//2)
        yield from decode(engine,pcm[:n*2],start,lang)
        yield from decode(engine,pcm[n*2:],start+n,lang)
        return
    require(not r['auto_language'] and len(r['prompt'])==4 and stats['encoder_window_s']==30,'unexpected decoding mode')
    yield dict(start_s=start/RATE,end_s=(start+frames)/RATE,text=r['text'],eos=True,tokens=len(r['tokens']),
               language_token=r['language_token'],audio_sha256=sha(pcm))
def run(args):
    require(args.lang in LANGS and args.wav.is_file(),'WAV path and language required')
    require(args.out is None or not args.out.exists(),'choose a new output file')
    with tempfile.TemporaryDirectory(dir=D) as sub:
        tmp=Path(sub)
        unpack('rank19',tmp)
        sys.path.insert(0,str(tmp/'engine/l20_ready/app/asr_adaptation'))
        from whisper_backend import Backend
        opts=SimpleNamespace(card='CPU' if args.cpu else '910B2',threads=4,model_dir=args.model_dir.resolve(),
                 model='naijavox',dtype='float16',ct2_dir=None,attention='eager',fp32_norm=False,
                 graph=False,short=False,max_tokens=256,no_cache=False,check_every=1,sync_stages=True)
        with wave.open(str(args.wav),'rb') as wav:
            groups=chunks(wav)
            first=next(groups)
            engine=Backend(opts)
            require(engine.snapshot['weights_sha256']==MODEL,'unexpected model')
            sink=args.out.open('x',encoding='utf-8') if args.out else nullcontext(sys.stdout)
            with sink as dst:
                from itertools import chain
                for start,data in chain([first],groups):
                    for entry in decode(engine,data,start,args.lang):
                        entry.update(card=opts.card,model=MODEL,backend='HF greedy FP16 30s full',
                                     source=REPLAYS['rank19'][1])
                        print(json.dumps(entry,allow_nan=False,ensure_ascii=False),file=dst,flush=True)
