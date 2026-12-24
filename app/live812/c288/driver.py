"""Single 910B3. Two loopback ports, one inference owner."""
from pathlib import Path
from contextlib import contextmanager
import hashlib,json,os,runpy,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE/'engine'
sys.path.insert(0,str(ROOT/'b2_serve'))
import serve
from http773 import install as install773
install773(serve)
SMALL=[1,2,3,5,8,12,16]
PLAN={1:[1],2:[1,2],3:[1,2,3],5:[1,2,3,5],8:SMALL[:5],12:[1,3,8,12],16:SMALL,
      32:[1,3,32],40:[1,8,16,40]}
for width in range(1,17):
    if width not in PLAN:PLAN[width]=[1,2,3,width] if width<8 else [1,3,8,width]

def exact_plan8():
    mode=os.getenv('EXACT8','all').strip().lower()
    if mode=='off':return mode
    if mode=='all':roots=list(range(1,17))
    elif mode=='lite':roots=[1,2,3,4,5,6,7,8,10,12,14,16]
    else:
        parts=mode.split(',')
        if not all(x.strip().isdecimal() for x in parts):
            raise ValueError('EXACT8 must be all, lite, off or a sorted list in 1..16')
        roots=list(map(int,parts))
        if roots!=sorted(set(roots)) or not 1<=roots[0]<=roots[-1]<=16:
            raise ValueError('EXACT8 expects distinct increasing widths in 1..16')
    for b in range(1,17):
        PLAN[b]=sorted({1,b,*(x for x in roots if x<b)})
    return mode

EXACT8=exact_plan8()

def configure():
    defaults={'W4_ATTENTION':'fia','WHISPER_PREFILL':'alias','W4_LN':'0','W5_LN':'auto',
              'WHISPER_VISIBLE':'1','WHISPER_EARLY':'1','WHISPER_BLOCK':'1','ENC_GRAPH':'0','W5_JOIN':'off'}
    out={k:os.environ.get(k,v) for k,v in defaults.items()}
    for name,permitted in [('W4_ATTENTION',('fa','fia','pfa')),('WHISPER_PREFILL',('alias','packed','off')),
           ('W4_LN',('0','1')),('W5_LN',('auto','native','tiny')),('W5_JOIN',('off','fused','watch')),
           ('WHISPER_VISIBLE',('0','1')),('WHISPER_EARLY',('0','1')),('ENC_GRAPH',('0','1'))]:
        if out[name] not in permitted:raise ValueError(name)
    if out['W5_JOIN']=='watch' and out['ENC_GRAPH']=='1':raise ValueError('watch uses host readbacks')
    os.environ.update(out,ENC_GRAPH_LIMIT='16',ENC_ATTN='fusion',ENC_LAYOUT='bsh',ENC_QKV='0',ENC_NORM='addln',ENC_CONV='native')
    out['EXACT8']=EXACT8
    out['prefill_sha256']=serve.digest(HERE/'prefill_opt.py')
    return out

def args(b,model,clips,state,port,dry=False):
    warm=PLAN[b]
    wait=int(os.environ.get('W5_WAIT_MS',{32:40,40:60}.get(b,0)))
    queue=128
    argv=['--engine-root',ROOT,'--cmd',ROOT/'b2_round2/r2'/f'flat{b}.cmd','--extra-version','v11',
          '--model-dir',model,'--manifest',Path(clips)/'manifest.jsonl','--run-dir',state,
          '--decoder-check',8,'--max-shapes',len(warm),'--round-batch','--tail-idle',0,'--port',port,'--queue-size',queue,'--wait-ms',wait]
    if warm[1:-1]:argv.extend(['--warm-shapes',*warm[1:-1]])
    if dry:argv.append('--dry-run')
    result=list(map(str,argv))
    parsed=serve.parse(result)
    assert parsed.enc=='flat' and parsed.batch_size==b and parsed.extra_version=='v11'
    assert serve.warm_plan(parsed)==warm and parsed.pg and parsed.ln and parsed.frontend=='view'
    return result

def main():
    b,model,clips,state,port,*more=sys.argv[1:]
    assert more in [[],['--dry-run']]
    b=int(b)
    env=configure()
    mode='service'
    opts=args(b,model,clips,state,port,bool(more))
    a=serve.parse(opts)
    print('Selected flat'+str(b),'v11',mode,env,flush=True)
    runtime=serve.runtime
    @contextmanager
    def active(files,asr,anchor=None):
        with runtime(files,asr,anchor) as path:
            import prefill_opt
            prefill_opt.arm(env['WHISPER_PREFILL'])
            if anchor:
                (anchor.parent/'service5.json').write_text(json.dumps(dict(mode=mode,width=b,warm=PLAN[b],env=env,
                    cmd_sha256=serve.digest(a.cmd),variant='v11',encoder=a.enc,argv=opts),indent=2))
            yield path
    if mode=='service':
        old=serve.Controller.run
        def checked(ctrl,eng,warm,info):
            assert eng._encoder_opt.cfg['stage']=='flat' and eng._encoder_opt.cfg['layout']=='BSH'
            if env['WHISPER_PREFILL']!='off':assert eng.host['prefill_opt']['name']==env['WHISPER_PREFILL']
            info.update(service5=env,encoder_stage='flat')
            return old(ctrl,eng,warm,info)
        serve.Controller.run=checked
        serve.runtime=active
        sys.argv=['serve.py',*opts]
        return serve.main()
