"""One run, single Ascend 910B2. Protocol parameters are explicit in the summary."""
from pathlib import Path
import argparse,os,sys,runpy,hashlib,json,re
HOME=Path(__file__).resolve().parent
def init(v):
    base=Path(os.environ.get('BENCH_ROOT','./bench')).resolve()
    work=HOME/'engine'
    sys.path.insert(0,str(work/'b2_serve'))
    import serve
    out=HOME/'measure'/v.name
    assert not out.exists() and not out.with_suffix('.decoder.json').exists()
    cmd=work/'b2_round2/r2/flat40.cmd'
    a=serve.parse(['--engine-root',str(work),'--cmd',str(cmd),'--model-dir',str(base/'naijavox'),
        '--manifest',str(base/'public1000/manifest.jsonl'),'--run-dir',str(out),'--extra-version','v11','--max-shapes','4'])
    assert hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()=='ec8731293c2eb6dc6520e3b48d0935c2574b7d5b51dc84a12f632205e9e4aa9f'
    files,asr=serve.sources(a)
    argv=serve.arguments(a)
    argv[argv.index('--out')+1]=str(out)
    assert v.mode=='serial' and v.count==1000
    assert v.ln and v.attn=='fia' and v.prefill=='alias' and v.join=='off' and not v.graph and not v.probe
    for k in ('--batch-size','--concurrency'):argv[argv.index(k)+1]='200'
    cut=argv.index('--buckets')+1
    argv[cut:cut]=['80','64','50','40']
    if v.mode=='overlap':argv[argv.index('--concurrency')+1]='80'
    argv.extend(['--warmup','200','--requests',str(v.count)])
    opts=dict(vars(v),engine_sha256=hashlib.sha256((work/'SHA256.txt').read_bytes()).hexdigest(),
              hashes={k.name:hashlib.sha256(k.read_bytes()).hexdigest() for k in sorted(HOME.glob('*.py'))})
    out.with_suffix('.options.json').write_text(json.dumps(opts,indent=2))
    os.environ.update(ENC_GRAPH='1' if v.graph else '0',ENC_GRAPH_LIMIT='8',
                      W5_JOIN=v.join,W4_ATTENTION=v.attn,W4_LN='1' if v.ln else '0')
    with serve.runtime(files,asr,HOME/'runtime'/v.name):
        import duplex
        profile=None
        if v.probe:
            from component import profile
        if v.prefill!='off':
            import prefill_opt,pipeline8
            pipeline8.arm(prefill_opt)
            prefill_opt.arm(v.prefill)
        import bucket8
        assert os.getenv('BUCKET8') in ('compact','move','tail')
        assert os.getenv('SINGLE8')=='1' and os.getenv('PREF8','off')=='off'
        bucket8.arm(argv)
        duplex.install(v.mode,'lang',profile)
        sys.argv=['kern.py',*argv]
        runpy.run_path('kern.py',run_name='__main__')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--mode',choices=['serial','overlap'],default='serial')
    p.add_argument('--attn',choices=['fa','fia','pfa'],default='fa')
    p.add_argument('--prefill',choices=['off','alias','packed'],default='off')
    p.add_argument('--graph',action='store_true')
    p.add_argument('--probe',action='store_true')
    p.add_argument('--ln',action='store_true')
    p.add_argument('--join',choices=['off','watch','fused'],default='off')
    p.add_argument('--count',type=int,default=1000)
    v=p.parse_args()
    assert re.fullmatch('[a-z0-9_]{1,30}',v.name) and 40<=v.count<=1000 and not v.count%40
    init(v)
