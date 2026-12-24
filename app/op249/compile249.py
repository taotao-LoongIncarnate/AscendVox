"""Fresh directory, immutable plan supplied by caller, no CDLL or device import."""
import hashlib,json,os,sys,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
JOB='N249-A2-01'
def digest(x):return hashlib.sha256(x).hexdigest()
def dump(p,x):
    with p.open('xb') as f:f.write(x)
def binary(p):
    assert p.is_file() and not p.is_symlink() and p.stat().st_nlink==1
    return p.read_bytes()
def build(out,pin):
    if not __debug__:raise RuntimeError('assertions required')
    root=out/'build';root.mkdir()
    plan=binary(HERE/'plan.json');assert digest(plan)==pin
    p=json.loads(plan);assert p['job']==JOB
    dump(root/'plan.json',plan)
    for n,h in p['inputs'].items():
        assert Path(n).name==n
        x=binary(HERE/n);assert digest(x)==h
        dump(root/n,x)
    def run(args,name):
        with (root/name).open('xb') as f:
            return subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,cwd=root).returncode
    rc=run(['bisheng','--version'],'compiler.log')
    version=digest(binary(root/'compiler.log'))
    assert rc==0 and version==p['compiler_sha256'],('toolchain mismatch',version)
    src=root/p['source'];so=root/p['library'];assert not os.path.lexists(so)
    args=['bisheng',str(src),'--npu-arch='+p['arch'],'-O2','-fPIC','-shared','-o',str(so),
          '-L'+os.environ['ASCEND_HOME_PATH']+'/lib64','-lascendcl','-lruntime','-lstdc++']
    print(args,flush=True)
    rc=run(args,'build.log')
    r=dict(schema='asc-receipt-v1',job=JOB,arch=p['arch'],inputs=p['inputs'],plan_sha256=pin,
        compiler_sha256=version,build_log_sha256=digest(binary(root/'build.log')),
        library=p['library'],library_sha256=digest(binary(so)) if so.exists() else '0'*64,
        capture='complete-stdout+stderr',output_absent_before=True,rc=rc)
    payload=json.dumps(r,sort_keys=True,indent=2).encode()
    rh=digest(payload);print('receipt',rh,flush=True)
    dump(root/'receipt.json',payload)
    checker=HERE/'ascend_gate.pyz'
    assert digest(binary(checker))=='7da85374968cbb76a2499ef8bcd776f4aa54542a115cd6d1f024200810ea9a10'
    with (out/'gate.json').open('xb') as f:
        g=subprocess.run([sys.executable,'-I','-B',str(checker),str(root),'--job',JOB,
            '--plan-sha256',pin,'--receipt-sha256',rh],stdout=f)
    report=json.loads(binary(out/'gate.json'))
    assert g.returncode==rc==0 and report['status']=='PASS' and report['build_admitted'] and report['job']==JOB
    print('PASS static build only',flush=True)
if __name__=='__main__':build(Path(sys.argv[1]).resolve(),sys.argv[2])
