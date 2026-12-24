"""Offline, per-release CANN build. Called after input verification, never at inference time."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,os,subprocess,time
from threading import Event

def read(k):
    try:return Path(k).read_text().strip()
    except OSError:return ''
def integer(x):
    return int(x) if x.isdecimal()else None

def resources():
    cpu=len(os.sched_getaffinity(0))if hasattr(os,'sched_getaffinity')else os.cpu_count()or 1
    quota=read('/sys/fs/cgroup/cpu.max').split()
    if len(quota)!=2:quota=[read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'),read('/sys/fs/cgroup/cpu/cpu.cfs_period_us')]
    if all(integer(f)for f in quota):cpu=min(cpu,max(1,int(quota[0])//int(quota[1])))
    free=[int(z.split()[1])*1024 for z in read('/proc/meminfo').splitlines()if z.startswith('MemAvailable:')]
    for root,maxfile,curfile in (('/sys/fs/cgroup/','memory.max','memory.current'),
            ('/sys/fs/cgroup/memory/','memory.limit_in_bytes','memory.usage_in_bytes')):
        limit=integer(read(root+maxfile));used=integer(read(root+curfile))
        if limit and used is not None:free.append(max(0,limit-used))
    chosen=min(cpu,6,max(1,min(free)//(2*1024**3))if free else 2)
    wanted=int(os.environ.get('ASR_BUILD_JOBS',chosen))
    if wanted<1:raise ValueError('ASR_BUILD_JOBS must be positive')
    return dict(jobs=min(max(1,cpu),wanted),cpu=cpu,memory_headroom_bytes=min(free)if free else None)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb')as src:
        for buf in iter(lambda:src.read(2**20),b''):h.update(buf)
    return h.hexdigest()

def build():
    clock=time.monotonic_ns
    start=clock()
    root=Path(__file__).resolve().parent
    if Path.cwd().resolve()!=root:raise RuntimeError('invoke through prepare.sh')
    jobs=json.loads((root/'compile471.json').read_bytes())
    info=resources()
    run=root/'result'/'tasks'
    run.mkdir()
    cancelled=Event()
    def worker(pair):
        key,commands=pair
        if not key.isalnum():raise ValueError(key)
        if cancelled.is_set():return key,dict(skipped=True)
        scratch=(root/'build'/('temp'+key))
        scratch.mkdir()
        env=os.environ.copy()
        env.update(TMPDIR=str(scratch),TEMP=str(scratch),TMP=str(scratch))
        log=run/(key+'.log')
        with log.open('xb') as f:
            begin=clock()
            rc=subprocess.run(['bash','-e','-o','pipefail','-c',commands],env=env,
                              stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
            end=clock()
        if rc:cancelled.set()
        print(key,rc,round((end-begin)*1e-9,3),flush=True)
        return key,dict(rc=rc,start_ns=begin-start,stop_ns=end-start,wall_s=(end-begin)*1e-9)
    # Each task runs the original compile command in the same relative source tree.
    with ThreadPoolExecutor(max_workers=info['jobs'])as pool:
        info['tasks']=dict(pool.map(worker,jobs.items()))
    info['wall_s']=(clock()-start)*1e-9
    info['ok']=all(v.get('rc')==0 for v in info['tasks'].values())
    info['libraries']={str(p.relative_to(root)):digest(p)for p in sorted(root.rglob('*.so'))
                       if run not in p.parents and p.is_file()and not any(v.startswith('temp')for v in p.relative_to(root).parts[:-1])}
    (root/'result/compile471.json').write_text(json.dumps(info,indent=1)+'\n')
    if not info['ok']:raise RuntimeError('compiler failed, see result/tasks logs')
if __name__=='__main__':build()
