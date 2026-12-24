"""Fresh-build gate for the two dav-2201 MIX entries before loading the library."""
from pathlib import Path
import json,re,sys
from elfcheck import inspect,sha
def check(out):
    log=(out/'compile.log').read_text(errors='replace')
    if re.search(r'unknown\s+kernel\s*info',log,re.I):raise RuntimeError('unknown kernelInfo')
    so=(out/'lib778.so').read_bytes()
    e=inspect(so)
    wanted={f'd778{s}_mix_{unit}':'01000400040000000300040001000200'
            for s in 'TNKPLMSU' for unit in ('aic','aiv')}
    needed={'launch778'}|{'__device_stub__d778'+s for s in 'TNKPLMSU'}
    if e['metadata']!=wanted or not needed.issubset(e['exports']):
        raise RuntimeError(str((e['metadata'],e['exports'])))
    receipt=dict(library=sha(so),source=sha(Path(__file__).with_name('attn778.asc').read_bytes()),evidence=e)
    (out/'gate778.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':check(Path(sys.argv[1]))
