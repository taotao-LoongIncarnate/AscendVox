from pathlib import Path
import json
from elfcheck import inspect,sha
from kernel_layout import installed
r=Path('result')
t=(r/'compile692.log').read_text(errors='replace').lower().replace('kernel info','kernelinfo')
assert 'unknown kernelinfo'not in t
b=(r/'libff692.so').read_bytes()
e=inspect(b)
want={f'mlp692_mix_{k}':'01000400040000000300040001000200'for k in ('aic','aiv')}
want['ln692_words']='0100040003000000'
print(e['metadata'],flush=True)
assert e['metadata']==want and {'ln692_launch','mlp692_launch','__device_stub__mlp692','__device_stub__ln692_words'}<=set(e['exports'])
(r/'proof692.json').write_text(json.dumps(dict(library=sha(b),evidence=e,kernel_abi=installed(Path(__file__).resolve().parent)),indent=1)+'\n')
