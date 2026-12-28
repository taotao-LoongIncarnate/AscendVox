"""R39 fixed-format calibration. No pickle, decoded tokens, requests, IDs, labels or addresses."""
from contextlib import contextmanager
from dataclasses import dataclass
import json, os, re, struct, sys
from pathlib import Path
from lock39 import (check, sha, file_sha, canonical, write_new, MODEL, P34, WIDTHS, CROSS, FC1, DIRECTIONS)

GAIN = '2f6923d7940db9dc3dbb1c46a10f16167f74daf030886401eb7e166a47c71fdb'
LIBS = {'sa.so':'f4e4f1efa517f745adf673c79f82fe2192ca2910d6c94db7f2319e081ed879bc',
        'libsmallln.so':'10fa6d3c22497ef355f35d19f36240517f65e1fba6c6e2ef30e8a4fa71da9f0b'}
HOST = dict(card='910B2', device='npu', name='Ascend910B2', python='3.11.14',
            platform='Linux-5.15.0-25-generic-aarch64-with-glibc2.35',
            torch='2.9.0+cpu', torch_npu='2.9.0', transformers='4.57.6', total_bytes=65452113920)
ENC = dict(stage='flat',attn='fusion',qkv=False,conv='native',norm='addln',layout='BSH',
           graph=False,graph_limit=8)
ENV = dict(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='4',
    TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
    WHISPER_BLOCK='1', ENC200_TILE='10', INT10_OPS='fc1', INT10_FIRST='1', INT10_END='31',
    INT10_ALPHA='.5', INT10_HEAD='1.08', LOOP17='none', MASS8='fa_batch_900', PRE200_TILE='0',
    BUCKET8='compact', BUCKET8_DMA='1', GMM18='1', FRONT18='1', HOST18='proc',
    R19_OP='ifa', R19_KV='int8', FUSE7='pair', COMPACT_LAYER='0', SINGLE8='1', PREF8='off',
    ACTIVE23='oldx4', COMBO_MODE='early15', ENC_GRAPH='0', ENC_GRAPH_LIMIT='8',
    W5_JOIN='off', W4_ATTENTION='fia', W4_LN='1')
UNSET = ('F_ATTN','F_FFN','S_ATTN','S_FFN','PYTORCH_NPU_ALLOC_CONF','PYTHONOPTIMIZE',
         'ENC_ATTN','ENC_QKV','ENC_NORM','ENC_LAYOUT','ENC_CONV','WHISPER_PREFILL')
EXTRA = ('bucket8.so','libascendcl.so','libruntime.so','libtorch_npu.so','libascend_hal.so')
VERSIONS = ('numpy','safetensors','tokenizers')
MIN_FREE = 47972352000  # archived maximum reserved during warm-up. Necessary screen, never an OOM guarantee.
MAGIC = b'W39CAL1\n'
F, G = 30 * 1280 * 2, 1280 * 2
KEYS = tuple((1500,i,'fc1') for i in range(1,31))

def settings(env):
    check(__debug__ and sys.byteorder == 'little', 'need assertions and little endian')
    for k,v in ENV.items():
        check(env.get(k) == v, 'incompatible setting ' + k)
    for k in UNSET:
        check(k not in env, 'unexpected override ' + k)
    for k,v in dict(ENC_STAGE='flat',FRONT17_DEPTH='2',FRONT17_SYNC='0').items():
        check(env.get(k,v) == v, 'unexpected setting ' + k)
    check(env.get('FRONT17_MODE','auto') in ('auto','stream'), 'unsupported front end')

def validate_host(host):
    check(canonical({k:host.get(k) for k in HOST}) == canonical(HOST), 'host, runtime or device differs')

def extra_tag(libs, versions):
    check(set(libs) == set(EXTRA) and all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x)
          for x in libs.values()), 'incomplete binary fingerprint')
    check(set(versions) == set(VERSIONS) and all(type(x) is str and re.fullmatch('[a-zA-Z0-9+_.-]{1,60}',x)
          for x in versions.values()), 'incomplete version fingerprint')
    return dict(libs=libs, packages=versions)

def mapped():
    """Map only required SONAMEs to their loaded real files. Never archive paths or process maps."""
    found = {k:set() for k in EXTRA[1:]}
    with open('/proc/self/maps', encoding='utf8') as src:
        for line in src:
            value = line.split(maxsplit=5)
            if len(value) < 6:
                continue
            name = value[5].strip()
            for key in found:
                if re.fullmatch(re.escape(key)+r'(?:\.[0-9]+)*', Path(name).name):
                    found[key].add(Path(name).resolve(strict=True))
    check(all(len(v)==1 for v in found.values()), 'runtime library missing or ambiguous '+
          str([k for k,v in found.items() if len(v)!=1]))
    return {k:file_sha(next(iter(v))) for k,v in found.items()}

def fingerprint(directory):
    from importlib.metadata import version
    directory = Path(directory)
    for k, expected in LIBS.items():
        check(file_sha(directory/k) == expected, 'wrong compiled library ' + k)
    return extra_tag({'bucket8.so': file_sha(directory/'bucket8.so'), **mapped()},
                     {k:version(k) for k in VERSIONS})

def header(extra):
    check(type(extra) is dict and set(extra)=={'libs','packages'}, 'extra fields')
    return canonical(dict(version=1, source=P34, model=MODEL, fc1=FC1, gain=GAIN, directions=DIRECTIONS,
        widths=WIDTHS, cross=CROSS, batch=200, tile=10, singleton=1500, dtype='<f2',
        lens=[1500,900], layers=[1,31], alpha=.5, headroom=1.08, cadence=4,
        policy='early15/oldx4/ifa/int8', env=ENV, host=HOST, fixed=LIBS,
        extra=extra_tag(extra['libs'],extra['packages'])))

def vectors(fc1, gain):
    for raw, size, expected, name in ((fc1,F,FC1,'FC1'),(gain,G,GAIN,'KV')):
        check(type(raw) is bytes and len(raw)==size and sha(raw)==expected, 'wrong '+name+' calibration')
        # Nonnegative, finite half precision. A gain must also be nonzero.
        check(all(bits < 0x7c00 and (name=='FC1' or bits>0)
                  for bits, in struct.iter_unpack('<H',raw)), 'invalid '+name+' values')

@dataclass(frozen=True)
class Calibration:
    fc1: bytes
    gain: bytes
    extra: dict

    def pack(self):
        vectors(self.fc1, self.gain)
        data = header(self.extra)
        return MAGIC + struct.pack('<I',len(data)) + data + self.fc1 + self.gain

    def save(self, path):
        blob = self.pack()
        write_new(Path(path), blob)
        return sha(blob)

def read(path, expected):
    path = Path(path)
    check(path.is_file() and 12+F+G < path.stat().st_size <= 12+8192+F+G, 'invalid capsule size')
    blob = path.read_bytes()
    check(sha(blob)==expected and blob.startswith(MAGIC), 'untrusted calibration file')
    n, = struct.unpack('<I',blob[8:12])
    check(len(blob)==12+n+F+G, 'bad layout')
    metadata = json.loads(blob[12:12+n])
    check(type(metadata) is dict and 'extra' in metadata, 'capsule metadata')
    result = Calibration(blob[-F-G:-G],blob[-G:],metadata['extra'])
    check(result.pack()==blob, 'noncanonical or incompatible calibration')
    return result

def to_bytes(x, torch):
    check(tuple(x.shape)==(1280,) and x.dtype==torch.float16, 'calibration vector layout')
    return x.detach().cpu().contiguous().numpy().tobytes()

def channel_bytes(q):
    check(q.calibrating and set(q.amax)==set(KEYS), 'missing or additional encoder vectors')
    return b''.join(to_bytes(q.amax[key],q.t) for key in KEYS)

def fc1_check(q):
    check(not q.calibrating and not q.amax and set(q.bank)==set(KEYS)
          and (tuple(q.ops),q.first,q.end,q.alpha,q.headroom)==(('fc1',),1,31,.5,1.08)
          and q.stats['banks']=={'1500':dict(calibration_sha256=FC1,parameters=196608000)}, 'invalid FC1 bank')

@contextmanager
def capture(enc):
    """Producer only, one private process. Snapshot maxima before upstream clears the table."""
    data = []
    old = enc.StaticEncoder10.freeze
    def freeze(q):
        check(not data, 'repeated calibration')
        raw = channel_bytes(q)
        check(sha(raw)==FC1, 'development FC1 did not match')
        result = old(q)
        fc1_check(q)
        data.append(raw)
        return result
    enc.StaticEncoder10.freeze = freeze
    try:
        yield data
    finally:
        enc.StaticEncoder10.freeze = old

def restore_fc1(engine, enc, cal):
    """Invoke unmodified StaticEncoder10.freeze with the exact input bytes."""
    cal.pack()
    opt,t = engine._encoder_opt, engine.torch
    check(getattr(opt,'quant10',None) is None, 'existing quantizer')
    q = enc.StaticEncoder10(opt)
    x = t.frombuffer(bytearray(cal.fc1),dtype=t.float16).reshape(30,1280)
    q.amax = dict(zip(KEYS,x.unbind(0),strict=True))
    check(channel_bytes(q)==cal.fc1, 'FC1 order')
    q.stats.update(calibration='R39 frozen channel maxima',shared_calibration_lengths=[1500,900])
    q.freeze()
    fc1_check(q)
    opt.quant10 = q
    engine.host['static10'] = engine.args.quantization10 = q.stats
    engine.sync()
    engine.acc.empty_cache()

@contextmanager
def inject_gain(e, pre, cal):
    """Only supply the original gain. _shared_prepare still checks it and builds all 60 banks."""
    cal.pack()
    check(not hasattr(e,'ref16') and not hasattr(e,'_full200'), 'existing cross calibration')
    sentinel = object()
    old = pre._shared_gain
    used = []
    def supply(t,hidden,mods):
        check(t is e.torch and hidden is sentinel and len(mods)==60 and not used,'bad shared gain use')
        used.append(True)
        return t.frombuffer(bytearray(cal.gain),dtype=t.float16)
    e.ref16 = sentinel
    pre._shared_gain = supply
    try:
        yield
        check(len(used)==1 and to_bytes(e._full200.shared10.gain,e.torch)==cal.gain, 'live KV gain')
    finally:
        pre._shared_gain = old
        # duplex.encode checks hasattr(ref16). Keep a marker, never the calibration examples.
        e.ref16 = None
