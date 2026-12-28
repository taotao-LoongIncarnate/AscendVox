"""Pinned 910B2 source archives and numerical artifacts, no device imports."""
from pathlib import Path,PurePosixPath
import ast,hashlib,io,json,tarfile
from routes22 import require,MODEL,GAIN,BOOST,QPLAN,QBANK,QWIDE,ENC,SA,WRAPPER,POS,jsha
from selection import OFFLINE

D=Path(__file__).resolve().parent
ROOT=Path('./bench')
SERVICES={
   'wide22':('wide22/wide22320.tgz','4f1f0f3befb5765ffb2a7d795c96ca5385934cf6b6fea797d01935e580368720'),
   'c288':('bench22/cfd22x288.tgz','9f31af67e4c75f723bf83319c931ccf2932816c1c23f35fa52e0c69d9b19106e'),
   'wc19':('online19/wc19b320.tgz','28af22b7e804789abe67e71a11a65ff87d5f6a8d61cde856a4519ecaece57ef9'),
   'ff20':('deploy21/ff20320clean.tgz','bd7958220af5eca795341938cfdde9f4260da9fddd5308f21b66843690243863'),
   'q21':('cube21/q21320.tgz','0ae4c4bb08ec7fd03a50067444cc8fbecaea87469a4ccba462bf3fb7b8613e57'),
   'eq21':('kernel21/eq21320.tgz','5a98de06d65751ea5f4af9a7a8ce7386e80ce5f74333d8054cf2cf9f3bc118ec'),
}
RANKS={
    'rank19':('rank19/rank19.tgz','7fa8d4e0accf185ac633c9f5fa71133574077b16a3ef55305e29e6ee4e76ab31',
              'd6bd9564f22eddd6bc510a81f84f2c5fbbc0b1c335f69a646afe716804dce3a1',[0,1,2,3,5,9,11,31]),
}
RANKS.update({
    'egw22':('rank22/egw22.tgz','7073bf9f7828a473f44cc2576c6070a7117dbbaeaec0706b8caa187422bca9a7',*RANKS['rank19'][2:]),
    'hegw22':('rank22/hegw22.tgz','7e77ab6b1161cb6a98b3f5ad9b1c47de6550eff1aeb6fe2ce18e475ca11a5d32',*RANKS['rank19'][2:]),
    'egm12f21':('rank21/egm12f21.tgz','de04cff5ba933c02b2bc92eaa22f6c06615de347fd47e3a756b3e731d411529a',
        '2a8d546df50552c755241f1da92a760c9ea815e9a19a71bde338ab6ecad7d76d',[0,1,2,3,5,8,9,11,14,15,18,31]),
    'hrank19':('rank19/hrank19.tgz','21ff3117c734d4d2bf1d1505d005e452c7a04b42aed9b21677324835ace64b0c',*RANKS['rank19'][2:]),
    'eg8f21':('kernel21/eg8f21.tgz','706d05174283f31729cd1702b3d039d8f1fe4a089a728674235ba9167ddc8d9a',*RANKS['rank19'][2:]),
    'heg8f21':('kernel21/heg8f21.tgz','38c3d4e60b815755aaa58c04454b2241f30fa94868561b6a9e6266671d2cd08a',*RANKS['rank19'][2:]),
})
RANKS['hegm12f21']=('rank21/hegm12f21.tgz','a13e56a97637acfefa5f905067aa75cd6e7a03a7a7abbf7d0cf5f0a261e0b669',
                   *RANKS['egm12f21'][2:])
HELD_SHA='70a33a6848849175b5f7137e2f779040b618477de7502c9e4900371a85460f0d'
FC1_SHA='8a5d26502115e59dbb640b897882bc7f70dec37437f821766aa7a32ac758a10b'
EG_SHA='3731daf8d08330946d07e20961e4568f1db8c7d1f05d62fcb9fa6e36112ef0cd'
REPLAYS=RANKS
ARCHIVES={**SERVICES,**REPLAYS}
def sha(blob):return hashlib.sha256(blob).hexdigest()
def raw(key):
    name,h=ARCHIVES[key][:2]
    blob=(D.parent/name).read_bytes()
    require(sha(blob)==h,'archive hash '+name)
    return blob
def npy(b,dtype,shape,h):
    require(sha(b)==h and b[:8]==b'\x93NUMPY\x01\x00','frozen parameter digest')
    end=10+int.from_bytes(b[8:10],'little')
    meta=ast.literal_eval(b[10:end].decode('ascii'))
    size=int(dtype[-1])
    for n in shape:size*=n
    require(meta==dict(descr=dtype,fortran_order=False,shape=shape) and len(b)==end+size,'frozen parameter shape')
def table(files,name,prefix=''):
    seen=set()
    for line in files[name].decode().splitlines():
        h,k=line.split(maxsplit=1);k=prefix+k
        require(k in files and k not in seen and h==sha(files[k]),'checksum '+k)
        seen.add(k)
    require(seen=={k for k in files if k.startswith(prefix) and k!=name},'incomplete checksum list '+name)
def service(key,f):
    v='engine/b2_round2/v11/'
    src=f[v+'extra.py']
    require(b"'X-Cube19'" in f['engine/b2_serve/local_http.py'] and b'graph19' in src and
            b'cube19_launch' in f['engine/b2_round2/start_910b2.sh'],'unexpected decoder')
    wide=key in ('wide22','c288')
    require((b'ff20.forward(' in src)==(key!='wc19') and
            (b'att21.follow(' in src)==(wide or key in ('q21','eq21')),'incorrect FF20/Q21')
    require((v+'eg21.asc' in f)==(key=='eq21'),'incorrect EG21')
    if key!='wc19':
        npy(f[v+'gain19.npy'],'<f2',(32,5120),GAIN)
        npy(f[v+'boost20.npy'],'<f4',(32,1280),BOOST)
    if wide or key in ('q21','eq21'):
        npy(f[v+'q21.npy'],'<f4',(31,2,1280),QPLAN)
        require(sha(f[v+'qbank21.py'])==(QWIDE if wide else QBANK),'QKV implementation')
    if wide or key=='q21':
        n=288 if key=='c288' else 320
        require(sha(f[v+'enc_opt.py'])==ENC[n] and sha(f[v+'sa.asc'])==SA[n] and
                sha(f[v+'sawrapper.py'])==WRAPPER[n],'unexpected encoder or attention')
        require(all((b'X-Wide22' in f[path])==wide for path in ('client8.py','engine/b2_serve/local_http.py')),
                'wide protocol missing')
        if key=='c288':
            import re
            code=f[v+'enc_opt.py'].decode()
            idx=ast.literal_eval(re.search(r'^\s*idx=(\[[^\]]*\])',code,re.M).group(1))
            w=ast.literal_eval(re.search(r'weights22=(\[[^\]]*\])',code).group(1))
            require(jsha([idx,w])==POS and b'xca288_launch' in f[v+'sa.asc'] and
                    b'pre16_launch' in f[v+'sa.asc'],'width-specific sequence and kernels')
def offline(key,f):
    _,_,plan,layers=REPLAYS[key]
    meta=json.loads(f['calibration19.json'])
    held=key.startswith('h')
    layer_key='ACTIVE' if held else 'LAYERS'
    spec={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(f['rank19.py']).body
          if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
          and node.targets[0].id in (layer_key,'MODEL')}
    require(meta['source']['weights']==MODEL==spec['MODEL'] and list(spec[layer_key])==layers==meta['layers'],'rank plan')
    require(f['directions19.sha256'].decode().strip()==plan==meta['directions'],'rank checksum')
    npy(f['directions19.npy'],'<f4',(len(layers),3,20,64,32),plan)
    script=f['run125.sh' if held else 'run100.sh']
    for value in (b'ENC125_TILE=25' if held else b'ENC200_TILE=10',b'INT10_OPS=fc1',b'MASS8=fa_batch_900',b'COMBO_MODE=early15'):
        require(value in script,'unexpected offline defaults')
    if held:
        proof=json.loads(f['held19.json'])
        require(proof['held_manifest']==HELD_SHA and proof['FC1']==FC1_SHA and
                not proof['fit_and_held_shared_ids'] and not proof['fit_and_held_shared_wav_sha'],'held calibration')
    fused=key.endswith(('eg8f21','egw22','egm12f21'))
    require((b'eg21_launch' in script)==fused,'offline encoder selection')
    if fused:
        require(b"['gain_reference']='FC1 original B10'" in f['duplex.py'],'gain calibration order')
    if key.endswith('egm12f21'):
        require(b'layers_by_cross=' in f['rank19.py'] and b'W_LONG21' in f['rank19.py'],'length-specific rank')
        if held:require(proof['EGdevelopment21']==RANKS['egm12f21'][1],'holdout source')
    if key.endswith('egw22'):
        require(b'EG22_PLAN' in script and b'frame_policy22' in f['duplex.py'],'encoder window selection')
def unpack(key,dest=None):
    f={};prefix=None
    with tarfile.open(fileobj=io.BytesIO(raw(key))) as ar:
        for m in ar:
            if m.isdir():continue
            head,sep,k=m.name.partition('/')
            prefix=prefix or head
            path=PurePosixPath(k)
            require(m.isfile() and head==prefix and sep and not path.is_absolute() and '..' not in path.parts and
                    str(path)==k and '\\' not in k and ':' not in k and k not in f,'archive path '+m.name)
            f[k]=ar.extractfile(m).read()
    table(f,'release.sha256')
    table(f,'engine/SHA256.txt','engine/')
    if key in SERVICES:service(key,f)
    else:offline(key,f)
    for k,v in f.items():
        if k.endswith('.py'):compile(v,k,'exec')
        if dest is not None:
            p=dest/k
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as dst:dst.write(v)
    return f
