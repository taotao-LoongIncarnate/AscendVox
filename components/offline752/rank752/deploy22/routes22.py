"""Locked incremental decoder routes. All run on a single-device service."""
import hashlib,os,json,re
from dataclasses import dataclass
from pathlib import Path

MODEL='7d026e7088605bf2cfa35c8e00985ab4284f6a02ef29e80c2d2465556a6309f7'
MANIFEST='ec8731293c2eb6dc6520e3b48d0935c2574b7d5b51dc84a12f632205e9e4aa9f'
GAIN='261922c72702889a4a7ab23c721520cbfc809b008c982ac53337d5b27b71aadd'
BOOST='2f0a56dfbd7b3e46e518f559422e176c72d2736d740fa5e048df700de979b22a'
QPLAN='28f17bb8d241b4bd6158dfac1f37e67bb6c167d9305fa058eb300564a8247471'
QBANK='7e31300e81062fd784ea3dc7b87f428063b9e1ee3e610be3eb372debb33f1495'
WIDTHS=tuple(range(1,9))
EXTRA=(10,12,16)
QWIDE='92bc34d3f1e35a39c9e3432e470db850809bd4c4fe7b88b3a7a62873c15710cc'
ENC={320:'ed75809b5fea0587c19c2921a3007d25690f3cc9621c4aa74db43d4bd6650718',
     288:'54e33a11547407722999fb90cefe1cbfd2c63a5c93917d8a06cb3a3c76a086c7'}
SA={320:'bc3604fca03298464d667b3b311f6e528c2cdb670742a8014a0ef8e471826f0f',
    288:'8fbf20c9e75c5cbdd3e8ac6e4bb357861ac6473d4dc71f7b8f140cf50d21a89b'}
WRAPPER={320:'6b724b9da0b0a1128ab3aec85c7f1e9826fb4da4831ea780abfc5bad08d941ec',
         288:'871ec60b57304e2ece3318206ab3d414caddc36a3b19d9cd147fc6108c469430'}
WARM='e4300772239b4e33bb9ca1b2dff83c54b667fe288cc83c491fb630878c2a96cd'
POS='180d2c8db2efe54a7f3c6bfed5fd8167671158e2370341b70118c444b030382e'
CAL={320:'2836c21159397d47be027cd081866bdc19013296449b157215033eb7153ffaef',288:'3b6653b785cccfba2737b0ee1b09014d0be5c58da524e8660a1a7fa64d54cfcf'}
def jsha(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
FFMODES=('both','up','down','control')
LANGS=('en','pcm','ha','ig','yo')
def require(ok,msg):
    if not ok:raise ValueError(msg)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@dataclass(frozen=True)
class Route:
    engine:str
    ff:str
    q:str
    trial:bool=True
    skip:int=0
    qskip:tuple=()
    widths:tuple=WIDTHS
    encoder_width:int=4
    encoder_edge:int=4
    encoder_mode:int=1
    wide:bool=False
    @property
    def wide_service(self):return self.engine in ('wide22','c288')
    @property
    def frames(self):return 288 if self.engine=='c288' else 320
    @property
    def has_q(self):return self.wide_service or self.engine in ('q21','eq21')
    def __post_init__(self):
        require(self.has_q or self.engine in ('wc19','ff20'),'unknown service family')
        require(self.ff in FFMODES and 0<=self.skip<16,'invalid FF20 mode')
        require(self.q in ('all','control') and set(self.qskip)<=set(range(32)),'invalid Q21 mode')
        require(self.q=='control' or self.has_q,'Q21 requires q21 archive')
        if self.wide_service:
            require(self.trial and self.widths==WIDTHS+EXTRA and self.q=='all' and self.ff=='both'
                    and not self.skip and not self.qskip,'unexpected W22 routing')
        else:require(not self.wide and self.widths and set(self.widths)<=set(WIDTHS),'invalid projection widths')
        require(1<=self.encoder_width<=16 and 0<=self.encoder_edge<16 and self.encoder_mode in (0,1),'invalid EG21 route')
    @property
    def fflayers(self):
        return list(range(self.skip,32-self.skip)) if self.ff!='control' else []
    @property
    def qlayers(self):
        return [i for i in range(1,32) if i not in self.qskip] if self.q=='all' else []
    def env(self):
        env=dict(CUBE19_MASK='7',STATE19_DEFAULT='3',WIRE19='0',OV18_BODY='0',
            EG21_WIDTH=str(self.encoder_width),EG21_EDGE=str(self.encoder_edge),EG21_MODE=str(self.encoder_mode),
            FF20_MODE=self.ff,FF20_SKIP=str(self.skip),Q21_MODE=self.q,
            Q21_WIDTHS=','.join(map(str,self.widths)),Q21_SKIP=','.join(map(str,self.qskip)))
        if self.wide_service:env['WIDE22']=','.join(map(str,EXTRA))
        return env
    def headers(self):
        h={'X-Cube19':str(int(self.trial)),'X-State19':'3','X-Over18':'fast',
                'X-Fast9':'1','X-Quant11':'1','X-W10':'1'}
        if self.wide_service:h['X-Wide22']=str(int(self.wide))
        return h
    def row(self,r):
        require(r['state19']==3 and r['w10'] and r['over18']['mode']=='fast','incorrect routing')
        require(r['cube19'] is self.trial and r['mask19']==7,'incorrect graph or CUBE19 mask')
        active=r['rowsteps19'];steps=r['token_count']-r['accepted9']
        require(0<=active<=steps and r['steps10']==active,'invalid small-width steps')
        require(r['steps19']==(active if self.trial else 0),'incorrect candidate steps')
        if r['graph_width']<=8:require(active==steps,'incomplete small-width projection count')
        require(('eg21' in r)==(self.engine=='eq21'),'wrong encoder family')
        if self.engine=='eq21' and (r['graph_width']<self.encoder_width or not self.trial):
            require(r['eg21'] is False,'unexpected EG21 encoder on this batch')
        require(('wide22' in r)==self.wide_service,'wrong service family')
        detail={k:r[k] for k in ('state19','cube19','mask19','rowsteps19','steps19')}
        if self.wide_service:
            require(r['wide22'] is self.wide and 0<=r['steps22']<=steps-active and
                    (self.wide or not r['steps22']),'wrong wide replay count')
            detail.update(wide22=r['wide22'],steps22=r['steps22'])
        return detail
    def state(self,info):
        require(info['state']=='ready' and info['weights_sha256']==MODEL,'wrong service state or weights')
        require(info['batch_limit']==16 and info['compact8']['decoder_frames']==self.frames and
                info['visible'] and info['early'] and info['wait_ms']==0,'wrong serving shape')
        c=info['cube19']
        require(c['mask']==7 and c['matrices']==192 and c['captures']>=16,'incorrect CUBE19 capture')
        require(('ff20' in c)==(self.engine!='wc19') and ('q21' in c)==self.has_q and
                ('wide22' in c)==self.wide_service,
                'connected to a different service family')
        if self.engine!='wc19':
            f=c['ff20'];h=f['hashes']
            require(f['control']=='WC19b fp16' and f['variant']==self.ff and f['excluded_edges']==self.skip and
                    f['layer_indices']==self.fflayers,'FF20 route differs')
            require(h['gain19.npy']==GAIN and h['boost20.npy']==BOOST and
                    h['libcube19.so']==c['library'],'FF20 frozen parameters differ')
        if self.has_q:
            q=c['q21'];h=q['hashes']
            require(q['control']=='WC19b fp16' and q['mode']==self.q and q['layers']==self.qlayers and
                    q['widths']==list(self.widths) and len(q['replays'])==9,'Q21 route differs')
            require(h['q21.npy']==QPLAN and h['qbank21.py']==(QWIDE if self.wide_service else QBANK) and h['libcube19.so']==c['library'] and
                    h['libqnorm20.so']==c['ff20']['hashes']['libqnorm20.so'],'Q21 frozen parameters differ')
        if self.wide_service or self.engine=='q21':
            n=self.frames;z=info['compact8'];u=z['static11']
            require(info['card']=='910B2' and info['spec9']['k']==12 and info['spec9']['slots']==16 and
                    info['parity_count']==8 and info['period']==2 and z['encoder_frames']==n and
                    z['method']==f'fa_batch_{n}' and info['encoder_sha256']==ENC[n] and
                    info['ascend_c']['sa.asc']==SA[n] and info['ascend_c']['sawrapper.py']==WRAPPER[n],
                    'encoder or prefix configuration differs')
            require(jsha(u['warm_ids'])==WARM and u['ops']==['fc1'] and u['layers']==list(range(1,31)) and
                    u['prefixes_s']==[1,2,3,4] and
                    u['policy']=='9c376f5ca3b7ac24034d3b1a73d1afc9ed93b45bb85db9eb01332b223389a82c'
                    and re.fullmatch('[0-9a-f]{64}',u['calibration_sha256']) and
                    CAL[n]==u['calibration_sha256'],'encoder calibration differs')
            if n==288:
                require(z['method22']==z['label8']=='cfd22x288' and z['stride'] is None and
                        z['positions']==[206,76,6] and jsha([z['positions22'],z['weights22']])==POS,'C288 weights differ')
            else:require(z['label8']=='dak320' and z['positions']==[220,59,41] and z['stride']==21,'320 frame policy')
            if self.wide_service:
                w=c['wide22']
                require(tuple(w['widths'])==EXTRA and all(w['captures'][b]>0 for b in EXTRA),'wide captures missing')
                require((w['self_attention'],w['cross_attention'])==
                        (('mode1','dk') if n==288 else ('backend.decode','ifa')),'attention kernel')
                if n==288:
                    require(w['sa_asc_sha256']==SA[n],'wrong C288 kernel')
                    for b in EXTRA:
                        for i in (0,15,31):
                            a=info['dkernel8']['checks'][f'b{b}_l{i}']
                            require(a['relative_rms']<.006 and a['max_abs']<.04,'DK parity')
        down=info['compact8']['static11'].get('down21')
        require((down is not None)==(self.engine=='eq21'),'incorrect encoder adaptation')
        if down is not None:
            require(down['layers']==list(range(self.encoder_edge,32-self.encoder_edge)) and
                    down['kernel']==self.encoder_mode and len(down['affine_digest'])==64,'EG21 setup mismatch')
            require(set(map(int,down['widths']))==set(range(self.encoder_width,17)),'EG21 width calibration')
        return c

PROFILES={
    'wide22':Route('wide22','both','all',wide=True,widths=WIDTHS+EXTRA),
    'c288':Route('c288','both','all',wide=True,widths=WIDTHS+EXTRA),
    'eq21':Route('eq21','both','all'),
    'q21':Route('q21','both','all'),
    'q21up':Route('q21','up','all'),
    'q21down':Route('q21','down','all'),
    'q21only':Route('q21','control','all'),
    'ff20':Route('ff20','both','control'),
    'ff20up':Route('ff20','up','control'),
    'ff20down':Route('ff20','down','control'),
    'wc19':Route('wc19','control','control'),
}
def choose(key,control=False,from_env=False):
    import dataclasses
    r=PROFILES[key]
    if from_env:
        def ints(s):return tuple(sorted({int(k) for k in s.split(',') if k.strip()}))
        updates=dict(ff=os.environ['FF20_MODE'],skip=int(os.environ['FF20_SKIP']))
        if r.has_q:updates.update(q=os.environ['Q21_MODE'],
            qskip=ints(os.environ['Q21_SKIP']),widths=ints(os.environ['Q21_WIDTHS']))
        if r.engine=='eq21':updates.update(encoder_width=int(os.getenv('EG21_WIDTH','4')),
            encoder_edge=int(os.getenv('EG21_EDGE','4')),encoder_mode=int(os.getenv('EG21_MODE','1')))
        r=dataclasses.replace(r,**updates)
    if r.wide_service:return dataclasses.replace(r,wide=not control)
    return dataclasses.replace(r,trial=not control)
