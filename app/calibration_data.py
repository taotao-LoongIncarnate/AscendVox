"""Prepare a label-free local short144 startup set from offline PCM16/WAV orders.

Never looks at reference transcripts. Repackages audio only, stripping arbitrary
WAV metadata. This set is tied to the locked NaijaVox short engine. Unlike
'select', it is not the registered model's activation/validation corpus.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import wave
from offline752 import ingest, header
from model_shape import require, canonical, digest, emit
from live812.calibration812 import LANGS,load

def groups(paths):
    by_hash={}
    for path in paths:
        rows,tasks=ingest(path,LANGS)
        require(rows and len(tasks)==len(rows),'invalid order or unsupported language in '+str(path))
        for r,p in tasks:
            n,b=header(p, True)
            require(len(b)==2*n==2*r['samples'],'data changed')
            h=hashlib.sha256(b).hexdigest()
            if h in by_hash:
                require(by_hash[h][0]==r['language'],'same PCM with inconsistent language')
                continue
            if b==b[:2]*n:
                continue
            by_hash[h]=(r['language'],n,p)
    warm=[h for h,(lang,n,_) in by_hash.items()if 32000<=n<=64000][:16]
    long={l:[h for h,(lang,n,_) in by_hash.items() if lang==l and n>64000][:4]for l in LANGS}
    require(len(warm)==16,'need 16 distinct nonconstant 2–4 s recordings, got '+str(len(warm)))
    for l,h in long.items():
        require(len(h)==4,'need four >4 s recordings in '+l+', got '+str(len(h)))
    fc1=[long[l][i]for i in range(4) for l in LANGS]
    used=set(warm+fc1)
    pool=[h for h in by_hash if h not in used]
    # Prefer more short samples for parity, never duplicate or crop a clip.
    parity=sorted(pool,key=lambda h: not(32000<=by_hash[h][1]<=64000))[:8]
    require(len(parity)==8,'need eight more distinct recordings for the reference check')
    return [(role,h,*by_hash[h]) for role,seq in [('parity',parity),('warm',warm),('fc1',fc1)]for h in seq]


def main(argv):
    p=argparse.ArgumentParser(description=__doc__,prog='asr.py prepare-calibration',allow_abbrev=False)
    p.add_argument('--manifest',type=Path,action='append',required=True)
    p.add_argument('--run',type=Path,required=True)
    a=p.parse_args(argv)
    root=a.run.resolve()
    os.umask(0o077)
    require(not root.exists() and not root.is_relative_to(Path(__file__).resolve().parent),
            'select a new directory outside the installation')
    audio=groups([m.resolve(strict=True) for m in a.manifest])
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent,prefix='.local-calibration-') as temp:
        folder=Path(temp)/'set'
        folder.mkdir(mode=0o700)
        with (folder/'manifest.jsonl').open('xb') as out:
            for j,(role,h,lang,n,pth) in enumerate(audio):
                n2,b=header(pth,True)
                require(n2==n and hashlib.sha256(b).hexdigest()==h,'audio changed')
                wav=folder/f'{role}-{j:02d}.wav'
                with wave.open(str(wav),'wb')as w:
                    w.setnchannels(1)
                    w.setframerate(16000)
                    w.setsampwidth(2)
                    w.writeframes(b)
                out.write(canonical(dict(audio=wav.name,sha256=digest(wav),language=lang,role=role))+b'\n')
        proof=load(folder/'manifest.jsonl')
        report=dict(sha256=proof.digest,roles=dict(Counter(r[0]for r in audio)),
                    calibration=str(root),format='PCM16 mono 16000Hz WAV')
        emit(folder/'calibration_data.json',report)
        folder.rename(root)
    print(json.dumps(report,ensure_ascii=False))
    return 0
