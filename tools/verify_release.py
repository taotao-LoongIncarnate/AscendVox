#!/usr/bin/env python3
"""Offline verification using Python 3.10+ and the standard library, without extraction."""
import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

def require(test, message):
    if not test:
        raise ValueError(message)

def sha(f):
    h=hashlib.sha256()
    while True:
        chunk=f.read(2**20)
        if not chunk: return h.hexdigest()
        h.update(chunk)

def pin(p):
    with p.open('rb') as f:
        return sha(f)

def check_name(name):
    p=PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in name
            and str(p)==name and name not in ('','.','..'), 'unsafe path '+name)

def files(archive):
    result={}
    for m in archive:
        check_name(m.name)
        require(m.isfile() and m.name not in result,'invalid or duplicate member '+m.name)
        result[m.name]=m
    return result

def image(root,deep):
    data=json.loads((root/'image.json').read_bytes())
    name=data['archive']
    require(name=='ascendvox-arm64.tar','unexpected image name')
    bundle=root/name
    app=root/'app.tgz'
    require(bundle.stat().st_size==data['bytes'],'truncated image')
    require(pin(app)==data['app_sha256']==(root/'app.sha256').read_text('ascii').split()[0],'wrong app')
    require(pin(bundle)==data['archive_sha256'],'image file digest mismatch')
    print('Archive file verified',flush=True)
    expected={}
    with tarfile.open(app,'r:gz') as a:
        for k,m in files(a).items():
            require(not k.lower().endswith(('.safetensors','.wav','.pcm','.dpapi','.pem','.ckpt','.pt')), 'unexpected material '+k)
            expected[k]=(sha(a.extractfile(m)),m.mode)
        listing=a.extractfile('SHA256SUMS').read().decode('ascii').splitlines()
        entries={}
        for line in listing:
            key,rel=line.split('  ',1)
            require(rel not in entries and expected[rel][0]==key, 'app file mismatch '+rel)
            entries[rel]=key
        require(set(expected)==set(entries)|{'SHA256SUMS'},'missing inventory')
    with tarfile.open(bundle,'r:') as archive:
        table=files(archive)
        checked={'manifest.json','index.json','oci-layout'}
        def doc(k):
            require(table[k].size<2**20,'unexpected JSON length')
            return json.load(archive.extractfile(k))
        def blob(d):
            full=d['digest']
            require(re.fullmatch('sha256:[a-f0-9]{64}',full),'invalid digest')
            key='blobs/sha256/'+full[7:]
            require(table[key].size==d['size'] and full[7:]==sha(archive.extractfile(key)), 'wrong blob '+key)
            checked.add(key)
            return key
        require(doc('oci-layout')['imageLayoutVersion']=='1.0.0','bad OCI layout')
        [ref]=doc('index.json')['manifests']
        [legacy]=doc('manifest.json')
        image=doc(blob(ref))
        config_key=blob(image['config'])
        config=doc(config_key)
        require(config['os']=='linux' and config['architecture']=='arm64' and
                config['config']['Entrypoint']==['/opt/whisper/bin/whisper-entry'],'architecture/entrypoint')
        require(data['manifest']==ref['digest'] and data['config']==image['config']['digest'] and
                data['tag']=='ascendvox:arm64','image identity')
        require(data['app_sha256']==config['config']['Labels']['io.whisper.app.sha256'],'app identity')
        require(len(image['layers'])==len(config['rootfs']['diff_ids'])==8,'layer count')
        require(sum(not s.get('empty_layer',False) for s in config['history'])==8,'history size')
        paths=[]
        for i,(layer,diff) in enumerate(zip(image['layers'],config['rootfs']['diff_ids'])):
            item=blob(layer)
            if deep or i==7:
                with gzip.GzipFile(fileobj=archive.extractfile(item)) as f:
                    require('sha256:'+sha(f)==diff,'decompressed layer mismatch')
            paths.append(item)
            print('Layer',i+1,'OK',flush=True)
        require(checked==table.keys(),'unexpected image content')
        require(legacy==dict(Config=config_key,Layers=paths,RepoTags=[data['tag']]),'Docker and OCI details differ')
        actual={}
        with tarfile.open(fileobj=archive.extractfile(paths[-1]),mode='r:gz')as layer:
            for k,m in files(layer).items():
                if k=='opt/whisper/bin/whisper-entry':
                    require(m.mode==0o755,'entry permissions')
                elif k=='opt/whisper/app.sha256':
                    require(layer.extractfile(m).read().decode().split()[0]==data['app_sha256'],'app pin')
                else:
                    require(k.startswith('opt/whisper/app/'),'unexpected runtime path')
                    actual[k[16:]]=(sha(layer.extractfile(m)),m.mode)
        require(expected==actual,'app source/permissions differ in container')
    sh=(root/'deploy.sh').read_text('utf-8')
    require(data['config'][7:] in sh and data['archive_sha256'] in sh and '__SHORT_ID__' not in sh,'deployment digest')
    return dict(ok=True,files=len(expected),image=data['config'],application=data['app_sha256'],
                deep=deep,architecture=data['architecture'],layers=len(paths))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--deep',action='store_true',help='also decompress and verify all layer diff IDs')
    opts=p.parse_args()
    print(json.dumps(image(opts.directory,opts.deep)))
