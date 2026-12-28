"""Create a Docker-loadable OCI image and application from verified sources."""
from __future__ import annotations
import copy,gzip,hashlib,io,json,os,shutil,sys,tarfile
from pathlib import Path
from dependencies import h,hf,raw,add,safe,ROOT

APP=ROOT.parents[1]/"app"
TAG="ascendvox:registered-arm64"
ARCHIVE="ascendvox-arm64.tar"
META="application/vnd.oci.image."
CREATED='2026-12-24T07:30:00Z'
PIN="sha256:5f3e719edaf03382efb679a7917f921108ed8cf1f8cf749b9d2bd8823fa61e58"

def jsonfile(p):return json.loads(p.read_bytes())
def build_app(OUT, source_file):
    path=OUT/'runtime.tar.gz'
    contents=(OUT/'app.tgz').read_bytes()
    with tarfile.open(fileobj=io.BytesIO(contents)) as app, path.open('wb')as f,gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='')as gz,tarfile.open(mode='w|',fileobj=gz)as layer:
        names=set()
        for x in app:
            assert x.isfile() and x.name not in names
            names.add(x.name)
            b=app.extractfile(x).read()
            assert b==source_file(x.name).read_bytes()
            add(layer,'opt/whisper/app/'+safe(x.name),b, x.mode)
        entry=(ROOT/'entrypoint.sh').read_bytes().replace(b'\r\n',b'\n')
        add(layer,'opt/whisper/bin/whisper-entry',entry,0o755)
        add(layer,'opt/whisper/app.sha256',(h(contents)+'  app.tgz\n').encode())
    with gzip.open(path)as f:diff=hashlib.file_digest(f,"sha256").hexdigest()
    return path,dict(sha256=hf(path),diff_id=diff,bytes=path.stat().st_size,files=len(names),
                     entrypoint_sha256=h(entry))
def build(dst, OUT, cache, source_file):
    dst.mkdir(mode=0o755,parents=True,exist_ok=True)
    base=jsonfile(ROOT/'cann-arm64.json')
    assert base['ref']==PIN
    manifest=base['image']
    original=cache/manifest['config']['digest'][7:]
    assert hf(original)==original.name
    config=jsonfile(original)
    assert config['os']=='linux' and config['architecture']=='arm64'
    app_path,app=build_app(OUT, source_file)
    deps=jsonfile(OUT/'deps-audit.json')
    desc=[]
    blobs={}
    def include(payload,media,key=None):
        blob=payload
        if type(blob)is bytes:
            size=len(blob)
            pin=h(blob)
        else:
            size=blob.stat().st_size
            pin=key
            assert pin and len(pin)==64
        d="sha256:"+pin
        blobs["blobs/sha256/"+pin]=blob
        return dict(mediaType=META+media,digest=d,size=size)
    for d in manifest['layers']:
        src=cache/d["digest"][7:]
        assert src.stat().st_size==d['size'] and hf(src)==src.name
        desc.append(include(src,"layer.v1.tar+gzip",src.name))
    for path,proof,msg in [
            (OUT/'dependencies.tar.gz',deps,'Install 38 pinned CPython 3.11 dependencies'),
            (app_path,app,'Copy verified AscendVox runtime and entry point')]:
        assert path.stat().st_size==proof['bytes'] and hf(path)==proof['sha256']
        desc.append(include(path,'layer.v1.tar+gzip',proof['sha256']))
        config['history'].append(dict(created=CREATED,created_by=msg))
        config['rootfs']['diff_ids'].append('sha256:'+proof["diff_id"])
    config['created']=CREATED
    env=config['config']['Env']
    for i,line in enumerate(env):
        if line.startswith('PATH='):env[i]=line.replace('PATH=', 'PATH=/opt/whisper/bin:',1)
        if line.startswith('PYTHONPATH='):env[i]=line.replace('PYTHONPATH=','PYTHONPATH=/opt/whisper/app:/opt/whisper/site:',1)
    apppin=hf(OUT/"app.tgz")
    env.extend(['LANG=C.UTF-8','PYTHONUTF8=1','PYTHONNOUSERSITE=1','PYTHONDONTWRITEBYTECODE=1',
                'TRANSFORMERS_OFFLINE=1','HF_HUB_OFFLINE=1','HF_HUB_DISABLE_TELEMETRY=1','WHISPER_REGISTRY=/state/models',
                'WHISPER_INVENTORY='+hf(APP/'SHA256SUMS')])
    config['config'].update(Entrypoint=['/opt/whisper/bin/whisper-entry'],Cmd=['--help'],
                            WorkingDir='/opt/whisper/app',StopSignal="SIGTERM",
                            Labels={'org.opencontainers.image.title':'AscendVox for Whisper on Ascend 910B3',
                                    'org.opencontainers.image.base.name':'swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:'+base['tag'],
                                    'org.opencontainers.image.base.digest':PIN,
                                    'io.whisper.app.sha256':apppin})
    cfg=include(raw(config),'config.v1+json')
    manifest=dict(schemaVersion=2,mediaType=META+'manifest.v1+json',config=cfg,layers=desc)
    packed=include(raw(manifest),'manifest.v1+json')
    packed.update(platform=dict(architecture='arm64',os='linux'),
                  annotations={"org.opencontainers.image.ref.name":TAG,"io.containerd.image.name":"docker.io/library/"+TAG})
    idx=dict(schemaVersion=2,mediaType=META+'index.v1+json',manifests=[packed])
    legacy=[dict(Config="blobs/sha256/"+cfg['digest'][7:],RepoTags=[TAG],
                Layers=["blobs/sha256/"+d['digest'][7:] for d in desc])]
    temp=dst/(ARCHIVE+'.partial')
    with tarfile.open(temp,'w',format=tarfile.PAX_FORMAT)as t:
        add(t,'oci-layout',raw(dict(imageLayoutVersion='1.0.0')))
        add(t,'index.json',raw(idx))
        add(t,'manifest.json',raw(legacy))
        for name,value in blobs.items():
            if type(value)is bytes:
                add(t,name,value)
            else:
                x=tarfile.TarInfo(safe(name))
                x.size=value.stat().st_size
                x.mode=0o644
                with value.open('rb') as f:t.addfile(x,f)
    print("archive written",temp.stat().st_size,flush=True)
    digest=hf(temp)
    temp.replace(dst/ARCHIVE)
    info=dict(tag=TAG,config=cfg['digest'],manifest=packed['digest'],base=PIN,architecture="linux/arm64",
        gallery="swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:"+base['tag'],
        archive=ARCHIVE,archive_sha256=digest,bytes=(dst/ARCHIVE).stat().st_size,
        app_sha256=apppin,app_layer=app,requirements_layer=deps)
    (dst/'image.json').write_bytes(raw(info))
    host=(ROOT/'deploy-template.sh').read_text(encoding='utf8').replace('__IMAGE_ID__',cfg['digest'][7:]).replace('__SHORT_ID__',cfg['digest'][7:23]).replace('__TAR_SHA__',digest)
    (dst/'deploy.sh').write_bytes(host.encode())
    for name in ['requirements.lock','dependencies.json']:shutil.copyfile(OUT/name,dst/name)
    shutil.copyfile(OUT/'app.tgz',dst/'app.tgz')
    (dst/'app.sha256').write_bytes((apppin+'  app.tgz\n').encode())
    print(TAG,cfg['digest'],digest,flush=True)
