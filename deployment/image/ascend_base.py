"""Anonymous release pull. Only requests SWR's public AscendHub CANN 8.5.1 ARM64 image."""
import urllib.request as u,urllib.error as err,urllib.parse,json,hashlib,time,ssl,sys,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=None
SWR="https://swr.cn-south-1.myhuaweicloud.com"
MT="application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"
REF="sha256:5f3e719edaf03382efb679a7917f921108ed8cf1f8cf749b9d2bd8823fa61e58"
BASE=SWR+'/v2/ascendhub/cann/'
class SafeHTTPS(u.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith('https://'): raise ValueError('HTTPS redirect required')
        new=super().redirect_request(req,fp,code,msg,headers,newurl)
        if new and new.host!=req.host: new.remove_header('Authorization')
        return new
OPENER=u.build_opener(SafeHTTPS)
def request(path,**opts):
    with OPENER.open(SWR+'/swr/auth/v2/registry/auth/?service=dockyard&scope=repository:ascendhub/cann:pull',timeout=40) as f:
        token=json.load(f)['token']
    return OPENER.open(u.Request(BASE+path,headers={"Authorization":"Bearer "+token,"Accept":MT,**opts}),timeout=150)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(desc):
    ref=desc['digest']
    wanted=ref[7:]
    assert len(wanted)==64 and not set(wanted)-set('0123456789abcdef')
    final=ROOT/wanted
    if final.exists() and sha(final)==wanted:return final
    tmp=final.with_suffix('.part')
    for attempt in range(7):
        pos=tmp.stat().st_size if tmp.exists() else 0
        last=pos
        try:
            if pos!=desc['size']:
                hdr={'Range':f'bytes={pos}-'} if pos else {}
                with request('blobs/'+ref,**hdr) as f:
                    if f.status==206:assert f.headers['Content-Range'].startswith(f'bytes {pos}-')
                    elif f.status==200:pos=0
                    else:raise ValueError('HTTP '+str(f.status))
                    with tmp.open('ab' if pos else 'wb') as dst:
                        while x:=f.read(4<<20):
                            dst.write(x)
                            pos+=len(x)
                            if pos-last>=256<<20:
                                print(wanted[:10],'MiB',pos>>20,flush=True)
                                last=pos
            if tmp.stat().st_size!=desc['size']:raise OSError("short transfer")
            if sha(tmp)!=wanted: raise ValueError("digest mismatch")
            tmp.replace(final)
            print(wanted[:10],desc['size'],'verified',flush=True)
            return final
        except (OSError,err.URLError) as e:
            print(wanted[:10],pos,'retry',type(e).__name__,getattr(e,'code',''),flush=True)
            time.sleep(3+attempt*3)
    raise RuntimeError("base layer download failed "+wanted[:10])

def download(cache, manifest):
    global ROOT
    ROOT=cache
    with request('manifests/'+REF) as f:
        data=f.read()
    if hashlib.sha256(data).hexdigest()!=REF[7:] or json.loads(data)!=manifest:
        raise ValueError("CANN manifest changed")
    fetch(manifest['config'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,manifest['layers']))
