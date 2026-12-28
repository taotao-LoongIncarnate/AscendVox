"""Collect only the pinned public tensor directories and CT2 preambles. Offline by default."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import urllib.error
import urllib.request


PINS=Path(__file__).with_name("whisper_header_pins.json")


def plans():
    from models.whisper import ct2,sources
    from models.whisper.shape import digest,load,require
    doc=load(PINS,1<<16)
    models,_=sources.catalog()
    require(isinstance(doc,dict) and type(doc.get("schema")) is int and doc["schema"]==1
            and doc.get("lock_sha256")==digest(sources.LOCK) and isinstance(doc.get("headers"),dict)
            and doc["headers"].keys()==models.keys(),"header pins do not match the public source lock")
    result={}
    for repo,src in models.items():
        name,=set(src["files"])&sources.WEIGHTS
        pin=doc["headers"][repo]
        require(isinstance(pin,dict) and set(pin)=={"bytes","sha256"} and type(pin["bytes"]) is int
                and (pin["bytes"]==ct2.PREAMBLE.size if name=="model.bin" else 8<pin["bytes"]<=512<<10)
                and isinstance(pin["sha256"],str) and re.fullmatch("[a-f0-9]{64}",pin["sha256"]),
                "invalid header pin for "+repo)
        result[repo]=dict(file=name,revision=src["revision"],full_bytes=src["files"][name]["bytes"],**pin)
    return result


def read_header(root,repo,pin):
    from models.whisper.shape import require
    path=root/repo/(pin["file"]+".header")
    require(path.is_file() and path.resolve(strict=True)==path and path.stat().st_size==pin["bytes"],
            "missing, linked or incomplete header: "+repo)
    with path.open("rb") as f:
        data=f.read(pin["bytes"]+1)
    require(len(data)==pin["bytes"] and hashlib.sha256(data).hexdigest()==pin["sha256"],
            "wrong header digest: "+repo)
    return data


def fetch(opener,repo,pin):
    from models.whisper import sources
    from models.whisper.shape import require
    size=pin["bytes"]
    url="https://huggingface.co/"+repo+"/resolve/"+pin["revision"]+"/"+pin["file"]
    sources.trusted_url(url)
    request=urllib.request.Request(url,headers={"Accept-Encoding":"identity","Range":f"bytes=0-{size-1}"})
    try:
        with opener.open(request,timeout=60) as response:
            sources.trusted_url(response.geturl())
            length=response.headers.get("Content-Length")
            require(response.status==206 and response.headers.get("Content-Range")==
                    f"bytes 0-{size-1}/{pin['full_bytes']}" and length in (None,str(size))
                    and response.headers.get("Content-Encoding","identity").lower()=="identity",
                    "server did not return the exact header byte range: "+repo)
            data=response.read(size)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise ValueError(f"header request for {repo} failed with HTTP {exc.code}") from None
    except (OSError,http.client.HTTPException) as exc:
        raise ValueError(f"header request for {repo} failed with {type(exc).__name__}") from None
    require(len(data)==size and hashlib.sha256(data).hexdigest()==pin["sha256"],
            "header bytes differ from local pins: "+repo)
    return data


def collect(folder,download):
    from core.paths import external_output
    from models.whisper import sources
    from models.whisper.shape import require
    table=plans()
    require(not download or folder is not None,"--download requires a dedicated --output directory")
    if folder is not None:
        root=Path(folder).expanduser()
        require(not root.is_symlink(),"select a regular output directory")
        root=external_output(root)
        if not root.exists() and download:
            require(not sources.offline_mode(),"header download disabled by offline environment")
            root.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            opener=urllib.request.build_opener(sources._HubRedirect)
            with tempfile.TemporaryDirectory(dir=root.parent,prefix=".whisper-headers-") as tmp:
                stage=Path(tmp)
                for repo,pin in table.items():
                    path=stage/repo/(pin["file"]+".header")
                    path.parent.mkdir(parents=True)
                    path.write_bytes(fetch(opener,repo,pin))
                    read_header(stage,repo,pin)
                require(not root.exists() and not root.is_symlink(),"header output already exists")
                stage.rename(root)
        for repo,pin in table.items():
            read_header(root,repo,pin)
    return dict(repositories=len(table),bytes=sum(p["bytes"] for p in table.values()),
                headers_verified=folder is not None,weights_verified=False,device_verified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--output",type=Path,help="verify an existing header folder or publish a new one with --download")
    p.add_argument("--download",action="store_true",help="permit only the listed byte ranges from pinned public sources")
    a=p.parse_args()
    os.umask(0o077)
    sys.path.insert(0,str((a.stage/"app").resolve(strict=True)))
    import av_paths
    try:
        print(json.dumps(collect(a.output,a.download),sort_keys=True))
    except (ValueError,OSError,RuntimeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
