"""Pinned, data-only public Whisper sources. Local lookup never opens a connection."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from core.paths import external_output
from .shape import digest, load, require

LOCK = Path(__file__).with_name("public_checkpoints.json")
WEIGHTS = {"model.safetensors","model.bin"}
BASE = {"config.json","tokenizer.json"}
FORMS = (BASE|{"model.safetensors","generation_config.json","preprocessor_config.json"},
         BASE|{"model.bin","vocabulary.txt"},
         BASE|{"model.bin","vocabulary.json","preprocessor_config.json"})
NAIJAVOX = "Axiveri/NaijaVox-2.0"
NAIJAVOX_FILES = FORMS[0]|{"processor_config.json","tokenizer_config.json"}
REPOSITORY = re.compile(r"(?:openai|Systran|distil-whisper|mobiuslabsgmbh)/[A-Za-z0-9][A-Za-z0-9_.-]{1,95}")

# _MODELS URL digests from openai-whisper 20250625. No weight download is
# involved. The "large" and "turbo" aliases duplicate the v3 and v3-turbo files.
OPENAI_RELEASE = "20250625"
OPENAI_PT = {
    "tiny.en":"d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03",
    "tiny":"65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9",
    "base.en":"25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead",
    "base":"ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e",
    "small.en":"f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872",
    "small":"9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794",
    "medium.en":"d7440d1dc186f76616474e0ff0b3b6b879abc9d1a4926b7adfa41db2d497ab4f",
    "medium":"345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1",
    "large-v1":"e4b87e7e0bf463eb8e6956e646f1e277e901512310def2c24bf0e11bd3c28e9a",
    "large-v2":"81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524",
    "large-v3":"e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb",
    "large-v3-turbo":"aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a",
}


def catalog():
    lock=load(LOCK,1<<20)
    require(type(lock) is dict and set(lock)=={"schema","aliases","models"} and type(lock["schema"]) is int
            and lock["schema"]==1,"unknown checkpoint lock")
    models,aliases=lock["models"],lock["aliases"]
    require(type(models) is dict and type(aliases) is dict and models and aliases,"incomplete checkpoint lock")
    for name,entry in models.items():
        forms=(NAIJAVOX_FILES,) if name==NAIJAVOX else FORMS
        require((name==NAIJAVOX or REPOSITORY.fullmatch(name)) and isinstance(entry,dict)
                and set(entry)=={"revision","files","license"} and isinstance(entry["revision"],str)
                and re.fullmatch("[0-9a-f]{40}",entry["revision"]) and entry["license"] in ("mit","apache-2.0")
                and isinstance(entry["files"],dict) and set(entry["files"]) in forms,"invalid pinned checkpoint")
        for filename,file in entry["files"].items():
            require(isinstance(file,dict) and set(file)=={"sha256","bytes"} and isinstance(file["sha256"],str)
                    and re.fullmatch("[0-9a-f]{64}",file["sha256"])
                    and type(file["bytes"]) is int and 0<file["bytes"]<=(8<<30 if filename in WEIGHTS else 32<<20),
                    "invalid file pin")
    require(all(re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,63}",name) and isinstance(repo,str) and repo in models and repo!=NAIJAVOX
                for name,repo in aliases.items()),"unrecognized model alias")
    return models,aliases


def available_models():
    """List supported faster-whisper short names. No network or model loading."""
    return list(catalog()[1])


def plan(name,revision=None,metadata_only=False):
    require(isinstance(name,str) and type(metadata_only) is bool,"invalid model name or metadata option")
    models,aliases=catalog()
    repo=aliases.get(name,name)
    require(repo in models,"unknown model, specify a pinned name or import a local directory")
    source=models[repo]
    require(revision in (None,source["revision"]),"expected the exact locked revision")
    files={k:v for k,v in source["files"].items() if k not in WEIGHTS or not metadata_only}
    return dict(repo=repo,revision=source["revision"],license=source["license"],files=files,
                bytes=sum(f["bytes"] for f in files.values()),metadata_only=metadata_only)


def identify_openai_pt(path):
    """Identify an original local archive by its bytes alone, without parsing it."""
    from .torch_zip import OPENAI
    file=Path(path).expanduser()
    require(OPENAI.fullmatch(file.name) and not re.search(r"-[0-9]+-of-[0-9]+\.",file.name)
            and not file.is_symlink() and file.is_file()
            and 0<file.stat().st_size<=10<<30,"expected a regular local OpenAI .pt file")
    before=file.stat()
    pin=digest(file)
    after=file.lstat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),
            "OpenAI .pt changed during identification")
    keys=[k for k,v in OPENAI_PT.items() if pin==v]
    require(len(keys)==1,"unknown OpenAI .pt SHA256, supply matching --metadata for a custom checkpoint")
    key=keys[0]
    repo="openai/whisper-"+("large" if key=="large-v1" else key)
    return dict(release=OPENAI_RELEASE,checkpoint=key,archive_sha256=pin,metadata_repo=repo,
                metadata_revision=plan(repo,metadata_only=True)["revision"])


def trusted_url(url):
    parsed=urllib.parse.urlsplit(url)
    host=parsed.hostname or ""
    require(parsed.scheme=="https" and parsed.port in (None,443) and parsed.username is None
            and re.fullmatch("[a-z0-9.-]+",host)
            and not parsed.fragment and (host in ("huggingface.co","hf.co") or
            host.endswith((".huggingface.co",".hf.co"))),"untrusted checkpoint redirect")


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        trusted_url(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def _fetch(url, dest, pin, opener, timeout):
    """Resume only contiguous byte ranges for this immutable path. Verify the whole file."""
    trusted_url(url)
    size=pin["bytes"]
    problem=None
    for attempt in range(3):
        offset=dest.stat().st_size if dest.exists() else 0
        require(0<=offset<=size,"unexpected partial checkpoint size")
        if offset==size:
            break
        headers={"Accept-Encoding":"identity","User-Agent":"AscendVox-Whisper/1"}
        if offset:
            headers["Range"]=f"bytes={offset}-"
        try:
            with opener.open(urllib.request.Request(url,headers=headers),timeout=timeout) as response:
                trusted_url(response.geturl())
                require(response.headers.get("Content-Encoding","identity").lower()=="identity",
                        "compressed checkpoint response")
                if response.status==206:
                    require(response.headers.get("Content-Range")==f"bytes {offset}-{size-1}/{size}",
                            "mismatched byte range")
                else:
                    require(response.status==200,"unexpected checkpoint status")
                    offset=0
                length=response.headers.get("Content-Length")
                require(length is None or (length.isdecimal() and int(length)==size-offset),
                        "unexpected checkpoint size")
                with dest.open("ab" if offset else "wb") as target:
                    while block:=response.read(4<<20):
                        require(target.tell()+len(block)<=size,"oversized checkpoint")
                        target.write(block)
                if dest.stat().st_size==size:
                    break
                problem="short read"
        except urllib.error.HTTPError as exc:
            problem="HTTP "+str(exc.code)
            exc.close()
            if exc.code not in (408,429,500,502,503,504):
                break
        except (OSError,http.client.HTTPException) as exc:
            problem=type(exc).__name__
    require(dest.is_file() and dest.stat().st_size==size,
            f"could not obtain {dest.name} ({problem or 'incomplete'})")
    require(digest(dest)==pin["sha256"],"checkpoint checksum mismatch: "+dest.name)


def verify_directory(folder,source):
    files=source["files"]
    require(folder.is_dir() and not folder.is_symlink()
            and {p.name for p in folder.iterdir()}==set(files),"expected a complete dedicated checkpoint directory")
    for name,entry in files.items():
        path=folder/name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size==entry["bytes"]
                and digest(path)==entry["sha256"],"cached checkpoint mismatch: "+name)
    return folder


def offline_mode():
    return any(os.environ.get(k,"").strip().upper() in ("1","TRUE","YES","ON")
               for k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","ASCENDVOX_OFFLINE"))


def _hub_root(folder):
    """Only accept an explicit local Hub cache root. Do not consult refs or user settings."""
    root=Path(folder).expanduser()
    require(all(hasattr(os,k) for k in ("O_DIRECTORY","O_NOFOLLOW","O_NONBLOCK")) and
            all(fn in os.supports_dir_fd for fn in (os.open,os.stat,os.readlink)),
            "offline Hub cache import requires POSIX directory descriptors")
    require(root.is_absolute() and root.resolve(strict=True)==root,
            "select the absolute path of the actual Hub cache directory without aliases")
    return root


def _hub_file(stream,filename,pin,oid,stage):
    """Check the locked SHA256 even when a blob has a valid Git object name."""
    sha=hashlib.sha256()
    size=pin["bytes"]
    git=None
    if oid is not None and len(oid)==40:
        # Git's filename convention only. The independent SHA256 pin is mandatory.
        git=hashlib.sha1(f"blob {size}\0".encode("ascii"),usedforsecurity=False)
    with ((stage/filename).open("xb") if stage is not None else nullcontext()) as target:
        remaining=size
        while remaining:
            block=stream.read(min(remaining,4<<20))
            require(block,"short Hub cache read: "+filename)
            sha.update(block)
            if git is not None:
                git.update(block)
            if target is not None:
                require(target.write(block)==len(block),"short checkpoint write: "+filename)
            remaining-=len(block)
        require(not stream.read(1) and sha.hexdigest()==pin["sha256"],
                "Hub cache SHA256 or size mismatch: "+filename)
        if git is not None:
            require(git.hexdigest()==oid,"incorrect Git blob name: "+filename)


def _hub_snapshot(root,source,stage=None):
    """Read just the locked paths of one revision, with no traversal through cache links."""
    def identity(s):
        return s.st_dev,s.st_ino
    def stamp(s):
        return identity(s),s.st_size,s.st_mtime_ns,s.st_ctime_ns
    with ExitStack() as handles:
        directories,observed=[],{}
        def directory(name,parent=None):
            try:
                fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=parent)
            except FileNotFoundError:
                raise FileNotFoundError("missing pinned Hub directory: "+str(name)) from None
            handles.callback(os.close,fd)
            directories.append((parent,name,fd))
            return fd
        def observe(parent,name,filename):
            try:
                entry=os.stat(name,dir_fd=parent,follow_symlinks=False)
            except FileNotFoundError:
                problem="missing snapshot entry" if name==filename else "missing linked blob"
                raise FileNotFoundError("Hub cache "+problem+": "+filename) from None
            observed[parent,name]=stamp(entry)
            return entry
        hub=directory(root)
        repo=directory("models--"+source["repo"].replace("/","--"),hub)
        snapshot=directory(source["revision"],directory("snapshots",repo))
        blobs=None
        inputs={}
        for filename,pin in source["files"].items():
            entry=observe(snapshot,filename,filename)
            parent,name,oid=snapshot,filename,None
            if stat.S_ISLNK(entry.st_mode):
                link=os.readlink(filename,dir_fd=snapshot)
                match=re.fullmatch(r"\.\./\.\./blobs/([a-f0-9]{40}|[a-f0-9]{64})",link)
                require(match,"expected a relative link to this repository's Hub blob: "+filename)
                oid=match[1]
                require(len(oid)==40 or oid==pin["sha256"],"unexpected Hub blob name: "+filename)
                if blobs is None:
                    blobs=directory("blobs",repo)
                parent,name=blobs,oid
                entry=observe(parent,name,filename)
            require(stat.S_ISREG(entry.st_mode) and entry.st_size==pin["bytes"],
                    "expected a complete regular Hub cache file: "+filename)
            fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=parent)
            stream=handles.enter_context(os.fdopen(fd,"rb"))
            require(stamp(os.fstat(fd))==stamp(entry),"Hub cache file changed: "+filename)
            inputs[filename]=(stream,oid)
        for filename,(stream,oid) in inputs.items():
            _hub_file(stream,filename,source["files"][filename],oid,stage)
        # Check selected entries only. Other revisions may be fetched concurrently.
        require(root.resolve(strict=True)==root and
                all(identity(os.fstat(fd))==identity(os.stat(name,dir_fd=p,follow_symlinks=False))
                    for p,name,fd in directories) and
                all(stamp(os.stat(name,dir_fd=p,follow_symlinks=False))==v
                    for (p,name),v in observed.items()),"Hub cache changed during verification")


def verify_hub_cache(name,hub_cache,*,revision=None,metadata_only=False):
    """Validate an exact public snapshot without publishing a copy or using the network."""
    source=plan(name,revision,metadata_only)
    _hub_snapshot(_hub_root(hub_cache),source)
    return dict(**source,verified=True,source="hub_cache",materialized=False)


def cache_path(source,cache_dir=None):
    try:
        base=Path(cache_dir or os.environ.get("WHISPER_MODEL_CACHE") or
                  Path.home()/".cache"/"whisper-ascend"/"sources").expanduser().resolve()
        target=base/source["repo"]/(source["revision"]+("-metadata" if source["metadata_only"] else ""))
        require(target.resolve().is_relative_to(base),"cache directory escapes its root")
    except RuntimeError as exc:
        raise ValueError("invalid AscendVox cache path") from exc
    return target


def materialize(name,*,output_dir=None,cache_dir=None,revision=None,metadata_only=False,
                local_files_only=True,timeout=120,hub_cache=None):
    require(type(local_files_only) is bool and type(metadata_only) is bool
            and type(timeout) is int and 1<=timeout<=3600,"invalid acquisition options")
    source=plan(name,revision,metadata_only)
    require(hub_cache is None or local_files_only,
            "cannot combine offline Hub cache import with downloading, set local_files_only=True")
    hub=_hub_root(hub_cache) if hub_cache is not None else None
    if output_dir is None:
        target=cache_path(source,cache_dir)
    else:
        target=Path(output_dir).expanduser().absolute()
    if hub is not None:
        require(not target.resolve().is_relative_to(hub),"keep output outside the input Hub cache")
    if target.exists() or target.is_symlink():
        if hub is not None:
            _hub_snapshot(hub,source)
        return verify_directory(target,source)
    if hub is None and (local_files_only or offline_mode()):
        raise FileNotFoundError("pinned checkpoint is missing from the offline cache: "+source["repo"])
    target=external_output(target)
    target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    require(shutil.disk_usage(target.parent).free>=source["bytes"]+(16<<20),
            "not enough space for the requested checkpoint")
    with tempfile.TemporaryDirectory(dir=target.parent,prefix=".whisper-source-") as tmp:
        stage=Path(tmp)
        if hub is not None:
            _hub_snapshot(hub,source,stage)
            verify_directory(stage,source)
        else:
            opener=urllib.request.build_opener(_HubRedirect)
            prefix="https://huggingface.co/"+source["repo"]+"/resolve/"+source["revision"]+"/"
            for filename,pin in sorted(source["files"].items(),key=lambda item:item[1]["bytes"]):
                _fetch(prefix+filename,stage/filename,pin,opener,timeout)
        if target.exists() or target.is_symlink():
            return verify_directory(target,source)
        try:
            stage.rename(target)
        except OSError:
            # A concurrent publisher may have won the final rename.
            if not target.is_dir():
                raise
            return verify_directory(target,source)
    return target


def resolve_model(model_size_or_path, *, download_root=None, revision=None, local_files_only=True, files=None):
    """Prefer explicitly supplied local files and never resolve an unknown name via the network."""
    source=Path(model_size_or_path).expanduser()
    if files is not None or source.exists() or source.is_symlink():
        require(revision is None,"use expected_id for a local registration")
        return source
    if download_root is not None:
        root=Path(download_root).expanduser().resolve()
        candidate=root/source
        require(candidate.resolve().is_relative_to(root),"model outside download_root")
        if (candidate/"model.json").is_file() or (candidate/"config.json").is_file() or candidate.is_file():
            require(revision is None,"use expected_id for a local registration")
            return candidate
    from .registry import SAFE_ID
    if SAFE_ID.fullmatch(source.name):
        require(revision is None,"use expected_id for a local registration")
        return source  # registration_path validates the complete directory and its exact ID.
    if source.is_absolute():
        raise FileNotFoundError("local Whisper path does not exist")
    return materialize(str(model_size_or_path),cache_dir=download_root,revision=revision,
                       local_files_only=local_files_only)


def download_model(size_or_id,output_dir=None,local_files_only=False,cache_dir=None,revision=None,
                   use_auth_token=None,*,hub_cache=None):
    """Fetch a locked public checkpoint only. Private and custom models use local import."""
    require(use_auth_token is None or use_auth_token is False,"do not supply credentials to the public downloader")
    return str(materialize(size_or_id,output_dir=output_dir,local_files_only=local_files_only,
                           cache_dir=cache_dir,revision=revision,hub_cache=hub_cache))


def main(argv):
    p=argparse.ArgumentParser(prog="asr.py fetch",allow_abbrev=False,description=__doc__)
    p.add_argument("name",nargs="?",help="faster-whisper alias or exact public repository ID")
    p.add_argument("--list",action="store_true")
    p.add_argument("--revision",help="require this pinned 40-character commit")
    place=p.add_mutually_exclusive_group()
    place.add_argument("--output",type=Path,help="fresh dedicated directory or a previously verified export")
    place.add_argument("--cache-dir",type=Path)
    p.add_argument("--metadata-only",action="store_true",help="omit weights, e.g. for OpenAI .pt or whisper.cpp GGML import")
    p.add_argument("--for-openai-pt",type=Path,help="select only matching metadata by the SHA256 of a local OpenAI .pt")
    p.add_argument("--from-hub-cache",type=Path,help="offline import from the absolute path of an HF Hub cache root")
    action=p.add_mutually_exclusive_group()
    action.add_argument("--download",action="store_true")
    action.add_argument("--check",action="store_true",help="verify a local copy without networking")
    p.add_argument("--timeout",default=120,type=int,help="timeout in seconds per network operation")
    a=p.parse_args(argv)
    if a.list:
        if a.name or a.download or a.check or a.from_hub_cache or a.for_openai_pt:
            p.error("use --list on its own")
        models,aliases=catalog()
        print(json.dumps(dict(aliases=aliases,repositories=sorted(models)),sort_keys=True))
        return 0
    if (a.name is None)==(a.for_openai_pt is None):
        p.error("specify a public model name, --for-openai-pt FILE or --list")
    if a.from_hub_cache and a.download:
        p.error("--from-hub-cache is offline, omit --download")
    if a.from_hub_cache and a.check and (a.output or a.cache_dir):
        p.error("--check --from-hub-cache verifies the input only, omit output locations")
    try:
        if a.for_openai_pt:
            archive=identify_openai_pt(a.for_openai_pt)
            a.name=archive["metadata_repo"]
            a.metadata_only=True
        result=dict(plan(a.name,a.revision,a.metadata_only),verified=False)
        if a.from_hub_cache and a.check:
            result=verify_hub_cache(a.name,a.from_hub_cache,revision=a.revision,metadata_only=a.metadata_only)
        elif a.download or a.check or a.from_hub_cache:
            target=materialize(a.name,output_dir=a.output,cache_dir=a.cache_dir,revision=a.revision,
                               metadata_only=a.metadata_only,local_files_only=not a.download,timeout=a.timeout,
                               hub_cache=a.from_hub_cache)
            result.update(path=str(target),verified=True)
            if a.from_hub_cache:
                result.update(source="hub_cache",materialized=True)
        if a.for_openai_pt:
            result["openai_pt"]=archive
        print(json.dumps(result,sort_keys=True))
        return 0
    except (OSError,ValueError,RuntimeError) as exc:
        p.error(str(exc))
