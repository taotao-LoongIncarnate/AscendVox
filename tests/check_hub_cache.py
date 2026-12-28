"""Check pinned local exports in disposable HF Hub layouts, without any network fallback."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def verify_one(name,source,metadata_only,registered,languages=None):
    import huggingface_hub as hf
    from huggingface_hub.file_download import repo_folder_name
    from models.whisper import sources
    from models.whisper.shape import digest
    expected=sources.plan(name,metadata_only=metadata_only)
    repo,commit=expected["repo"],expected["revision"]
    sources.verify_directory(source,expected)
    with tempfile.TemporaryDirectory(prefix="whisper-hub-") as tmp:
        if shutil.disk_usage(tmp).free<2*expected["bytes"]+(32<<20):
            raise ValueError("allow space for two temporary copies of the pinned files")
        hub=Path(tmp).resolve()/"hub"
        local=hub/repo_folder_name(repo_id=repo,repo_type="model")
        snapshot=local/"snapshots"/commit
        snapshot.mkdir(parents=True)
        (local/"blobs").mkdir()
        # Simulate a local Hub layout. Use copies, never hard links to the user's inputs.
        for filename,pin in expected["files"].items():
            original=source/filename
            oid=pin["sha256"]
            if filename not in sources.WEIGHTS:
                header=f"blob {pin['bytes']}\0".encode("ascii")
                oid=hashlib.sha1(header+original.read_bytes(),usedforsecurity=False).hexdigest()
            blob=local/"blobs"/oid
            shutil.copyfile(original,blob)
            (snapshot/filename).symlink_to(os.path.relpath(blob,snapshot))
            hit=hf.try_to_load_from_cache(repo,filename,revision=commit,cache_dir=hub)
            assert isinstance(hit,str) and Path(hit).samefile(blob) and digest(Path(hit))==pin["sha256"]
        inspected=hf.scan_cache_dir(hub)
        assert not inspected.warnings and len(inspected.repos)==1
        cached,=inspected.repos
        revision,=cached.revisions
        assert cached.repo_id==repo and revision.commit_hash==commit
        assert {f.file_name for f in revision.files}==set(expected["files"])
        # Other files in full Hub snapshots must not enter a dedicated export.
        (snapshot/"README.md").write_bytes(b"fixture")
        (snapshot/"pytorch_model.bin").symlink_to("../../blobs/missing")
        proof=sources.verify_hub_cache(name,hub,revision=commit,metadata_only=metadata_only)
        assert proof==dict(expected,verified=True,source="hub_cache",materialized=False)
        result=Path(tmp)/"export"
        def export():
            return sources.materialize(name,output_dir=result,revision=commit,metadata_only=metadata_only,
                                       local_files_only=True,hub_cache=hub)
        assert export()==result and export()==result
        sources.verify_directory(result,expected)
        for item in result.iterdir():
            assert not item.samefile(snapshot/item.name) and not item.samefile(source/item.name)
        registration=None
        if registered is not None:
            from models.whisper import registry
            weight,=set(expected["files"])&sources.WEIGHTS
            receipt=registry.verify_import(result,registered.parent,languages=languages,expected_id=registered.name,
                                           expected=expected["files"][weight]["sha256"])
            assert receipt["registration_verified"] and receipt["weights_verified"] and not receipt["published"]
            registration={k:receipt[k] for k in ("model_id","languages","weights_sha256","source_format",
                                                  "verified_source_sha256","registration_verified")}
        # Even a valid previous output must not mask a broken source snapshot.
        (snapshot/"config.json").unlink()
        try:
            export()
        except FileNotFoundError as exc:
            assert "config.json" in str(exc)
        else:
            raise AssertionError("stale export masked a broken cache")
        sources.verify_directory(result,expected)
        sources.verify_directory(source,expected)
        return dict(**expected,checked_official_layout=True,independent_copy=True,
                    rejected_missing_entry=True,registration=registration)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--source",type=Path,help="local complete export of --name")
    choice.add_argument("--metadata-root",type=Path,help="all locked metadata exports in ROOT/owner/repo")
    p.add_argument("--name")
    p.add_argument("--registered",type=Path,help="also compare with this approved existing registration")
    p.add_argument("--languages",nargs="+",help="language selection of --registered, defaults to the complete vocabulary")
    a=p.parse_args()
    if a.languages and not a.registered:
        p.error("--languages requires --registered")
    if not __debug__:
        p.error("enable assertions")
    if a.source and not a.name or a.metadata_root and (a.name or a.registered):
        p.error("choose --source with --name and optional --registered, or --metadata-root alone")
    os.umask(0o077)
    def offline(event,args):
        if event in ("socket.connect","socket.getaddrinfo"):
            raise AssertionError("network access in offline check")
    sys.addaudithook(offline)
    sys.path.insert(0,str((a.stage/"app").resolve(strict=True)))
    with tempfile.TemporaryDirectory(prefix="whisper-hf-home-") as home:
        os.environ.update(HF_HOME=home,HF_HUB_CACHE=home+"/hub",HF_HUB_OFFLINE="1",
                          HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1",
                          TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                          OPENBLAS_NUM_THREADS="1")
        import av_paths
        from models.whisper import sources
        import huggingface_hub
        if a.metadata_root:
            rows=[verify_one(k,a.metadata_root/k,True,None) for k in sources.catalog()[0]]
        else:
            rows=[verify_one(a.name,a.source,False,a.registered,a.languages)]
        print(json.dumps(dict(huggingface_hub=huggingface_hub.__version__,layout="simulated_local",
                              device_verified=False,results=rows),sort_keys=True))


if __name__=="__main__":
    main()
