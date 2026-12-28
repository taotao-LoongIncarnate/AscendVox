"""Compare ordinary and pinned replay of a local Whisper import in a disposable registry."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import time
from unittest.mock import patch


def io_counters():
    # wchar measures bytes passed to write-like system calls, including temporary
    # files deleted before writeback. It does not measure physical disk wear.
    try:
        with open("/proc/self/io",encoding="ascii") as stream:
            return {key:int(n) for key,n in (line.rstrip().split(": ") for line in stream)
                    if key in {"rchar","wchar","write_bytes"}}
    except OSError:
        return {}


def measure(call):
    before=io_counters()
    start=time.perf_counter()
    proof=call()
    elapsed=time.perf_counter()-start
    after=io_counters()
    return proof,dict(seconds=elapsed,io={k:after[k]-v for k,v in before.items() if k in after})


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--stage",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--languages",nargs="+",help="same selection used for the approved model ID")
    p.add_argument("--ct2-tokenizer",type=Path)
    p.add_argument("--expect-tokenizer-sha256")
    p.add_argument("--expect-id",required=True)
    p.add_argument("--expect-sha256",help="original weights SHA256, required for single-file models")
    flags=p.parse_args()
    if not __debug__:
        p.error("enable assertions")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    app=flags.stage/"app"
    sys.path.insert(0,str(app if (app/"models/whisper").exists() else flags.stage))
    from models.whisper import registry
    options=dict(languages=flags.languages,metadata_root=flags.metadata,ct2_tokenizer=flags.ct2_tokenizer,
                 expected_tokenizer_sha256=flags.expect_tokenizer_sha256)
    info=registry.probe(flags.source,**options)
    if (info["files"]==1)!=(flags.expect_sha256 is not None):
        p.error("use --expect-sha256 exactly when the source has one weight file")
    with tempfile.TemporaryDirectory(prefix="whisper-replay-") as tmp:
        pool=Path(tmp).resolve()/"registered"
        if shutil.disk_usage(tmp).free<2*info["fp16_parameter_bytes"]+(32<<20):
            p.error("allow space for two FP16 snapshots and metadata in the temporary directory")
        def publish(key):
            return registry.register(flags.source,pool,expected_id=key,expected=flags.expect_sha256,**options)
        first,cold=measure(lambda:publish(flags.expect_id))
        root=Path(first["root"])
        card,_=registry.verify(root,flags.expect_id)
        size=sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
        ordinary,duplicate=measure(lambda:publish(None))
        assert ordinary==first and list(pool.iterdir())==[root]
        with ExitStack() as restore:
            for path in [*pool.rglob("*"),pool]:
                mode=stat.S_IMODE(path.stat().st_mode)
                path.chmod(mode&~0o222)
                restore.callback(path.chmod,mode)
            # chmod alone would not block writes by a privileged process.
            with patch.object(tempfile,"mkdtemp",side_effect=AssertionError("unexpected staging directory")):
                repeated,pinned=measure(lambda:publish(flags.expect_id))
                def check(folder):
                    return registry.verify_import(flags.source,folder,expected=flags.expect_sha256,
                                                  expected_id=flags.expect_id,**options)
                with patch.object(registry,"_publish",side_effect=AssertionError("verification attempted publication")):
                    verified=check(pool)
                    assert verified["registration_verified"] and not verified["published"]
                    assert all(verified[k]==v for k,v in first.items())
                    source=check(None)
                    assert not source["registration_verified"] and source["root"] is None
                    assert all(source[k]==v for k,v in first.items() if k!="root")
                    missing=pool.parent/"missing"
                    try:
                        check(missing)
                    except ValueError as e:
                        assert "required registration" in str(e) and not missing.exists()
                    else:
                        raise AssertionError("missing registration accepted")
            assert repeated==first and list(pool.iterdir())==[root]
            assert registry.verify(root,flags.expect_id)[0]==card
        if "wchar" in pinned["io"] and "wchar" in duplicate["io"]:
            assert duplicate["io"]["wchar"]>=size and pinned["io"]["wchar"]==0
        report={k:first[k] for k in ("model_id","source_format","weight_transform","weights_sha256",
                                     "verified_source_sha256","files","bpe_merges_sha256")}
        report.update(registration_bytes=size,first=cold,duplicate=duplicate,pinned=pinned,
                      receipts_equal=True,model_verified=True,strict_verification=True,device_verified=False)
        if sys.platform=="linux":
            import resource
            report["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
