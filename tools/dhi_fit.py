"""Private, versioned RC3 Direct DHI fit for measured resident restarts.

Only the initial tuning worker writes. A resident checks the previous fresh
fit against its own registration and runtime before constructing a new graph
identity. No executable serialization, model weights, token IDs or graph state.
"""
import time
START = time.monotonic_ns()

from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import runpy
import stat
import sys
import tempfile

HERE = Path(__file__).resolve().parent
NAME = "dhi-fit-v1.bin"
MAGIC = b"AVDHIF1\0"
HEADER = len(MAGIC) + 64  # SHA256 of the fit identity and of the loaded weight probes
SPEC = (("fc1", (30,1280), "<f2"), ("gain", (1280,), "<f2"), ("directions", (8,3,20,64,32), "<f4"))
SIZE = HEADER + sum(math.prod(shape)*int(dtype[-1]) for _,shape,dtype in SPEC)


class Miss(Exception):
    """A local file is absent or incompatible. Native execution errors still propagate."""


def need(ok,reason="different_fit"):
    if not ok:
        raise Miss(reason)


def load_raw(folder):
    path = folder/NAME
    need(path.resolve(strict=True)==path and path.is_file(),"unsafe_file")
    fd = os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,"rb") as f:
        st = os.fstat(f.fileno())
        need(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_uid==os.geteuid()
             and not st.st_mode & 0o077,"unsafe_file")
        need(st.st_size==SIZE,"wrong_size")
        data = f.read(SIZE+1)
    need(len(data)==SIZE and data.startswith(MAGIC),"wrong_format")
    return data


def descriptor(data,key):
    need(data[len(MAGIC):len(MAGIC)+32].hex()==key,"different_source")
    return dict(version=1,bytes=SIZE,sha256=hashlib.sha256(data).hexdigest(),calibration_key=key,
                probe_sha256=data[HEADER-32:HEADER].hex())


def measured(folder,key):
    """Bind the exact initial artifact to the host's measured tuning report."""
    try:
        return descriptor(load_raw(folder),key)
    except (OSError,Miss,RuntimeError):
        return None


def save(bound,engine):
    params = bound.values(engine,"fast")
    pieces = [MAGIC,bytes.fromhex(bound.result["calibration_key"]),bytes.fromhex(bound.ctx.loaded["probe_sha256"])]
    for name,shape,dtype in SPEC:
        x = params[name].contiguous().numpy()
        if x.shape!=shape or x.dtype.str!=dtype:
            raise ValueError("unexpected DHI calibration tensor")
        pieces.append(x.tobytes())
    # A full volume leaves a usable original tuning and no partial artifact.
    try:
        with tempfile.NamedTemporaryFile(dir=bound.run,prefix=".fit-") as f:
            f.writelines(pieces)
            f.flush()
            os.link(f.name,bound.run/NAME)
    except OSError:
        return False
    return True


@contextmanager
def capture():
    """Save only after the unmodified native warmup, parity and owner checks."""
    import performance
    from registered_rank import _bindings
    original = performance.Performance.ready

    def ready(bound,engine,selected):
        receipt = original(bound,engine,selected)
        if bound.profile=="fast" and receipt["route"]=="DHI" and receipt["native_ready"] is True:
            save(bound,engine)
        return receipt

    with _bindings(performance.Performance, ready=ready):
        yield


def restore(calibration,bound,pin,teacher):
    """Use only fixed shapes, little-endian data and the verified tuning hashes."""
    from model_shape import identity
    import numpy as np
    try:
        prior = teacher["_prior"](calibration,bound)
    except teacher["_Miss"] as exc:
        raise Miss(str(exc)) from None
    need(isinstance(prior["parameters"],dict) and type(prior["tokens"]) is int
         and 20<=prior["tokens"]<=20*32,"invalid_prior")
    key = identity([bound.ctx.cache_key,prior])
    try:
        data = load_raw(calibration.parent/"dhi")
    except (OSError,RuntimeError):
        raise Miss("unavailable_file") from None
    need(descriptor(data,key)==pin,"changed_file")
    offset = HEADER
    values = {}
    for name,shape,dtype in SPEC:
        x = np.frombuffer(data,dtype=dtype,offset=offset,count=math.prod(shape)).reshape(shape)
        proof = dict(dtype="torch.float16" if x.itemsize==2 else "torch.float32",shape=list(shape),
                     sha256=hashlib.sha256(x).hexdigest())
        need(prior["parameters"][name]==proof and np.isfinite(x).all())
        values[name] = x.copy()
        offset += x.nbytes
    need(offset==SIZE and (values["gain"]>0).all() and (values["fc1"].max(-1)>0).all())
    return prior,values


@contextmanager
def resident(calibration,pin,teacher):
    """Wrap the existing teacher fallback for one local Direct session only."""
    import performance
    import registered_rank as rank
    from model_runtime import Binding
    from model_shape import identity,require
    from core.graph import runtime_key
    from core.quantization import fingerprints
    from models.whisper.fit import _check
    original_begin,original_fit,original_emit = Binding.begin,performance.fit,rank.emit
    report = dict(mode="not_called")
    reuse = None

    def begin(ctx,root):
        # Performance.prepare has finished pinning the live code, hardware,
        # full model and private calibration copy. Verify against that original
        # key before the first metadata write and before loading any weights.
        nonlocal reuse
        bound = performance.active()
        if bound is not None and ctx is bound.ctx and bound.profile=="fast" and bound.run==root:
            started = time.monotonic()
            try:
                prior,values = restore(calibration,bound,pin,teacher)
            except Miss as exc:
                report.update(mode="refit",reason=str(exc))
            else:
                source = dict(pin,graph_key=bound.plan["graph_key"],runtime_key=ctx.cache_key)
                bound.plan.update(disk_replay=True,fit_source=source)
                bound.plan["graph_key"] = identity({k:v for k,v in bound.plan.items() if k!="graph_key"})
                ctx.plan.update(bound.plan)
                ctx.cache_key = runtime_key("whisper",bound.plan,ctx.runtime)
                reuse = bound,prior,values
                report.update(mode="verified",source=source)
            report["lookup_s"] = time.monotonic()-started
        return original_begin(ctx,root)

    def fit(owner,spec,inputs,profile,**kwargs):
        if reuse is None:
            return original_fit(owner,spec,inputs,profile,**kwargs)
        bound,stats,values = reuse
        require(report["mode"]=="verified" and profile=="fast" and not kwargs
                and performance.active() is bound and bound.owner is owner
                and bound.ctx.spec is spec and bound.data is inputs and len(inputs.fc1)==20 and not owner.model.training
                and len(owner.model.model.encoder.layers)==len(owner.model.model.decoder.layers)==32
                and owner.snapshot["model"]==bound.key and owner.snapshot["weights_sha256"]==bound.sha,
                "wrong restored DHI owner")
        require(bound.ctx.loaded["cache_key"]==bound.ctx.cache_key
                and bound.ctx.loaded["probe_sha256"]==pin["probe_sha256"],"different loaded DHI weights")
        params = {name:owner.torch.from_numpy(x) for name,x in values.items()}
        _check(params,False)
        require(fingerprints(params)==stats["parameters"],"changed DHI fit after transfer")
        report["mode"] = "restored"
        return params,dict(stats,fit_source=report["source"])

    def emit(path,value):
        # The sealed RC3 worker assumes every session fits again. Preserve
        # that rule for tuning and explicitly distinguish a resident restore.
        if reuse is not None and path==reuse[0].run/"summary.json":
            value = dict(value,new_calibration=False,dhi_fit=report)
        return original_emit(path,value)

    with rank._bindings(Binding,begin=begin),rank._bindings(performance,fit=fit),rank._bindings(rank,emit=emit):
        yield report


def tuning_parent(data):
    """Retain the reviewed RC3 subprocess, timings, checks and inherited lock."""
    parse = b"a = p.parse_args(argv)"
    flag = (b"p.add_argument('--save-dhi-fit', action='store_true', "
            b"help='save the verified calibration tensors for the host tuning report')\n    ")
    before = b"proc = subprocess.run([sys.executable,'-Bu',app/'asr.py',*argv],"
    after = (b"child = ('-Bu',app/'asr.py')\n"
             b"            if name == 'inference' and a.save_dhi_fit:\n"
             b"                child = ('-BuP',Path(__file__).resolve().parents[1]/'tools/dhi_fit.py')\n"
             b"            proc = subprocess.run([sys.executable,*child,*argv],")
    if data.count(before)!=1 or data.count(parse)!=1:
        raise ValueError("unexpected DHI tuning child")
    rendered = data.replace(parse,flag+parse).replace(before,after)
    compile(rendered,"native_dhi.py","exec")
    return rendered


def tuning_worker():
    """The original native_dhi parent retains the Direct lock in this child."""
    native = runpy.run_path(str(HERE.parent/"native/native_dhi.py"))
    native["direct"]()
    from model_cli import cli
    if sys.argv[1:2]!=["offline"] or "--registered" not in sys.argv or "--check" in sys.argv:
        raise ValueError("expected a fresh registered DHI order")
    with capture():
        return cli(sys.argv[1:],START)


if __name__=="__main__":
    raise SystemExit(tuning_worker())
