"""Check the actual CLI-to-parent bindings on a local, CPU-only host.

No NPU extension is loaded. Windows uses file copies in place of POSIX
symlinks for the temporary DHI source lookup test. The Linux worker itself
always enforces path46.before and path46.after, including loaded ELF paths.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]/"app"
sys.path.insert(0, str(APP))
from model_shape import require
from model_registry import verify
from performance import Performance
from registered_rank import _bindings, _libraries


@contextlib.contextmanager
def isolated():
    """The online and offline parent modules have intentionally identical short names."""
    old, paths, env = set(sys.modules), sys.path[:], dict(os.environ)
    cwd = Path.cwd()
    try:
        yield
    finally:
        os.chdir(cwd)
        os.environ.clear()
        os.environ.update(env)
        sys.path[:] = paths
        for name in set(sys.modules).difference(old):
            module = getattr(sys.modules[name], "__file__", None)
            if module and (Path(module).is_relative_to(APP) or name in ("serve","local_http")):
                del sys.modules[name]


def streaming(bound):
    base = APP/"live812"
    sys.path[:0] = [str(base), str(base/"c288")]
    import entry812
    from types import SimpleNamespace
    a = SimpleNamespace(run=bound.run, ports=[18080,18081], fallback=False)
    entry812.configure(a)
    import driver
    driver.configure()
    flags = driver.args(16, bound.ctx.snap, bound.base, a.run/"state", a.ports[0])
    spec = driver.serve.parse(flags)
    inner = driver.serve.arguments(spec)
    alias = base/"c288/engine/l20_ready/app/asr_adaptation"
    sys.path.insert(0, str(alias))
    import whisper_bench, runner
    parsed, _ = whisper_bench.parser().parse_known_args(inner)
    require(parsed.model==bound.key and Path(parsed.model_dir)==bound.ctx.snap and
            parsed.card=="910B3" and parsed.attention=="eager" and
            Path(parsed.manifest)==bound.manifest, "streaming parser selected another model")
    require(whisper_bench.FAMILIES==(bound.key,), "multiple server identities")
    require(runner.read_items(parsed.manifest)==list(bound.data.parity),
            "wrong registered parity inputs")
    require(driver.PLAN[16]==list(range(1,17)), "missing width")
    return {"identity":parsed.model, "widths":driver.PLAN[16], "parity":8}


def offline(bound, folder):
    import dispatch752
    import fast807
    import planner807
    batch = dispatch752.rank_module(folder, False)
    fast807.bind(batch, bound.run, lambda _:"DHI", None)
    boot = batch.boot39
    os.environ.update(boot.ENV)
    os.environ["FRONT17_MODE"]="stream"
    boot.settings(os.environ)
    files = boot.p34()
    bundle = (batch.ROOT/"transfer").resolve(strict=True)
    libs = _libraries(boot, bundle)
    root = folder/"verified"
    boot.install(files, libs, root)
    sys.path[:0]=[str(root), str(root/"engine/b2_serve")]
    import serve, path46
    spec = boot.recipe(root, bound.ctx.snap, folder)
    sources, asr, flags = boot.launch_args(serve, spec)
    require(Path(flags[flags.index("--model-dir")+1])==bound.ctx.snap and "--manifest" not in flags,
            "unexpected batch input or model path")
    run = folder/"runtime"
    if os.name=="nt":
        run.mkdir()
        for name, target in sources.items():
            shutil.copyfile(target,run/name)
        sys.path[:0] = [str(run), str(asr)]
        os.chdir(run)
        paths = path46.locate(root,sources,asr,bundle,files,libs)
        os.chdir(folder)
    else:
        with serve.runtime(sources,asr,run):
            paths = path46.locate(root,sources,asr,bundle,files,libs)
    require(len(paths["source_map"])==22 and len(paths["native"])==3, "unexpected DHI parent")
    # Exercise the real parent order planner, including languages outside the
    # five-language historical schedule and an independent one-item remainder.
    wave = bound.data.warm[0]
    import wave as wav
    audio = folder/"clip.wav"
    with wav.open(str(audio),"wb") as f:
        f.setparams((1,2,16000,0,"NONE","NONE"))
        f.writeframes(wave.pcm)
    manifest = folder/"manifest.jsonl"
    ranks = {lang:batch.RANK.get(lang,3+i) for i,lang in enumerate(bound.langs)}
    with _bindings(batch, LANGS=bound.langs, RANK=ranks):
        manifest.write_text("".join(json.dumps(dict(request_id=str(i), path=audio.name,
            language=bound.langs[i%len(bound.langs)]))+"\n" for i in range(201)),encoding="utf8")
        rows, _, widths, items=planner807.plan(batch,manifest,True,1)
        require(len(items)==len(rows)==201 and len(widths)==1 and
                set(x.lang for x in items)==set(bound.langs),"missing batch language or row")
    require("torch" not in sys.modules and "torch_npu" not in sys.modules,"unexpected device stack")
    return dict(parent_sources=len(paths["source_map"]),library_pins=paths["native"],
                languages=list(bound.langs),header_rows=len(items),batch_bands=widths)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registered",type=Path,required=True)
    p.add_argument("--expect-id",required=True)
    p.add_argument("--calibration",type=Path,required=True)
    a=p.parse_args()
    require(__debug__,"checks require assertions")
    card,snap=verify(a.registered,a.expect_id)
    output={"model":card["model_id"],"device_verified":False}
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp).resolve()
        with isolated(), Performance(card,snap,folder/"stream",a.calibration,"short144").scope() as bound:
            output["short144"]=streaming(bound)
        with isolated(), Performance(card,snap,folder/"batch",a.calibration,"fast").scope() as bound:
            output["DHI"]=offline(bound,folder)
    print(json.dumps(output,sort_keys=True))


if __name__=="__main__":
    main()
