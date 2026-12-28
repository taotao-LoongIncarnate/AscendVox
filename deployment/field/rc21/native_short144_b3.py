#!/usr/bin/env python3
"""Optional short144 acceleration for registered Large-v3 on pinned Direct builds and one 910B3.

Use through 'bash ascendvox.sh direct python -- ./native_short144_b3.py --variant pipe20-vec40 ...'.
Local inputs only. Preserve the private run directory, including failed trials.
"""
from __future__ import annotations
import argparse
from contextlib import closing, contextmanager, nullcontext
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
from typing import NamedTuple

RELEASE = "2026.12.26-rc2.1"
APP_PIN = "ee5a06221b86c1ad5958473de37f17712c769d4de3680a13f8bf8ef344438fb6"
VALIDATION_PIN = "a4888ea85e2f219954d2d815a40ae73d7d0d2e5b1b9b6b76f6ee7cf1a9788f16"
ROUTE = "W_stage,D"
stop_requested = False

# Built-in byte-preserving line edits. Both ends are content-pinned.
# Indices use half-open ranges in the verified, unmodified files.
SHARED = {
    'extra.py': (
        '70d357026d4637302ffa5b7adcfc5087553770f10e04d58f4fb82a29098e91f8',
        '07b5d1a54950d7d0ecc7125d34eb930b659eb924f4c0352cc94a658617dec0c4',
        (
            (97, 98, "        self_attention='mode1',cross_attention='dk',vector_blocks=40,sa_asc_sha256='edf868b70f7bbb0ec7f3c95ba1a735f944c40f37d1aa233eec9c57ccb15bec6a')\n"),
        )),
    'ffbank20.py': (
        'bdd8da8e189643928730ed26efb0d6d6da2551a6b129e950d42aafd917a182a9',
        '25630f8b006141c0e730ef825f5c27f8411f476568eeeaf3ff78a63656d7b610',
        (
            (72, 73, ''),
            (74, 78, '                    p.w=dev(stripes(q,256))\n                    p.bias=dev(bias)\n                    p.scale=k.nd(tn.npu_trans_quant_param(dev(scale)))\n                    assert p.w.shape[0]==20 and p.scale.dtype==t.int64 and p.scale.numel()==5120\n'),
            (85, 86, "        stats['ff20']=dict(fc1_stripes=[20,256],control='WC19b fp16',variant=mode,excluded_edges=skip,\n"),
            (105, 106, '                       y.data_ptr(),m,1280,5120,2)\n'),
        )),
    'qbank21.py': (
        'f7f6192b6e445cd9603c6d8700e7f37b9505c0ac68fdb16a65dfbcddb9cbe3d9',
        'aae40e5a6a483ac36118fb8ec107ca4cc8b289920ce11c852597423925378af9',
        (
            (76, 77, '        return Obj(g=self.dev(p.g),b=self.dev(p.b),w=self.dev(stripes(p.w,192 if s is not None else 160)),\n'),
            (95, 95, '        assert (p.scale is not None)==quant and p.w.shape[0]==(20 if quant else 24)\n'),
            (97, 98, '                p.scale.data_ptr() if quant else 0,y.data_ptr(),m,1280,3840,2 if quant else 0)\n'),
            (136, 137, "        stats['q21']=dict(qkv_stripes=[20,192],layers=plan,widths=sorted(self.widths),mode=os.getenv('Q21_MODE','all'),\n"),
        )),
    'sa.asc': (
        '8fbf20c9e75c5cbdd3e8ac6e4bb357861ac6473d4dc71f7b8f140cf50d21a89b',
        'edf868b70f7bbb0ec7f3c95ba1a735f944c40f37d1aa233eec9c57ccb15bec6a',
        (
            (0, 1, '// Fused single-token self-attention for Whisper-large-v3. Ascend 910B3, 40 AIV.\n'),
            (73, 74, '  int blocks=b*20<40?b*20:40;\n'),
            (172, 173, '    int blocks=b*20<40?b*20:40;\n'),
            (281, 282, '    if(m)movek9_kv<<<40,nullptr,stream>>>(table,take,raw,n,m,valid,frames,si,di);\n'),
            (505, 506, '        int blocks=size*20<40?size*20:40;\n'),
            (579, 580, '    int blocks=b*n*20<40?b*n*20:40;\n'),
        )),
}
CUBE = {
    'cube19.asc': (
        '8b4b4ffb3bf37f58a7f190b87ed6b7f733df407a385795fa1c189e631f0efe4e',
        '357d76612b45b09322cc3da5f413d83d2007efc280b9ee721668b92860c930ad',
        (
            (131, 131, '// Registered 910B3 short decoder: one exact N stripe per Cube core.\n// Mode 2 uses its own N-packed INT8 weights. K, accumulation order, bias and\n// dequantization are unchanged. Modes 0/1 retain the original packing ABI.\nextern "C" __global__ __aicore__ void up_q19_b3(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR s,GM_ADDR y,int m){\n    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n    c19::run<int8_t,int32_t,1280,5120,256,128,2>(x,w,b,s,y,m);\n}\n\nextern "C" __global__ __aicore__ void qkv_q19_b3(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR s,GM_ADDR y,int m){\n    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n    c19::run<int8_t,int32_t,1280,3840,192,160,2>(x,w,b,s,y,m);\n}\n\n'),
            (132, 133, '    if(!stream||!x||!w||!b||!y||m<1||m>16||mode<0||mode>2||(mode&&!s))return 1;\n    if(mode==2){\n        if(k==1280&&n==5120){up_q19_b3<<<20,nullptr,stream>>>(x,w,b,s,y,m);}\n        else if(k==1280&&n==3840){qkv_q19_b3<<<20,nullptr,stream>>>(x,w,b,s,y,m);}\n        else return 2;\n        return 0;\n    }\n'),
        )),
}
PIPE = {
    'cube19.asc': (
        '8b4b4ffb3bf37f58a7f190b87ed6b7f733df407a385795fa1c189e631f0efe4e',
        'b13c0986dd70d2cd564e5c9f141b7f222b10a9b626fe2dfe62a74d362f943f96',
        (
            (0, 2, '// One output stripe per Cube. On the 20-stripe K1280 fast paths, keep\n// the complete activation in L0A and stage four weight tiles through L1.\n// K order and Mmad grouping match the two-ticket projection.\n'),
            (5, 6, 'template<class T,class A,int K,int N,int C,int DK,int DB,bool HOLD=false>\n'),
            (10, 10, '    constexpr int DEPTH=HOLD?4:2;\n    static_assert(!HOLD || (K==1280 && TILES>=DEPTH && K/LANES<=255 && KA*E<=65536), "L0A");\n    static_assert((KA+DEPTH*BK)*E+C*4+(E==1?C*8:0)<=512*1024, "L1");\n'),
            (16, 17, '    TQue<TPosition::B1,DEPTH> qw;\n'),
            (23, 25, '    if constexpr(HOLD)pipe.InitBuffer(ua,1,KA*E);\n    else pipe.InitBuffer(ua,DB,DK*16*E);\n    pipe.InitBuffer(qw,DEPTH,BK*E);\n'),
            (34, 34, '    if constexpr(HOLD)W.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);\n'),
            (46, 47, '    for(int t=0;t<DEPTH-1;++t){\n        auto w0=qw.template AllocTensor<T>();\n        DataCopy(w0,W[i*C*K+t*BK],BK);qw.template EnQue<T>(w0);\n    }\n'),
            (54, 55, '    la.startIndex=0;la.repeatTimes=(HOLD?K:DK)/LANES;la.srcStride=1;la.dstGap=0;la.ifTranspose=false;\n'),
            (58, 58, '    LocalTensor<T> whole;\n    if constexpr(HOLD){\n        auto a2=ua.AllocTensor<T>();\n        LoadData(a2,tx,la);ua.EnQue<T>(a2);\n        whole=ua.DeQue<T>();\n    }\n'),
            (59, 62, '        const int t=j+DEPTH-1;\n        if(t<TILES){\n            auto wj=qw.template AllocTensor<T>();\n            DataCopy(wj,W[i*C*K+t*BK],BK);qw.template EnQue<T>(wj);\n'),
            (63, 66, '        if constexpr(!HOLD){\n            auto a2=ua.AllocTensor<T>();\n            LoadData(a2,tx[j*16*DK],la);ua.EnQue<T>(a2);\n        }\n        auto w1=qw.template DeQue<T>();\n'),
            (69, 70, '        LocalTensor<T> left;\n        if constexpr(HOLD)left=whole[j*16*DK];\n        else left=ua.DeQue<T>();\n        auto right=uw.DeQue<T>();\n'),
            (73, 74, '        if constexpr(!HOLD)ua.FreeTensor(left);\n        uw.FreeTensor(right);\n'),
            (87, 87, '    if constexpr(HOLD)ua.FreeTensor(whole);\n'),
            (108, 109, '    c19::run<half,float,1280,1280,64,256,2,true>(x,w,b,s,y,m);\n'),
            (131, 131, '// Registered 910B3 short decoder: one exact N stripe per Cube core.\n// Mode 2 uses its own N-packed INT8 weights. K, accumulation order, bias and\n// dequantization are unchanged. Modes 0/1 retain the original packing ABI.\nextern "C" __global__ __aicore__ void up_q19_b3(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR s,GM_ADDR y,int m){\n    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n    c19::run<int8_t,int32_t,1280,5120,256,128,2,true>(x,w,b,s,y,m);\n}\n\nextern "C" __global__ __aicore__ void qkv_q19_b3(GM_ADDR x,GM_ADDR w,GM_ADDR b,GM_ADDR s,GM_ADDR y,int m){\n    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);\n    c19::run<int8_t,int32_t,1280,3840,192,160,2,true>(x,w,b,s,y,m);\n}\n\n'),
            (132, 133, '    if(!stream||!x||!w||!b||!y||m<1||m>16||mode<0||mode>2||(mode&&!s))return 1;\n    if(mode==2){\n        if(k==1280&&n==5120){up_q19_b3<<<20,nullptr,stream>>>(x,w,b,s,y,m);}\n        else if(k==1280&&n==3840){qkv_q19_b3<<<20,nullptr,stream>>>(x,w,b,s,y,m);}\n        else return 2;\n        return 0;\n    }\n'),
        )),
    'cbank19.py': (
        '06c347a70e8780acc989c90621382feb6b52d29366eacaf9934c49575efefd43',
        'a6ed77a20f399ae2c9c8d209a1044572383cbd4f149fd318b15191d66b4ec132',
        (
            (16, 17, "    stats=dict(pipe20=dict(l0a_k=1280, weight_depth=4, bypass_weight_l2=True,\n                           targets=['out_f19','up_q19_b3','qkv_q19_b3']),\n               mask=mask,library=hashlib.sha256(so.read_bytes()).hexdigest(),captures=0,\n"),
        )),
}

WIDE = "pipe20-vec40-wide16"
VARIANTS = {
    'cube20-vec40': dict(
        app='6d1c2b53912401f87e51799eacc2722775f6df0e0bd194d6cf681f0b0a4681b8',
        sources='c17c11bbafc32b298d97a1b0739bc1aca1b8453f89c7f2bb073b4fdda39ac8e6',
        release='e5377eb5196ade5edd1ac41b7ab949176dbd107f3d842d97211f3037937f7082',
        edits=SHARED | CUBE),
    'pipe20-vec40': dict(
        app='92e705e2b194a2c6c76cde6eb74ca22a46e5184498abc612d10e48e2a9d45f0f',
        sources='e01bd7e764c54f2a740a0a84efecf9d4404ba61cd7ba18a6f70a7290030de60d',
        release='65a0a14d0c661c40bf7b6ab26ac1de9f7e531b059f48fa0485eb033fcaaf8b7a',
        edits=SHARED | PIPE),
    WIDE: dict(
        app='b98fe672c89f093173397041f18701aa3141049d2ead4b1234821b7b917b4909',
        sources='0c567ccfb17402e0fbc718b666fc3037dd935d245f9fd5f083842fa912c444fa',
        release='9c7bacd4756e7c665b10d560b2b6a8ef84d130fba28c194642e2bef9f2c320aa',
        edits=SHARED | PIPE),
}


class Build(NamedTuple):
    name: str
    app: str
    validation: str
    sources: str
    direct: str


BASE_LIVE = "e172cf7b8925eef4a1b5310cf483a88a9939e8ca5ba9d04901d1eacb1cc67c59"
RC21 = Build(RELEASE,APP_PIN,VALIDATION_PIN,BASE_LIVE,
    "8e33804a100414143b174cabf282f49a492235c960ce23966f254bf745ff1194")
# This source build already contains the pipe20-vec40 kernels. Its validation
# tree contains a second copy of *its own* application, so pins are paired.
BUILTIN_PIPE = Build("2026.12.27-rc3",
    "22ce72d1692e70885f53a4e78716232f779f068cf09a664e2c15e3395c5bcdaa",
    "b45d05fa942f15eee4c807b703c2adc0a83aa198fbc90bb94d7a489d21585dba",
    VARIANTS["pipe20-vec40"]["sources"],
    "0654b539f271df7124ead3a71c456e509915496f55f0ee58a8f688086d335c3f")
BUILTIN_APPS = {
    "pipe20-vec40": BUILTIN_PIPE.app,
    WIDE: "f8e70eb2f3722175a9f9aba1c161616edf3728c743051b7ded5d962262830224",
}


class Invalid(Exception):
    pass


def check(condition, code):
    if not condition:
        raise Invalid(code)


def running():
    check(not stop_requested, "interrupted")


def interrupted(*_):
    global stop_requested
    stop_requested = True


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, allow_nan=False, sort_keys=True)+"\n")
    tmp.replace(path)


def output(log):
    for line in reversed(log.read_bytes().splitlines()):
        if line.lstrip().startswith(b"{"):
            return json.loads(line)
    raise Invalid("missing_cli_json")


@contextmanager
def ports():
    # Reserve two distinct local ports during preflight. No scan or client connection.
    with socket.socket() as a, socket.socket() as b:
        for s in (a,b):
            s.bind(("127.0.0.1",0))
        yield [a.getsockname()[1],b.getsockname()[1]]


def health(port):
    with closing(http.client.HTTPConnection("127.0.0.1",port,timeout=10)) as conn:
        conn.request("GET","/readyz")
        r = conn.getresponse()
        check(r.status == 200, "listener_not_ready")
        return json.loads(r.read(4 << 20))


def finish(child, grace=240):
    # SIGTERM is the 812 controller's request_drain. Never signal a PID from disk.
    if child.poll() is None:
        child.terminate()
    try:
        return child.wait(timeout=grace)
    except sp.TimeoutExpired:
        if child.poll() is None:
            child.kill()  # last resort for this unreaped Popen child only
        child.wait()
        raise Invalid("own_child_drain_timeout")


def command(argv, env, log, *, allowed=(0,), limit=1200):
    running()
    with log.open("xb") as dest:
        p = sp.Popen(argv, cwd=log.parent, env=env, stdin=sp.DEVNULL,
                     stdout=dest, stderr=sp.STDOUT, start_new_session=True)
        try:
            until = time.monotonic()+limit
            while p.poll() is None:
                running()
                check(time.monotonic()<until,"command_timeout")
                time.sleep(.25)
        finally:
            if p.poll() is None:
                finish(p)
    check(p.returncode in allowed, "exit_"+str(p.returncode))
    running()
    return p.returncode


def build_record(app,variant,base=RC21):
    target=recipe(base,variant)
    verify_copy(app,target["app"],target["sources"])
    live=app/"live812"
    compiled=read(material(live,"built812.json"))
    required={V+name for name in ("libcube19.so","sa.so","libsmallln.so","libqnorm20.so","libgq19.so")}
    required.update(("p778/lib778.so","p778/gate778.json","build802/lib802.so","build802/gate802.json"))
    check(compiled["sources"]==target["sources"] and compiled["arch"]=="dav-2201"
          and compiled["outputs"].keys()==required
          and all(sha(material(live,k))==v for k,v in compiled["outputs"].items()),"wrong_native_build")
    return compiled


def verify_kernel(report,variant,build):
    # Cross-check the loaded libraries, actual packing choices and replay
    # counters from the running owner. Merely selecting a flag is insufficient.
    widths=list(range(9,17)) if variant==WIDE else [10,12,16]
    captures=[0]*17
    for width in widths:
        captures[width]={10:7,12:5}.get(width,1)
    libs=build["outputs"]
    cube,att=report["cube19"],report["ascend_c"]
    ff,q,wide=cube["ff20"],cube["q21"],cube["wide22"]
    check(report["card"]=="910B3" and report["route812"]==ROUTE and report["exact8"]["decoder_graphs"]==109
          and report["parity_count"]==8 and report["warm_count"]==16
          and cube["mask"]==7 and cube["matrices"]==192
          and cube["ff20_binding"]==cube["q21_binding"]==report["registration"]["calibration_key"]
          and ff["variant"]=="both" and ff["layer_indices"]==list(range(32))
          and q["mode"]=="all" and q["layers"]==list(range(1,32))
          and ff["fc1_stripes"]==[20,256] and q["qkv_stripes"]==[20,192]
          and wide["vector_blocks"]==40 and wide["widths"]==widths
          and q["widths"]==list(range(1,9))+widths and wide["captures"]==captures,
          "wrong_kernel_geometry")
    check(cube["library"]==ff["hashes"]["libcube19.so"]==q["hashes"]["libcube19.so"]==libs[V+"libcube19.so"]
          and q["hashes"]["qbank21.py"]==SHARED["qbank21.py"][1]
          and att["sa.asc"]==wide["sa_asc_sha256"]==SHARED["sa.asc"][1]
          and att["sa.so"]==libs[V+"sa.so"],"wrong_loaded_kernel")
    if variant in ("pipe20-vec40",WIDE):
        check(cube.get("pipe20")==dict(l0a_k=1280,weight_depth=4,bypass_weight_l2=True,
              targets=["out_f19","up_q19_b3","qkv_q19_b3"]),"wrong_weight_pipeline")
    else:
        check("pipe20" not in cube,"unexpected_weight_pipeline")
    small,large=q["replays"],wide["replays"]
    check(len(small)==9 and len(large)==17 and all(type(x) is int and x>=0 for x in small+large)
          and small[0]==0 and all(not x for i,x in enumerate(large) if i not in wide["widths"]),
          "invalid_kernel_counters")
    if variant==WIDE:
        # One initial poll per batch and one poll per incremental decoder step.
        check(sum(small)+sum(large)==report["over18"]["poll19"]-report["stats"].get("batches",0),
              "uncovered_incremental_steps")
    return sum(small),sum(large)


def ready(live, child, plan, pair, inventory, variant, build):
    start, local, reg = (read(live/name) for name in ("start.json","ready.json","performance-ready.json"))
    loaded, meta, fit = (read(live/name) for name in ("loaded.json","metadata.json","performance-calibration.json"))
    check(start["pid"] == child.pid and child.poll() is None and start["ports"] == pair
          and start["model_id"] == plan["model_id"] and start["route"] == ROUTE
          and start["model"] == plan["weights_sha256"] and start["calibration"] == plan["calibration_inputs"],
          "wrong_child")
    check(reg["native_ready"] is True and reg["profile"] == "short144"
          and all(reg[k]==plan[k] for k in ("model_id","weights_sha256","route","graph_key","calibration_inputs"))
          and fit["calibration_key"] == reg["calibration_key"] and fit["graph_key"] == plan["graph_key"]
          and fit["inputs"] == plan["calibration_inputs"] and loaded["model_id"] == plan["model_id"]
          and loaded["device"]=="npu" and loaded["dtype"]=="float16"
          and meta["runtime"]["code_sha256"]==inventory and meta["runtime"]["libraries"]==build["outputs"],
          "wrong_registration")
    for port in (None,*pair):
        check(child.poll() is None, "service_exited")
        r = local if port is None else health(port)
        check(r["state"]=="ready" and r["run_id"]==local["run_id"] and r["ports812"]==pair
              and r["registration"]==reg and r["card"]=="910B3" and not r.get("simulation")
              and r["model"]==plan["model_id"] and r["route812"]==ROUTE
              and r["batch_limit"]==16 and r["exact8"]["decoder_graphs"]==109
              and r["queue"]==r["outstanding"]==r["stats"].get("admitted",0)==0
              and r["backend_active"] is False, "wrong_live_listener")
        check(verify_kernel(r,variant,build)==(0,0),"service_not_idle")
    return [local["run_id"],reg["cache_key"],reg["calibration_key"]]


def drained(live, owner):
    exit_info = read(live/"exit.json")
    summary = read(live/"state/session/summary.json")
    end = summary["final_health"]
    check(exit_info["drained"] is exit_info["ready"] is True and exit_info["route"]==ROUTE
          and summary["state"]=="service_stopped" and end["state"]=="stopping"
          and end["run_id"]==summary["run_id"]==owner[0] and end["backend_active"] is False
          and end["queue"]==end["outstanding"]==0 and end["shapes"]["roots"]==[]
          and end["shapes"]["graph_slots"]==end["shapes"]["bank_graphs"]==0
          and end["registration"]==read(live/"performance-ready.json"),"unclean_drain")
    return end


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--variant",choices=tuple(VARIANTS),required=True,help="select an embedded 910B3 kernel configuration")
    p.add_argument("--registered",type=Path,required=True,help="directory returned by Direct register")
    p.add_argument("--expect-id",required=True,help="full registered model ID")
    p.add_argument("--calibration-manifest",type=Path,required=True,help="label-free calibration order, at least 44 distinct clips")
    p.add_argument("--manifest",type=Path,required=True,help="separate 2–4 s WAV order with explicit languages")
    p.add_argument("--references",type=Path,required=True,help="matching JSONL references")
    p.add_argument("--native-run",type=Path,help="same-build full-window plain eager B1 order, otherwise collect it automatically")
    p.add_argument("--run",type=Path,required=True,help="new private directory outside the installation and models")
    p.add_argument("--lanes",type=int,default=144,help="even active stream count, 2–256")
    p.add_argument("--seconds",type=int,default=300,help="30–3600 seconds in multiples of 30")
    p.add_argument("--seed",type=int,default=1217)
    p.add_argument("--check",action="store_true",help="files and schedule only, no native build, inference or replay")
    a=p.parse_args(argv)
    check(2<=a.lanes<=256 and not a.lanes%2 and 30<=a.seconds<=3600 and not a.seconds%30,"invalid_workload")
    check(re.fullmatch(r"lv3-[0-9a-f]{64}",a.expect_id),"need_full_large_v3_model_id")
    return a


def direct():
    # Direct has already verified the distribution and installed payload, checked
    # the idle card and retained its command lock across exec into this venv.
    py=Path(sys.executable)
    root=Path(sys.prefix).resolve().parent
    check(sys.version_info[:2]==(3,11) and __debug__ and sys.flags.safe_path and sys.dont_write_bytecode
          and py==root/"python/bin/python" and sys.prefix!=sys.base_prefix
          and os.environ.get("PYTHONPATH")==str(root/"app"),"use_direct_python")
    base=identify(sha(root/"app/SHA256SUMS"),sha(root/"validation/SHA256SUMS"),
                  os.environ.get("ASCENDVOX_RELEASE_SHA256"))
    return root,py,base


V = "c288/engine/b2_round2/v11/"
LIVE_MANIFEST = "live812/sources812.sha256"


def identify(app,validation,direct):
    for base in (RC21,BUILTIN_PIPE):
        if (app,validation,direct)==(base.app,base.validation,base.direct):
            return base
    raise Invalid("wrong_direct_release")


def recipe(base,variant):
    check(variant in VARIANTS,"unknown_variant")
    if base==RC21:
        return VARIANTS[variant]
    check(base==BUILTIN_PIPE and variant in BUILTIN_APPS,"variant_unavailable_for_build")
    return dict(VARIANTS[variant],app=BUILTIN_APPS[variant],edits={})


def digest(data):
    return hashlib.sha256(data).hexdigest()


def material(folder, name):
    path=folder/name
    check(path.is_relative_to(folder) and path.resolve(strict=True)==path and path.is_file(),
          "missing_or_linked_application_material")
    return path


def checked_files(folder, name, expected):
    # Trust the entries only after checking the complete inventory.
    raw=material(folder,name).read_bytes()
    check(digest(raw)==expected,"wrong_inventory")
    files={}
    for line in raw.decode("ascii").splitlines():
        pin,rel=line.split("  ",1)
        check(rel not in files and sha(material(folder,rel))==pin,"source_file_mismatch")
        files[rel]=pin
    return files


def verify_copy(app, inventory, sources):
    files=checked_files(app,"SHA256SUMS",inventory)
    live=checked_files(app/"live812","sources812.sha256",sources)
    check(files[LIVE_MANIFEST]==sources==read(app/"release.json")["registration"]["sources812"]
          and all(files["live812/"+k]==v for k,v in live.items()),"runtime_source_mismatch")
    return files,live


def stage_app(source,work,base=RC21):
    files,_=verify_copy(source,base.app,base.sources)
    work.mkdir(mode=0o700)
    for name,pin in (files | {"SHA256SUMS":base.app}).items():
        target=work/name
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with material(source,name).open("rb") as src,target.open("xb") as dst:
            shutil.copyfileobj(src,dst)
        check(sha(target)==pin,"private_copy_mismatch")


def configure_variant(app,variant,base=RC21):
    # Only the per-run copy reaches this function. No paths, patches, tools or
    # code are read from a user-supplied configuration or external overlay.
    target=recipe(base,variant)
    files,live=verify_copy(app,base.app,base.sources)
    updated={}
    records={}
    def change(name,raw,before,after):
        path=material(app,name)
        original=base.app if name=="SHA256SUMS" else files[name]
        check(name not in updated and original==before==sha(path) and digest(raw)==after
              and before!=after and path.stat().st_nlink==1,"unexpected_variant_material")
        updated[name]=raw
        records[name]=dict(before=before,after=after)
    for item,(before,after,edits) in target["edits"].items():
        rel="live812/"+V+item
        lines=material(app,rel).read_bytes().splitlines(keepends=True)
        for start,stop,text in reversed(edits):
            lines[start:stop]=[text.encode("utf-8")]
        changed=b"".join(lines)
        change(rel,changed,before,after)
        if item=="cube19.asc":
            change(item,changed,before,after)
    if variant==WIDE:
        # Only these two settings change relative to pipe20-vec40. Keep the
        # seed, calibration, graph slots, kernel implementation and clock.
        name="live812/settings812.json"
        settings=read(material(app,name))
        settings["Q21_WIDTHS"]=",".join(map(str,range(1,17)))
        settings["WIDE22"]=",".join(map(str,range(9,17)))
        change(name,(json.dumps(settings,indent=2,sort_keys=True)+"\n").encode(),
               "d14310f13f5969a73fc83bfaac2aa31f73fa4b661bc3a27e5403d17d1e2efe49",
               "f9c52a4d609a993576158e39590afb3b45b431cbe9c495a2c2f3f79ca90fac20")
    def listing(rows,prefix=""):
        return "".join(records.get(prefix+k,{}).get("after",h)+"  "+k+"\n"
                       for k,h in rows.items()).encode("ascii")
    if updated:
        change(LIVE_MANIFEST,listing(live,"live812/"),base.sources,target["sources"])
        name="release.json"
        raw=material(app,name).read_bytes().replace(base.sources.encode(),target["sources"].encode())
        change(name,raw,files[name],target["release"])
        change("SHA256SUMS",listing(files),base.app,target["app"])
    # All edits, including both new inventories, must match before the first write.
    for name,raw in updated.items():
        path=material(app,name)
        with path.open("r+b") as stream:
            check(os.fstat(stream.fileno()).st_nlink==1 and
                  digest(stream.read())==records[name]["before"],"private_file_changed")
            stream.seek(0)
            stream.write(raw)
            stream.truncate()
        check(sha(path)==records[name]["after"],"variant_write_failed")
    actual,_=verify_copy(app,target["app"],target["sources"])
    check(actual.keys()==files.keys(),"unexpected_file_set")
    return dict(release=base.name,variant=variant,base_app_sha256=base.app,app_sha256=target["app"],
                sources_sha256=target["sources"],files=records)


def inputs(a,root):
    for key in ("registered","manifest","calibration_manifest","references","native_run"):
        path=getattr(a,key)
        if path is not None:
            check(not path.expanduser().is_symlink(),"linked_input")
            setattr(a,key,path.expanduser().resolve(strict=True))
    check(a.registered.is_dir() and a.registered.name==a.expect_id,"registration_id_mismatch")
    check(all(p.is_file() for p in (a.manifest,a.calibration_manifest,a.references))
          and a.manifest!=a.calibration_manifest,"need_distinct_orders")
    out=a.run.expanduser().absolute()
    check(out==out.resolve() and not out.is_symlink() and ":" not in str(out)
          and not any(out.is_relative_to(p) for p in (root,a.registered,a.native_run) if p),
          "unsafe_output")
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    return out


def environment(py,app):
    # prepare812.sh invokes 'python'. Use the same venv, including the kit's
    # dependencies and supplied CANN paths. All imports resolve to this copy.
    env=os.environ.copy()
    for k in ("PYTHONOPTIMIZE","PYTHONHOME","PYTHONSAFEPATH","PYTHONPYCACHEPREFIX",
              "ASCENDVOX_EAGER_FRONTEND","ASCENDVOX_DUAL_SHORT_CONNECTIONS","W5_WAIT_MS",
              "LABELS","JOBS","MANIFEST","REFERENCES","CAL","NATIVE_RUN"):
        env.pop(k,None)
    env.update(PYTHONPATH=str(app),PATH=str(py.parent)+os.pathsep+env["PATH"],
               PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",HF_DATASETS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false")
    return env


def native_summary(folder,model,weights,count,base=RC21):
    summary=read(folder/"summary.json")
    meta=read(folder/"metadata.json")
    live=read(folder/"loaded.json")
    plan=summary["execution_plan"]
    check(summary["stopped_cleanly"] is True and summary["plain_eager"] is True
          and summary["engine"]=="eager" and summary["model"]==live["model_id"]==model
          and meta["runtime"]["code_sha256"]==base.app and summary["bound_model"]==live
          and plan["weights_sha256"]==weights and plan.get("batch_size",1)==1
          and plan["eager_frontend"]=="full" and not any(k in plan for k in ("encoder_trial","decoder_trial","short_window"))
          and len(summary["orders"])==1 and summary["orders"][0]["count"]==count
          and summary["orders"][0]["policy"]=="serial" and not summary["orders"][0]["failed"],
          "need_matched_plain_eager_B1")
    return live["probe_sha256"],sha(folder/"outputs/000.jsonl")


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def match(plan,files,frozen,native_pin):
    clip_id=identity([(x["language"],x["samples"],x["pcm_sha256"]) for x in frozen["clips"]])
    check(plan.pop("check")=="plan_only" and all(plan[k]==files[k] for k in
          ("model_id","weights_sha256","graph_key","route")) and plan["calibration_inputs"]==files["calibration"]
          and plan["native"] is (native_pin is not None) and plan["native_sha256"]==native_pin
          and plan["unique_inputs"]==len(frozen["clips"]) and plan["inputs_sha256"]==clip_id
          and plan["labels"] is True and plan["labels_sha256"]==frozen["labels_sha256"]
          and all(plan[k]==frozen["workload"][k] for k in
                  ("seed","seconds","driver","lanes","planned","schedule_sha256")),"wrong_plan")


def idle():
    # Driver process counters can outlive the automatic reference briefly.
    # Never stop a foreign process or skip the engine's own exclusive check.
    until=time.monotonic()+120
    seen=0
    while time.monotonic()<until:
        running()
        info=sp.check_output(["npu-smi","info"],text=True,timeout=25,stderr=sp.DEVNULL)
        check(info.count("910B3")==1 and re.search(r"910B3.*OK",info),"single_healthy_910B3_required")
        seen=seen+1 if "No running processes found" in info else 0
        if seen>=3:
            return
        time.sleep(2)
    raise Invalid("device_busy")


def review(folder,owner,plan,rc,stats):
    r=read(folder/"replay.json")
    check(read(folder/"plan.json")==plan and all(r[k]==v for k,v in plan.items())
          and r["requests"]==plan["planned"] and r["owner"]==owner
          and r["simulation"] is False and r["reported_card"]=="910B3" and r["owner_check"]=="ok"
          and r["backend_drain_checked"] is True and r["trace_sha256"]==sha(folder/"events.jsonl")
          and r["timing_pass"] is (rc==0) and r["quality_approved"] is False,"incomplete_replay")
    check(r["server_counts"] and all(v==stats.get(k,0) for k,v in r["server_counts"].items()),
          "server_counters_changed")
    if not rc:
        check(r["accounting_check"]=="ok" and not r["failures"]
              and r["reused"]==stats["admitted"]==stats["http_200"]==r["requests"]
              and r["paired_pass"]==r["paired_total"]==plan["seconds"]//30,"unconfirmed_pass")
    return r


def lane_summary(frozen,audit,raw):
    # The Direct kit's verified pure-Python schedule includes partial turns at
    # both ends. Use the scheduled first cut, even when the first reply is empty.
    from benchmarks.replay import schedule
    plan=frozen["workload"]
    total=plan["lanes"]
    events=schedule([clip["samples"] for clip in frozen["clips"]],total,plan["seconds"],plan["seed"])
    check(len(events)==plan["planned"] and
          digest(json.dumps(events,ensure_ascii=False,sort_keys=True).encode())==plan["schedule_sha256"],
          "schedule_changed")
    starts={}
    groups=[([],[],[]) for _ in range(total)]
    incomplete=set()
    with (audit/"events.jsonl").open("rb") as stream:
        for i,(event,line) in enumerate(zip(events,stream,strict=True)):
            due,side,lane,turn,_,_,first,final=event
            row=json.loads(line)
            check(row["i"]==i,"event_order_mismatch")
            index=2*lane+side
            key=index,turn
            if first:
                starts[key]=due
            if row["error"] or not row["reused"]:
                incomplete.add(index)
            if row["error"]:
                continue
            end=round(row["end_s"]*1e9)
            delta=(end-round(due*1e9))/1e6
            if first:
                groups[index][0].append(delta)
            if key in starts and row["nonempty"]:
                groups[index][1].append((end-round(starts.pop(key)*1e9))/1e6)
            if final:
                groups[index][2].append(delta)
    check(len(starts)==raw["first_without_observed_text"],"visible_count_mismatch")
    incomplete.update(index for index,_ in starts)
    worst={}
    fail=set(incomplete)
    undersampled=set()
    for k,(metric,limit) in enumerate((("first",120),("first_nonempty",120),("final",200))):
        values=[]
        for i,group in enumerate(groups):
            obs=group[k]
            if len(obs)<20:
                undersampled.add(i)
            if not obs:
                fail.add(i)
                continue
            q=sorted(obs)[len(obs)-len(obs)//20-1]
            if q>limit:
                fail.add(i)
            values.append(q)
        worst[metric]=max(values,default=None)
    return dict(total=total,p95_pass=total-len(fail),incomplete=len(incomplete),
                under_20=len(undersampled),worst_observed_p95_ms=worst)


def execute(a,root,py,out,state,base=RC21):
    app=out/"app"
    cal=out/"calibration"
    native=a.native_run or out/"native"
    replay=out/"replay"
    live=out/"service"
    env=environment(py,app)
    cli=[py,"-Bu",app/"asr.py"]
    bench=[py,"-IBu",root/"validation/tools/whisper_bench.py","--app",app]
    ident=["--registered",a.registered,"--expect-id",a.expect_id]
    recordings=["--manifest",a.manifest,"--references",a.references]
    settings=["--lanes",str(a.lanes),"--seconds",str(a.seconds),"--seed",str(a.seed),"--driver","threads"]
    target=recipe(base,a.variant)
    state.update(release=base.name,variant=a.variant,base_app_sha256=base.app,
                 validation_sha256=base.validation,direct_sha256=base.direct,
                 model_id=a.expect_id,kernel_verified=False,
                 script_sha256=sha(Path(__file__)),route=ROUTE,lanes=a.lanes,seconds=a.seconds,seed=a.seed,
                 check_only=a.check,quality_approved=False)
    def mark(step):
        running()
        state["stage"]=step
        save(out/"status.json",state)
        print(step,file=sys.stderr,flush=True)
    def invoke(step,argv,*,allowed=(0,),limit=1200):
        mark(step)
        return command(argv,env,out/(step+".log"),allowed=allowed,limit=limit)
    mark("private_copy")
    stage_app(root/"app",app,base)
    invoke("freeze",[*bench,"freeze",*ident,*recordings,*settings,
                     "--corpus","development","--output",out/"plan"])
    frozen=read(out/"plan/plan.json")
    check(frozen["origin"]["model_id"]==a.expect_id and frozen["labels_sha256"]==sha(a.references),
          "wrong_reference_plan")
    pcm={c["request_id"]:c["pcm_sha256"] for c in frozen["clips"]}
    with a.references.open("rb") as rows:
        for line in rows:
            label=json.loads(line)
            check("pcm_sha256" not in label or label["pcm_sha256"]==pcm[label["request_id"]],
                  "reference_pcm_mismatch")
    state.update(plan_id=frozen["plan_id"],weights_sha256=frozen["origin"]["files"]["model.safetensors"])
    invoke("calibration",[*cli,"prepare-calibration",*ident,"--manifest",a.calibration_manifest,"--run",cal])
    data=read(cal/"calibration_data.json")
    check(data["prepared_for"]==a.expect_id and data["roles"]=={"warm":16,"parity":8,"fc1":20},
          "wrong_calibration")
    # Offline checks only parse the pair. They never bind or contact either port.
    with (nullcontext([18080,18081]) if a.check else ports()) as pair:
        common=[*ident,"--calibration",cal,"--ports",*map(str,pair)]
        server=[*cli,"online","--profile","short144",*common]
        client=[*cli,"replay-registered",*common,*recordings,*settings]
        native_pin=probe=None
        if not a.check:
            check(all(shutil.which(tool,path=env["PATH"]) for tool in ("bash","bisheng","nm")),
                  "CANN_compiler_or_nm_missing")
        if not a.check and not a.native_run:
            # Exercise the official unmodified private copy for the control.
            invoke("base_check",[*server,"--check","--run",out/"base-files"])
            control=output(out/"base_check.log")
            check(control["sources"]==base.sources and control["model_id"]==a.expect_id
                  and control["weights_sha256"]==state["weights_sha256"],"wrong_base_preflight")
            invoke("native",[*cli,"offline",*ident,"--device","910B3","--engine","eager","--batch-size","1",
                             "--manifest",a.manifest,"--run",native],limit=7200)
        mark("configure_variant")
        changes=configure_variant(app,a.variant,base)
        save(out/"variant.json",changes)
        state.update(variant_sha256=sha(out/"variant.json"),app_sha256=target["app"],
                     sources_sha256=target["sources"],changed_files=len(changes["files"]))
        invoke("files_only",[*server,"--check","--run",out/"files"])
        files=output(out/"files_only.log")
        check(files["check"]=="files_only" and files["device_verified"] is files["calibrated"] is False
              and files["weights_sha256"]==state["weights_sha256"] and files["model_id"]==a.expect_id
              and files["profile"]=="short144" and files["route"]==ROUTE
              and files["calibration"]==data["sha256"] and (files["parity"],files["warm"],files["fc1"])==(8,16,20),
              "wrong_short144_profile")
        check(files["sources"]==target["sources"],"wrong_variant_preflight")
        if not a.check and not a.native_run:
            check({k:v for k,v in files.items() if k!="sources"}==
                  {k:v for k,v in control.items() if k!="sources"},"control_or_calibration_changed")
        if a.native_run or not a.check:
            probe,native_pin=native_summary(native,a.expect_id,files["weights_sha256"],len(frozen["clips"]),base)
            state["reference_device"]=read(native/"loaded.json")["device"]
            check(state["reference_device"] in ("npu","cpu"),"unknown_reference_device")
            client+=["--native-run",native]
        invoke("plan_only",[*client,"--plan-only","--run",out/"plan-check"])
        plan=output(out/"plan_only.log")
        match(plan,files,frozen,native_pin)
        state.update(planned=plan["planned"],unique_inputs=plan["unique_inputs"],
                     schedule_sha256=plan["schedule_sha256"],calibration_sha256=data["sha256"],
                     native_sha256=native_pin)
        if a.check:
            mark("preflight_only")
            return 0
        started=time.monotonic()
        invoke("prepare_812",[py,"-Bu",app/"launcher.py","prepare","short144"],limit=1800)
        state["prepare_seconds"]=round(time.monotonic()-started,3)
        build=app/"live812/built812.json"
        compiled=build_record(app,a.variant,base)
        state.update(build_sha256=sha(build))
    mark("waiting_for_idle")
    idle()
    mark("startup")
    started=time.monotonic()
    owner=None
    with (out/"service.log").open("xb") as log:
        child=sp.Popen([*server,"--run",live],cwd=out,env=env,stdin=sp.DEVNULL,
                       stdout=log,stderr=sp.STDOUT,start_new_session=True)
        try:
            until=time.monotonic()+1800
            while not (live/"ready.json").is_file():
                running()
                check(child.poll() is None and time.monotonic()<until,"no_service_ready")
                time.sleep(.5)
            running()
            owner=ready(live,child,plan,pair,target["app"],a.variant,compiled)
            state["owner_ready_seconds"]=round(time.monotonic()-started,3)
            check(read(live/"loaded.json")["probe_sha256"]==probe,"different_weights_in_memory")
            rc=invoke("replay",[*client,"--run",replay],allowed=(0,2),limit=a.seconds+1200)
            state["replay_exit"]=rc
            check(child.poll() is None,"owner_lost")
        finally:
            state["service_exit"]=finish(child)
            if owner is not None and state["service_exit"]==0:
                final_health=drained(live,owner)
                stats=final_health["stats"]
                state["drained"]=True
    mark("verify_replay")
    check(state["service_exit"]==0 and state.get("drained"),"unclean_shutdown")
    small,wide=verify_kernel(final_health,a.variant,compiled)
    check(build_record(app,a.variant,base)==compiled and sha(build)==state["build_sha256"]
          and read(live/"metadata.json")["runtime"]["code_sha256"]==target["app"],"build_changed")
    libs=compiled["outputs"]
    state.update(kernel_verified=True,graph_replays=small+wide,accelerated_replays_observed=small+wide>0,
                 kernel=dict(cube_blocks=20,vector_block_cap=40,weight_depth=2 if a.variant=="cube20-vec40" else 4,
                             wide_widths=final_health["cube19"]["wide22"]["widths"],
                             incremental_steps=final_health["over18"]["poll19"]-stats.get("batches",0),
                             small_replays=small,wide_replays=wide,
                             cube_sha256=libs[V+"libcube19.so"],attention_sha256=libs[V+"sa.so"]),
                 run_id=owner[0],cache_key=owner[1],calibration_key=owner[2])
    raw=review(replay,owner,plan,rc,stats)
    audit=out/"audit"
    code=invoke("audit",[*bench,"audit","--plan",out/"plan","--registered",a.registered,
                "--calibration",cal,*recordings,"--native-run",native,"--run",replay,
                "--service-run",live,"--output",audit],allowed=(0,2),limit=3600)
    record=output(out/"audit.log")
    observed=read(audit/"review.json")
    check(code==rc and record["failed"] is bool(rc) and record["plan_id"]==state["plan_id"]
          and record["recorded_route"]==ROUTE and observed["timing_pass"] is (not rc)
          and observed["invocation"]["native_sha256"]==native_pin and observed["binding"]["probe_sha256"]==probe
          and raw==read(audit/"replay.json") and sha(audit/"events.jsonl")==raw["trace_sha256"],
          "audit_mismatch")
    state.update(audit_exit=code,timing_pass=not rc,audit_sha256=sha(audit/"review.json"),
                 replay_sha256=sha(replay/"replay.json"),exit_sha256=sha(live/"exit.json"),
                 **{k:raw[k] for k in ("requests","reused","first","first_nonempty","first_without_observed_text",
                    "final","paired_pass","paired_total","on_time_finals","backend_drain_checked","trace_sha256",
                    "accounting_check","owner_check")},failed_requests=sum(raw["failures"].values()),
                 quality=observed["quality"]["overall"],quality_by_language=raw["by_language"],
                 visible_first=observed["visible_first"],visible_windows_pass=observed["visible_pass"],
                 lane_summary=lane_summary(frozen,audit,raw))
    revisions=(observed.get("stability") or {}).get("groups",{}).get("overall",{}).get("words")
    if revisions:
        state["word_stability"]={k:revisions[k] for k in ("complete_turns","stable_turns",
                                "first_stable_p95_ms","preview_turns","first_preview_changed_turns")}
    mark("completed")
    save(out/"result.json",state)
    return rc


def main():
    os.umask(0o077)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupted)
    state={}
    out=None
    try:
        args=parse()
        root,py,base=direct()
        out=inputs(args,root)
        rc=execute(args,root,py,out,state,base)
    except Exception as problem:
        rc=1
        state.update(failure=str(problem) if isinstance(problem,Invalid) else type(problem).__name__)
        if out is not None:
            try:
                save(out/"status.json",state)
            except OSError:
                pass
    print(json.dumps(state,sort_keys=True,allow_nan=False),flush=True)
    return rc


if __name__=="__main__":
    raise SystemExit(main())
