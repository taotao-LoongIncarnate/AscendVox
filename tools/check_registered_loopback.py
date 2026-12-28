"""Real two-port HTTP/SDK transport and planned arrivals, with a simulated owner.

No model forward pass or device use. Do not quote these timings as ASR results.
"""
from __future__ import annotations
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace
import time

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]/"app"
LIVE = APP/"live812"
sys.path[:0] = [str(APP),str(LIVE),str(LIVE/"c288"),str(LIVE/"c288/engine/b2_serve")]
from model_shape import emit, require
from performance import registration
import performance_check as pc
import local_http
import http773
import serve
import transport812
from faster_whisper.ascend import ShortSession, RecognitionError


def allocate():
    with contextlib.ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(2)]
        for s in sockets:
            s.bind(("127.0.0.1",0))
        return [s.getsockname()[1] for s in sockets]


def emulate(ctrl, token):
    while not ctrl.stop.is_set():
        jobs = ctrl.take()
        for row,job in enumerate(jobs):
            job.dispatch8 = time.perf_counter()
            reply = [token]
            ctrl.finish(job,200,language=job.lang,text="fixture",tokens9=reply,token_count=1,
                        eos=True,truncated=False,new_shape=False,wide22=True,cube19=True,w10=True,
                        over18={"mode":"fast"},accepted9=int(list(job.draft9)==reply),
                        fold802=["D",len(jobs),row,-1])


def verify_filters(ports, bound, lang, pcm):
    bad = "lv3-"+"0"*64
    checks = [(409,{"X-Model-Id":bad}), (422,{"X-Language":"not_registered"}),
              (400,{"X-Interim":"9"}), (400,{"X-Draft9":"50257"}),
              (422,{"size":128002})]
    suppressed = [i for i in bound.denied if i < 50257]
    if suppressed:
        checks.append((400,{"X-Draft9":str(min(suppressed))}))
    for port in ports:
        for expected, fields in checks:
            headers = {"Content-Type":"application/octet-stream","X-Model-Id":bound.key,
                       "X-Request-Id":"test", "X-Language":lang, **fields}
            size = headers.pop("size",len(pcm))
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1",port,timeout=8)) as conn:
                conn.request("POST","/v1/transcribe",b"x"*size,headers)
                resp = conn.getresponse()
                resp.read()
                require(resp.status==expected,"incorrect failure response")
        try:
            with ShortSession(port,lang,expected_id=bad) as speaker:
                speaker.feed(pcm,final=True)
        except RecognitionError as e:
            require(e.status==409,"wrong SDK status")
        else:
            raise AssertionError("SDK accepted a different registration")
        with ShortSession(port,lang,expected_id=bound.key) as speaker:
            before = speaker.feed(pcm[:32000])
            after = speaker.feed(pcm[32000:],final=True)
            require(before.text==after.text=="fixture" and not before.final and after.final,"SDK event order")
    return 2*(len(checks)+1)


def routes(ctrl,bound):
    """Exercise the real publish guard for every FC1 and grouped-QKV combination."""
    class Policy:
        registered=True
        switch793="W"
        choice={k:k%2==0 for k in range(1,17)}
        alt18={k:True for k in range(1,17) if k%4<2}
    widths = {}
    for k in range(1,17):
        g18 = k in Policy.alt18
        widths[str(k)] = dict(auto783=Policy.choice[k],use_int8=Policy.choice[k],
                              group18=dict(chosen=g18,auto783=g18))
    ctrl.info.update(model=bound.key,card="910B3",weights_sha256=bound.sha,parity_count=8,
        compact8=dict(decoder_frames=288,static11=dict(widths=widths,calibration_sha256="simulated")),
        exact8=dict(exact=True,decoder_graphs=109),calibration_inputs=bound.data.digest,
        warm_shapes=list(range(1,17)),simulation=True)
    front=SimpleNamespace(ctrl=Policy(),e=None,pending=None,key=lambda i:i,
                          fold802=SimpleNamespace(arm="D",stats={"ready":list(range(3,16))}))
    pipe=SimpleNamespace(front=front,pending=None,arm783="stage",select783=lambda:None)
    def simulated(_engine, selected):
        return dict(model_id=bound.key,weights_sha256=bound.sha,graph_key=bound.plan["graph_key"],
                    native_ready=True,profile=bound.profile,route=bound.route,cache_key="simulated",
                    calibration_key="simulated",calibration_inputs=bound.data.digest,selected=selected)
    bound.ready = simulated
    for w in ("1","7","16"):
        widths[w]["use_int8"] = not widths[w]["use_int8"]
        try:
            transport812.require_routes(ctrl,pipe)
        except RuntimeError as exc:
            require("route drift" in str(exc),"wrong width rejection")
        else:
            raise AssertionError("bad measured route accepted")
        widths[w]["use_int8"] = not widths[w]["use_int8"]
    transport812.require_routes(ctrl,pipe)
    ctrl.status="ready"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registered","calibration","manifest","run"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--expect-id",required=True)
    parser.add_argument("--seconds",type=int,choices=(30,60,120),default=30)
    args=parser.parse_args()
    root=args.run.resolve()
    bound=registration(args.registered,args.expect_id,root,args.calibration,"short144")
    pool=pc.samples(args.manifest.resolve(strict=True),bound)
    ports=allocate()
    os.environ.update(ASR_HTTP773="on",ASR812_PORT_B=str(ports[1]),ASR812_FALLBACK="0",SPEC9_MAX="12")
    cfg=SimpleNamespace(queue_size=128,batch_size=16,wait_ms=0,request_timeout=10.,port=ports[0])
    ctrl=serve.Controller(cfg)
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    events=pc.schedule([r[2] for r in pool],144,args.seconds)
    token=next(i for i in range(250,50257) if i not in bound.denied)
    with bound.scope():
        http773.install(serve)
        routes(ctrl,bound)
        worker=threading.Thread(target=emulate,args=(ctrl,token),daemon=True)
        worker.start()
        try:
            with serve.LocalServer(ctrl,ports[0]) as server:
                thread=threading.Thread(target=server.serve_forever,args=(.1,),daemon=True)
                thread.start()
                try:
                    rid,lang,n,payload=pool[0]
                    negative=verify_filters(ports,bound,lang,payload[n][0])
                    snap=(ctrl.run_id,"simulated","simulated")
                    rows=pc.replay(events,pool,bound,ports,144,snap)
                    result=pc.metrics(events,rows,pool,args.seconds,{}, {})
                    for port in ports:
                        with contextlib.closing(http.client.HTTPConnection("127.0.0.1",port,timeout=10)) as conn:
                            require(pc.health(conn,bound,ports,True)==snap,"owner changed")
                finally:
                    server.shutdown()
                    thread.join()
        finally:
            with ctrl.gate:
                ctrl.stop.set()
                ctrl.gate.notify_all()
            worker.join(10)
            ctrl.replies.drain()
    require(not ctrl.active and not ctrl.queue and not worker.is_alive(),"incomplete drain")
    require(not result["failures"] and result["reused"]==len(events),"HTTP regression "+str(result["failures"]))
    report=dict(simulated_inference=True,device_verified=False,model=bound.key,
                checks_rejected=negative,graph_rejections=3,ports=2,lanes=144,
                seconds=args.seconds,requests=len(events),reused=result["reused"],drained=True,
                first=result["first"]["n"],final=result["final"]["n"],failures=result["failures"])
    emit(root/"transport.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    main()
