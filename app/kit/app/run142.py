"""Run one immutable endpoint at a time and record the complete client-side round."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
clock = time.monotonic_ns

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def write(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")

def wait_ready(child, root, limit):
    until = time.monotonic()+limit
    while time.monotonic()<until:
        if child.poll() is not None:
            raise RuntimeError("server quit before ready, see server.log")
        if (root/"ready.json").exists():
            r = read(root/"ready.json")
            require(r["pid"]==child.pid and 0<r["port"]<=65535, "server identity")
            return r
        time.sleep(.02)
    raise TimeoutError("startup timeout")

def stop(child, root, limit):
    if child.poll() is None and root.is_dir():
        (root/"STOP").touch(exist_ok=True)
    try:
        return child.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        raise TimeoutError("owner shutdown timeout")

def inputs(client, manifest, modes):
    rows = client.inputs(manifest)
    expected = [obj for _, obj in rows]
    require(bool(expected), "empty input")
    for path in modes:
        c=read(path)
        require(all(item['language'] in c['languages'] for item in expected), "unsupported language")
        require(all(len(client.pcm(p))<=c.get('max_samples',480000)*2 for p,_ in rows), "overlength input")
    return expected

def once(client, manifest, expected, path, out, digest_cfg, startup, timeout, shutdown):
    out.mkdir()
    root = out/"owner"
    output = out/"responses.jsonl"
    mode = read(path)["mode"]
    rec = dict(mode=mode, config_sha256=digest_cfg, requests=len(expected), valid=False)
    try:
        require(digest(path)==digest_cfg, "configuration changed")
        with (out/"server.log").open("xb") as log:
            start = clock()
            child = subprocess.Popen([sys.executable,"-Bu",str(HERE/"serve142.py"),
                                      "--config",str(path),"--run",str(root)],
                                      cwd=out,stdin=subprocess.DEVNULL, stdout=log,stderr=subprocess.STDOUT)
            rec["server_pid"] = child.pid
            try:
                ready = wait_ready(child,root,startup)
                rec["process_ready_ms"]=(clock()-start)/1e6
                require(ready["mode"]==mode and ready["config_sha256"]==digest_cfg, "ready metadata")
                rec["client_rc"] = client.run(manifest,output,port=ready["port"],timeout=timeout,expect_mode=mode)
                rec["launch_to_client_end_ms"]=(clock()-start)/1e6
            finally:
                rec["server_rc"] = stop(child,root,shutdown)
                rec["launch_to_exit_ms"]=(clock()-start)/1e6
        exit_record=read(root/"exit.json")
        require(exit_record["pid"]==child.pid and exit_record["config_sha256"]==digest_cfg,
                "teardown metadata")
        rec["counts"]=counts=exit_record["counts"]
        rows = [json.loads(x) for x in output.read_bytes().splitlines()]
        index = [json.loads(x) for x in Path(str(output)+".manifest.jsonl").read_bytes().splitlines()]
        require(index==expected and len(rows)==len(index), "input order or coverage")
        for item,row in zip(index,rows,strict=True):
            require(all(item[k]==row[k] for k in ("request_id","language","pcm_sha256")) and row["mode"]==mode,
                    "response association")
        rec["responses_sha256"]=digest(output)
        rec["delivered"]=sum(r["http_status"]==200 and r["ok"] and r["eos"] for r in rows)
        rec["valid"]=(not rec["client_rc"] and not rec["server_rc"] and exit_record["failure"] is None
                      and counts=={"accepted":len(expected),"200":len(expected)} and rec["delivered"]==len(expected))
        return rec
    except Exception as exc:
        rec["failure"]=type(exc).__name__
        raise
    finally:
        write(out/"summary.json",rec)

def route(configs, manifest, out, startup=600., timeout=120., shutdown=60.):
    if not (HERE/"client147.py").is_file():
        sys.path.insert(0,str(HERE.parent/"client147"))
    import client147
    modes = [Path(p).resolve(strict=True) for p in configs]
    manifest=Path(manifest).resolve(strict=True)
    out=Path(out).resolve()
    expected = inputs(client147,manifest,modes)
    pins=[digest(p) for p in modes]
    out.mkdir(exist_ok=False)
    plan=dict(valid=False, manifest_sha256=digest(manifest), service_sha256=digest(HERE/"serve142.py"),
              client_sha256=digest(Path(client147.__file__)), config_sha256=pins, rounds=[], repeat_checks=[])
    def projection(p):
        return [{k:r[k] for k in ("request_id","pcm_sha256","language","tokens","text","eos","http_status")}
                for r in map(json.loads,p.read_bytes().splitlines())]
    baseline={}
    try:
        for i,(path,h) in enumerate(zip(modes,pins,strict=True),1):
            stage=out/f"run{i:02d}"
            require(digest(manifest)==plan["manifest_sha256"],"input manifest changed")
            rec = once(client147,manifest,expected,path,stage,h,startup,timeout,shutdown)
            plan["rounds"].append(rec)
            if not rec["valid"]:
                return 2
            rows = projection(stage/"responses.jsonl")
            if h in baseline:
                first,previous=baseline[h]
                mismatches=sum(x!=y for x,y in zip(previous,rows,strict=True))
                plan["repeat_checks"].append(dict(first=first,repeat=i,different=mismatches))
                if mismatches:
                    return 3
            else:
                baseline[h]=(i,rows)
        plan["valid"]=True
        return 0
    except Exception as e:
        plan["failure"]=type(e).__name__
        raise
    finally:
        write(out/"rounds.json",plan)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",dest="configs",type=Path,action="append",required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    for name,v in [("startup",600.),("timeout",120.),("shutdown",60.)]:
        p.add_argument("--"+name,type=float,default=v)
    raise SystemExit(route(**vars(p.parse_args())))

