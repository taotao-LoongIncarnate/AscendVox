"""Additional RC3 checks embedded in the standalone Direct helper.

The renderer supplies C256_PINS, C256, V, the original check functions and
the unmodified registration, owner, replay, accounting and drain validations.
"""


def c256_plan(files,control=None):
    # The registered graph key covers the geometry and fit ABI. The complete
    # runtime inventory and compiled libraries are independently bound later.
    excluded = {"check","sources","parity","warm","fc1","device_verified","calibrated","graph_key"}
    body = {k:v for k,v in files.items() if k not in excluded}
    check(body["frames"]==[256] and body["version"]=="large-v3-native-v2-c256"
          and body["profile"]=="short144" and files["graph_key"]==identity(body),
          "wrong_c256_profile")
    if control is not None:
        legacy = dict(body,frames=[288],version="large-v3-native-v2")
        check(control==dict(files,**legacy,sources=BUILTIN_PIPE.sources,graph_key=identity(legacy)),
              "changed_c256_control")


def c256_gates(live):
    """Re-read the actual ELF binaries on fresh and reused builds alike."""
    import runpy
    elf = runpy.run_path(str(material(live,"elfcheck.py")))
    sa = elf["Elf"](material(live,V+"sa.so").read_bytes(),3,183).functions(host=True)
    check({"decode_launch","decode12","pre16_launch","xca256_launch","movek9_256_launch"}<=sa.keys(),
          "wrong_c256_sa_abi")
    for number,folder,modes in (("778","p778","TNKPLMSU"),("802","build802","P")):
        so = material(live,folder+"/lib"+number+".so").read_bytes()
        proof = read(material(live,folder+"/gate"+number+".json"))
        raw = elf["inspect"](so)
        kernels = {"d"+number+mode+"256" for mode in modes}
        exports = {"launch"+number+"_256"} | {"__device_stub__"+k for k in kernels}
        meta = {k+"_mix_"+unit:"01000400040000000300040001000200"
                for k in kernels for unit in ("aic","aiv")}
        check(proof["source"]==C256_PINS["live812/attn"+number+".asc"][1]
              and proof["library"]==digest(so) and identity(raw)==identity(proof["evidence"])
              and raw["metadata"]==meta and exports<=set(raw["exports"]),"wrong_c256_mix_gate")


def c256_fit(reg,fit,loaded,data):
    att = reg["selected"]["attention"]
    params = fit["parameters"]
    shapes = dict(positions=[256],mass=[256],boost20=[32,1280],gain19=[32,5120],q21=[31,2,1280])
    check(data["layers"]==[loaded["encoder_layers"],loaded["decoder_layers"]]==[32,32]
          and data["projection"]==loaded["projection"] and fit["algorithm"]=="large-v3-native-v2-c256"
          and fit["utterances"]==20 and fit["tokens"]>=20
          and {k:v["shape"] for k,v in params.items()}==shapes
          and params["positions"]["dtype"]=="torch.int64" and params["mass"]["dtype"]=="torch.float32"
          and params["positions"]["sha256"]==att["position_sha256"]
          and params["mass"]["sha256"]==att["mass_sha256"],"wrong_c256_fit")


def c256_record(report,build):
    import math
    import struct
    compact = report["compact8"]
    att = report["registration"]["selected"]["attention"]
    data = report["c256"]
    positions,mass = compact["positions22"],compact["weights22"]
    check(compact["method"]=="fa_batch_256" and compact["method22"]=="registered-weighted-256"
          and compact["encoder_frames"]==compact["decoder_frames"]==att["frames"]==len(positions)==len(mass)==256
          and compact["positions"]==[206,44,6] and positions[:206]==list(range(206))
          and positions[-6:]==list(range(1494,1500)) and all(x<y for x,y in zip(positions,positions[1:]))
          and all(.05<x<256 for x in mass) and all(x==1 for x in mass[:206]+mass[-6:])
          and abs(sum(mass)-1500)<.001 and abs(att["mass_sum"]-sum(mass))<1.e-6
          and digest(struct.pack("<256q",*positions))==att["position_sha256"]
          and digest(struct.pack("<256f",*mass))==att["mass_sha256"]
          and att["encoder_widths"]==16 and att["encoder_prior_sha256"]!=att["decoder_prior_sha256"],
          "wrong_c256_mass")
    slots = [0]+[(17-b if b in (1,2,3,4,5,6,8,10,12) else 1) for b in range(1,17)]
    unit = 64*20*64*2*256
    check(data["layers"]==[32,32] and data["projection"] in (51866,51868) and data["captures"]==slots
          and sum(slots)==report["cube19"]["captures"]==109 and report["checked19"]==186
          and data["cross_views"]==109*64 and data["cross_buffers"]==16*64
          and data["cross_bytes"]==sum(range(1,17))*unit and data["guarded"]==24
          and data["scratch_bytes_per_graph"]==20*3*128*256*4
          and report["compact_checks"]=={str(b):133 for b in range(1,17)},
          "wrong_c256_geometry")
    def close(row,rms):
        return 0<=row["relative_rms"]<rms and 0<=row["max_abs"]<.04
    dk = report["dkernel8"]
    probes = dk["probes256"]
    check(set(data["checks"])=={"fa","d778P256","d802P256","xca256"}
          and all(close(out,.01) for out in data["checks"].values())
          and dk["frames"]==256 and set(probes)=={str(b) for b in range(1,9)}
          and all(x["cross"] in ("ifa","dk") and 0<=x["rms"]<.007
                  and set(x["us"])=={"ifa","dk"} and all(math.isfinite(u) and u>0 for u in x["us"].values())
                  for x in probes.values()),"wrong_c256_probe")
    selected = [b for b in range(1,17) if b>8 or probes[str(b)]["cross"]=="dk"]
    warm = {f"b{b}_l{i}" for b in selected for i in (0,15,31)}
    check(warm<=dk["checks"].keys() and all(close(row,.006) for row in dk["checks"].values()),
          "wrong_c256_xca")
    move = report["movek9"]
    rows = move["rows"]-data["rows_before_ready"]
    check(move["tables"]==15 and move["checked_planes256"]==64 and 0<=rows<=move["rows"]
          and move["cross_bytes"]==unit*move["rows"]<=move["bytes"],"wrong_c256_dma")
    pipe = report["over18"]
    fold = pipe["fold802"]
    plain = pipe["plain256"]
    widths = compact["static11"]["widths"]
    check(fold["compiled"]==build["outputs"]["build802/lib802.so"]
          and fold["ready"]==list(range(3,16)) and fold["arm"]=="D"
          and len(plain)==17 and plain[0]==0 and all(type(n) is int and n>=0 for n in plain)
          and all(widths[str(b)]["attention778"]["kernel"]=="d778P256"
                  and widths[str(b)]["attention778"]["frames"]==256
                  and widths[str(b)]["attention778"]["scratch_bytes"]==data["scratch_bytes_per_graph"]
                  and widths[str(b)]["count793"]["P"]==plain[b] for b in range(6,17)),
          "wrong_c256_encoder")
    controls = [x for x in fold["checks"] if "no_mask" in x]
    paired = [x for x in fold["checks"] if "isolation" in x]
    check([x["m"] for x in controls]==list(range(6,16))
          and all(math.isfinite(x["no_mask"]) for x in controls)
          and [(x["n"],x["arm"]) for x in paired]==[(n,a) for n in (6,8,10,12,16)
               for a in (("J",) if n in (6,10) else ("H","D","J"))]
          and all(len(x["isolation"])==2 and all(leak==0 and math.isfinite(effect) and effect>0
                  for leak,effect in x["isolation"]) for x in paired),"wrong_c256_isolation")
    counts = list(plain)
    compressed = 0
    for key,hits in fold["uses"].items():
        arm,n,m = key.split("_")
        n,m = int(n),int(m)
        check(arm=="D" and 6<=m<n<=16 and n<=2*m and type(hits) is int and hits>0,"wrong_c256_fold")
        counts[n] += hits
        compressed += hits*(n-m)
    stats = report["stats"]
    check(sum(counts)==stats.get("batches",0)
          and all(counts[b]==stats.get("batch_"+str(b),0) for b in range(1,17))
          and (report["state"]!="stopping" or pipe["guarded256_exit"]==24),"uncovered_c256_batch")
    replay = report["cube19"]["q21"]["replays"]+report["cube19"]["wide22"]["replays"][9:]
    step_rows = sum(b*n for b,n in enumerate(replay))
    return dict(frames=256,representatives=44,layers=data["layers"],projection=data["projection"],slots=sum(slots),
                cross_views=data["cross_views"],cross_bytes=data["cross_bytes"],moved_rows=rows,
                cross_copy_bytes=rows*unit,checked_planes=move["checked_planes256"],
                full_batches=sum(plain),mix778_batches=sum(plain[6:]),mixed_batches=sum(fold["uses"].values()),
                folded_pairs=compressed,physical_rows=sum(i*x for i,x in enumerate(counts))-compressed,
                xca_steps=sum(replay[b] for b in selected),steps=sum(replay),step_rows=step_rows,
                logical_cross_read_bytes=step_rows*unit,checks=data["checks"],
                position_sha256=att["position_sha256"],mass_sha256=att["mass_sha256"],
                scratch_bytes_per_graph=data["scratch_bytes_per_graph"],guarded=data["guarded"],
                guarded_at_exit=pipe.get("guarded256_exit"),observed=sum(counts)>0)


def c256_trace(events,rows,raw,report):
    """Tie actual graph counters to request-side widths and real preview cuts."""
    if any(raw["failures"].values()) or raw["stage_count"]!=raw["requests"]:
        return dict(trace_verified=False,trace_rows=raw["stage_count"])
    batches = {}
    for i,(event,row) in enumerate(zip(events,rows,strict=True)):
        size,_,final = event[-3:]
        bid,n,m = row["batch_id"],row["graph_width"],row["encoder_rows"]
        packed = row["packed"]
        eligible = not final and 0<size<=32000
        check(row["i"]==i and not row["error"] and type(packed) is bool and (not packed or eligible)
              and all(type(x) is int for x in (bid,n,m)) and bid>0 and 1<=m<=n<=16,"wrong_c256_request")
        batch = batches.setdefault(bid,[n,m,0,0,0])
        check(batch[:2]==[n,m],"changed_c256_batch")
        batch[2] += 1
        batch[3] += packed
        batch[4] += eligible
    plain,uses = [0]*17,{}
    logical = physical = 0
    for n,m,count,packed,eligible in batches.values():
        check(n==count and packed==2*(n-m) and n-m==min(max(0,n-6),eligible//2),"wrong_c256_packing")
        if n==m:
            plain[n] += 1
        else:
            key = f"D_{n}_{m}"
            uses[key] = uses.get(key,0)+1
        logical += n
        physical += m
    pipe = report["over18"]
    # Batch IDs count from owner creation. A later load on the same owner
    # continues the sequence. The original per-connection trace stays intact.
    first = report.get("batch_offset",0)+1
    check(first>=1 and sorted(batches)==list(range(first,first+report["stats"]["batches"]))
          and logical==raw["requests"] and 2*(logical-physical)==raw["packed_previews"]
          and pipe["plain256"]==plain and pipe["fold802"]["uses"]==uses,"wrong_c256_trace")
    return dict(trace_verified=True,trace_rows=logical,encoder_positions=physical*256,
                decoder_positions=logical*256)
