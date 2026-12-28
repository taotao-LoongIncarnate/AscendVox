"""Specialize a verified RC3 application copy for 256 encoder and cross-KV rows.

render_c256 embeds these pure source transforms in the standalone helper. File
names retain the RC3 inventory paths. Every modified source has both an input
and an output digest, including the generated CANN kernels and their gates.
"""


def _c256_span(text, start, stop, replacement):
    a = text.index(start)
    b = text.index(stop, a + len(start))
    return text[:a] + replacement + text[b:]


def _c256_mix(text, folded):
    """Retile every MIX entry. Only P is installed on the registered route."""
    import re

    # Keep diagnostic kernels under their original mode numbers with a
    # distinct C256 ABI. In particular, never use N (no softmax) or K
    # (shared K/V) for inference. The P path keeps the three-page ring.
    unit = "802" if folded else "778"
    modes = "P" if folded else "TNKPLMSU"
    text = text.replace("For S=288, N=3 is odd.", "Use i, not the batch-local tile, for ring slots.")
    text = text.replace("NC=3,C=S/NC", "NC=4,C=S/NC")
    text = text.replace("S%M==0 && M%16==0", "S==256 && S%NC==0 && S%M==0 && M%16==0")
    for mode in modes:
        scope = "802P" if folded else mode
        m = 128 if mode in "PLU" else 64
        for step in ("cube","vec"):
            old = f"scope{scope}::{step}<288,{144 if mode in 'LU' else 96}>"
            if text.count(old)!=1:
                raise ValueError("unexpected MIX specialization")
            text = text.replace(old, f"scope{scope}::{step}<256,{m}>")
        text = text.replace("d"+unit+mode, "d"+unit+mode+"256")
    text = text.replace("launch"+unit+"(", "launch"+unit+"_256(").replace("s!=288","s!=256")

    # Two full 128-element FP16 segments. Never issue a zero-length vector
    # instruction and never form a local tensor view at the old tail offset.
    text = re.sub(r"A=(48|80),L=S-256;", "A=R;", text)
    text = text.replace("R%8==0 && R<=A", "S==256 && R%16==0 && R<=64")
    text = text.replace("SCAL=RED+3*A", "SCAL=RED+2*A").replace("UBYTES=(FP+6*A)", "UBYTES=(FP+5*A)")
    text = text.replace("sums=ff[FP+3*A],ones=ff[FP+4*A],inv=ff[FP+5*A]",
                        "sums=ff[FP+2*A],ones=ff[FP+3*A],inv=ff[FP+4*A]")
    text = text.replace("Duplicate(red,(half)0,3*A)", "Duplicate(red,(half)0,2*A)")
    text = text.replace("Cast(partial,red,RoundMode::CAST_NONE,3*A)", "Cast(partial,red,RoundMode::CAST_NONE,2*A)")
    text = text.replace("    BinaryRepeatParams tail{1,1,1,8,8,S/16};\n", "")
    text = text.replace("        Add(sums,sums,partial[2*A],R);VB778;\n", "")
    lines = []
    for line in text.splitlines(keepends=True):
        if "x[256]" not in line:
            lines.append(line)
        elif "tmp,tmp," not in line:
            # Preserve the barrier between the second segment and its consumer.
            if not lines[-1].endswith(";\n") or lines[-1].endswith(";VB778;\n"):
                raise ValueError("unexpected vector segment")
            lines[-1] = lines[-1][:-1]+"VB778;\n"
    text = "".join(lines)
    if folded:
        text = text.replace("Two 288-wide PSE", "Two 256-wide PSE")
        # i%N denotes one 128-query half. Both AIV subblocks of that
        # tile must address the very same sequence and no other sample.
        text = text.replace("((i/N)*2+(2*(i%N)+part)/3)*S", "((i/N)*2+(i%N))*S")
        text = text.replace('    const int id=GetBlockIdx(),h=id/2,part=id%2;',
                            '    static_assert(N==2 && M==128,"one PSE per half");\n'
                            '    const int id=GetBlockIdx(),h=id/2,part=id%2;')
    if any(x in text for x in ("288", "x[256]", "S-256", "uint64_t)L", "partial[2*A]")):
        raise ValueError("old MIX extent")
    return text


def _c256_sa(text):
    """Specialize the two-tile XCA, leaving self attention and EOS controls intact."""
    start = text.index("// Fixed [B,20,1,64]")
    end = text.index("// Online 910B2 KV", start)
    xca = text[start:end].replace("288","256").replace("N0=144,N1=144","N0=128,N1=128")
    xca = xca.replace("B=1..4. One vector core per head.", "B=1..16. Up to 40 vector blocks.")
    xca = xca.replace("144-row", "128-row").replace("S==4*D+32","S==4*D")
    xca = xca.replace("ln(21) as slim256 IFA", "log-mass as registered IFA")
    xca = xca.replace("Brcb(weights,score,(uint8_t)36,", "Brcb(weights,score,(uint8_t)(S/8),")
    xca = "".join(line for line in xca.splitlines(keepends=True)
                  if not any(tag in line for tag in ("Sub(score[256]", "(N0-128)*D", "(N1-128)*D")))
    dma = text[end:].replace("frames!=288 && frames!=500", "frames!=256")
    dma = dma.replace("One head is exactly 32000 or 20480 halfs.", "One head is exactly 16384 halves.")
    dma = dma.replace("    const int C=20*frames*64, chunk=frames*64;",
                      '    static_assert(256*64<=HALF_BUF && 256*64%16==0,"cross DMA");\n'
                      "    const int C=20*frames*64, chunk=frames*64;")
    return text[:start] + xca + dma.replace("movek9_launch","movek9_256_launch")


def _c256_fold(text):
    text = text.replace("S,D,H=288,1280,144", "S,D,H=256,1280,128")
    text = text.replace("actual 288 absolute", "actual 256 absolute").replace("144 queries","128 queries")
    text = text.replace("p[-1]==1499", "np.all(p[-6:]==np.arange(1494,1500)) and np.all(np.diff(p)>0)")
    # Retain the previous continuous audible prefix of each preview, the six
    # original boundary rows and every remaining key's mass via the inverse map.
    text = _c256_span(text,"    if sec==1:", "    assert len(edges)",'''    if sec not in (1,2):raise ValueError(sec)
    prefix,quiet=(54,24) if sec==1 else (102,6)
    representatives=H-prefix-quiet-6
    def starts(lo,hi,count):
        return np.linspace(lo,hi,count+1).round().astype(int).tolist()[:-1]
    edges=[*range(prefix), *starts(prefix,206,quiet),
           *starts(206,S-6,representatives), *range(S-6,S+1)]
''')
    return text.replace("                used.add(i)", """                assert 0<samples[i]<=32000 and i not in used
                used.add(i)""")


def _c256_encoder(text, pin778):
    # No fixed-weight fallback arrays from C288 may masquerade as a fitted C256.
    text = _c256_span(text,"        self.bias.copy_(self.bias.new_tensor([0.0,",
                      "    def __call__(self,q,k,v):",
                      "        raise ValueError('C256 requires per-model acoustic calibration')\n")
    text = _c256_span(text,"        idx=[0, 1,", "        assert len(idx)==288",
                      """        registration=getattr(self.engine,'registration',None)
        require(registration is not None,'registered C256 only')
        values=registration.values(self.engine,'short144')
        idx=values['positions'].tolist()
        mass=values['mass'].tolist()
""")
    text = _c256_span(text,"            decoder_frames=288,", "        return self.meta['live8']",
                      """            decoder_frames=256,positions=[206,44,6],stride=None,method22='registered-weighted-256',
            positions22=idx,weights22=mass,compact_layer=0,retry=False,graph=True,widths=widths)
""")
    text = text.replace("288","256").replace("TILES={256:96,320:80}","TILES={256:128}")
    text = text.replace("self.entries=20*3*96*s", "self.entries=20*3*TILES[s]*s")
    text = text.replace("20589438006a6abb30a440bc456a556a55ef7bb1a8e401fcfab43b6437bf59bf", pin778)
    text = text.replace("self.dll.launch778","self.dll.launch778_256")
    text = text.replace("kernel='d778P',frames=256", "kernel='d778P256',frames=256")
    return text


def _c256_decoder(text, pin_sa):
    text = _c256_span(text,"    return [0.0,", "def install(engine,variant):",
                      "    raise ValueError('registered C256 mass required')\n\n")
    text = text.replace("not in (288,500)", "!=256").replace("288","256")
    text = text.replace("edf868b70f7bbb0ec7f3c95ba1a735f944c40f37d1aa233eec9c57ccb15bec6a", pin_sa)
    return text.replace("    meta['choices12']=choices12", """    meta['choices12']=choices12
    engine.host['dkernel8']['probes256']={str(b):dict(cross=v['cross'],rms=v['cross_rms'],us=v['cross_us'])
        for b,v in choices12.items()}""")


def _c256_dma(text):
    text = text.replace("self.frames in (288,500)", "self.frames==256")
    text = text.replace("movek9_launch","movek9_256_launch")
    text = text.replace("        meta['bytes']+=unit*(valid+self.frames)", """        meta['bytes']+=unit*(valid+self.frames)
        meta['cross_bytes']+=unit*self.frames""")
    # Exercise the existing alias table, stream, launch and control copy. A
    # poisoned destination makes skipped rows visible even on silent inputs.
    return text.replace("                    dma.move(root,root,new,src,dst,take,c19=True)", """                    verify256=root.b==2 and n==1 and m==1
                    if verify256:
                        assert src==[1] and dst==[0] and dma.frames==256 and len(dma.bank)==128
                        for plane in dma.bank[64:]:plane[0].fill_(float('nan'))
                    dma.move(root,root,new,src,dst,take,c19=True)
                    if verify256:
                        same=t.stack([plane[0].eq(plane[1]).all() for plane in dma.bank[64:]])
                        if not bool(same.all().item()):raise RuntimeError('incomplete 256-row cross KV transfer')
                        dma.meta['checked_planes256']=int(same.numel())""")


def _c256_gate(text, unit):
    if unit=="778":
        text = text.replace("d778{s}_mix_", "d778{s}256_mix_").replace("'__device_stub__d778'+s","'__device_stub__d778'+s+'256'")
    else:
        text = text.replace("d802P","d802P256")
    return text.replace("'launch"+unit+"'", "'launch"+unit+"_256'")


def c256_rewrite(sources, support):
    """Map the RC3 relative names to their complete C256 replacement sources."""
    from hashlib import sha256

    def pin(text):
        return sha256(text.encode()).hexdigest()

    live = "live812/"
    plane = live+"c288/engine/"
    enc = plane+"b2_round2/v11/"
    owner = plane+"b2_serve/"
    result = {}

    for tag in ("778","802"):
        name = live+"attn"+tag+".asc"
        result[name] = _c256_mix(sources[name],tag=="802")
        name = live+"gate"+tag+".py"
        result[name] = _c256_gate(sources[name],tag)
    name = enc+"sa.asc"
    result[name] = _c256_sa(sources[name])
    pin_sa = pin(result[name])
    name = enc+"enc_opt.py"
    result[name] = _c256_encoder(sources[name],pin(result[live+"attn778.asc"]))
    name = enc+"extra.py"
    result[name] = _c256_decoder(sources[name],pin_sa)
    name = live+"fold802.py"
    result[name] = _c256_fold(sources[name])
    name = live+"bank802.py"
    result[name] = sources[name].replace("self.dll.launch802","self.dll.launch802_256")
    name = live+"build812.py"
    result[name] = (sources[name].replace("xca288_launch","xca256_launch")
                    .replace('"decode_launch", "pre16_launch"', '"decode_launch", "decode12", "pre16_launch"')
                    .replace("movek9_launch","movek9_256_launch")
                    .replace('"launch778"', '"launch778_256"').replace('"launch802"', '"launch802_256"'))
    name = plane+"b2_fast/adaptive/adaptive.py"
    result[name] = _c256_dma(sources[name])

    for name in (enc+"sawrapper.py", owner+"runtime18.py", owner+"local_http.py",
                 live+"c288/prefill_opt.py",live+"c288/http773.py"):
        result[name] = sources[name].replace("288","256")
    name = owner+"local_http.py"
    result[name] = result[name].replace("rows=0,bytes=0,checked=False", "rows=0,bytes=0,cross_bytes=0,checked=False")

    name = owner+"runtime18.py"
    result[name] = result[name].replace("self.meta=dict(post803=0,", "self.meta=dict(plain256=[0]*17,post803=0,")
    result[name] = result[name].replace("        assert out is bank[self.key(b)][3]", """        assert out is bank[self.key(b)][3]
        if b>=6:assert out is self.ctrl.banks793[self.key(b)]['P'][3]
        self.meta["plain256"][b]+=1""")
    result[name] = result[name].replace("            front.scrub()\n            lead.host.zero_()", """            if not failed:
                from transport812 import c256_guards
                self.meta["guarded256_exit"]=c256_guards(front)
            front.scrub()
            lead.host.zero_()""")

    name = live+"transport812.py"
    text = sources[name].replace('info["compact8"]["decoder_frames"] != 288',
                                 'info["compact8"]["decoder_frames"] != 256')
    text = text.replace("def require_routes(ctrl, pipeline):",support+"\n\ndef require_routes(ctrl, pipeline):")
    text = text.replace("    elif info[\"calibration_paired\"]", """        with engine.torch.inference_mode():
            info['c256']=c256_ready(engine, pipeline, info)
    elif info["calibration_paired"]""")
    result[name] = text

    name = "models/whisper/fit.py"
    text = sources[name].replace("self._solve(76)", "self._solve(44)").replace("(288,)", "(256,)")
    text = text.replace('check_plan(t, params["positions"], params["mass"])',
                        'check_plan(t, params["positions"], params["mass"], 44)')
    text = text.replace('FIT_ABI = "large-v3-native-v2"', 'FIT_ABI = "large-v3-native-v2"\nSHORT_ABI = FIT_ABI + "-c256"')
    result[name] = text.replace("dict(algorithm=FIT_ABI,", "dict(algorithm=SHORT_ABI if online else FIT_ABI,")
    name = "models/whisper/operators.py"
    result[name] = sources[name].replace("ABI.enc_head, 288)", "ABI.enc_head, 256)")
    name = "performance.py"
    text = sources[name].replace("288","256").replace("import FIT_ABI, fit","import FIT_ABI, SHORT_ABI, fit")
    text = text.replace("dict(version=FIT_ABI,", 'dict(version=SHORT_ABI if profile=="short144" else FIT_ABI,')
    text = text.replace("decoder_prior_sha256=tensor_hash(prior), encoder_widths=16)",
                        """decoder_prior_sha256=tensor_hash(prior), encoder_widths=16,
                encoder_prior_sha256=tensor_hash(prior*8), mass_sha256=tensor_hash(params["mass"]),
                frames=len(params["positions"]), mass_sum=float(params["mass"].double().sum()))""")
    result[name] = text
    name = "performance_check.py"
    result[name] = sources[name].replace('and msg["wide22"] is True and msg["cube19"] is True',
                                        'and msg["mode"]=="c256" and msg["wide22"] is True and msg["cube19"] is True')
    return result
