"""Opt-in single-query, dynamic-length NaijaVox decoder for the 171 owner contract."""
from importlib import metadata
from pathlib import Path
from time import perf_counter, monotonic_ns
import os
import sys
import tempfile

import backend157 as base
import model_runtime
from model_shape import ABI, Shape, PROMPT
from backend157 import require

ROOT = Path(__file__).resolve().parent
MODES = ('DEXQ',)
KERNEL = '3ed74622f0021c0865f13565a1f16ef6a4b819c0280ca78e069a4985a144b8d7'
BODY = 'e99635c3caa9c39feafec55b58a6c356c5c1adb4192bbb2d6174a715d981f9f5'
FRONT = 'a7932e62588a4919283afc4dfddbbc6316430bbcb5975678bde37e856b84c397'


from model_shape import ABI, PROMPT, SLOTS
from kernel_layout import NATIVE as TILE
def verify():
    base.verify()
    require(base.sha(ROOT / '_body174.py') == BODY, 'D runtime mismatch')
    require(base.sha(ROOT / 'kernel/self174.asc') == KERNEL, 'D source mismatch')


def validate_options(config):
    require(type(config) is dict and config.get('mode') in MODES and
            (config.get('model') in ('naijavox','large-v3') or model_runtime.is_registered(config.get('model'))), 'registered 32-layer full-window model required')
    require(set(config) - {'frontend'} == {'mode', 'model', 'weights', 'library'} and
            config.get('frontend') == 'fft4_full_mel', 'invalid D options')
    weight = base.file(config['weights'], 'model.safetensors')
    if model_runtime.is_registered(config['model']):
        ctx=model_runtime.get(config['model'])
        require(ctx.plan['engine']=='direct','not a native profile')
        ctx.check_weight(weight)
    lib = base.file(config['library'], 'libself174.so')
    manifest = lib.parent / 'built174.sha256'
    binary = base.sha(lib)
    require(manifest.is_file() and not manifest.is_symlink() and
            manifest.read_text('ascii').splitlines() ==
            [KERNEL + '  self174.asc', binary + '  libself174.so'], 'D binary manifest')
    return weight, lib, binary


def prepare(e, model, lib, monitor, mode, pack=None):
    import _body174 as d
    require(Path(d.__file__).resolve() == ROOT / '_body174.py', 'wrong runtime')
    start = monitor.start = perf_counter()
    t = e.torch
    op = d.Kernel(lib)
    h = t.zeros((1, e.model.config.max_source_positions, e.model.config.d_model), dtype=e.dtype, device=e.device)
    s = d.LaterZero(e, h, PROMPT, 0)
    d.mask40.install(s, enabled=True)
    e.current = s
    s.tokens.zero_()
    warm_model = list(model['prompts'])
    initial = [model['prompts'].get('en',model['prompts'][warm_model[0]])]
    d.plant(s, h, initial)
    s.sealed = True
    monitor.mark('prefill')
    before_p4 = perf_counter()
    s.p4 = d.Prefix(s, h, initial)
    # Reuse the trial's second, distinct synthetic input. No request initializes the graphs.
    alt = [model['prompts'].get('ha',model['prompts'][warm_model[-1]])]
    h.copy_(((t.arange(h.numel(), dtype=t.int32) % 257 - 128).float() / 256).half().view(h.shape))
    direct = d.digest(d.plant(s, h, alt), s.unmasked, s.input)
    replay = s.p4(h, alt)
    require(direct == d.digest(replay, s.unmasked, s.input), 'P4 replay')
    e.sync()
    before_bank = perf_counter()
    import torch_npu
    from cross181 import Cross
    cross = Cross(s.decoder,torch_npu.npu_incre_flash_attention)
    with cross.select('X' in mode):
        from projection185 import capture
        s.dynamic, meta = capture(s,op,pack)
        meta['reuse_qkv'] = pack is not None
        require(meta['packed_bytes']==TILE.packed_bytes and meta['packed_layers']==e.model.config.decoder_layers,'projection size')
    require(cross.calls == [4 if 'X' in mode else 0]*e.model.config.decoder_layers,'incorrect cross-attention capture')
    before_validation = perf_counter()
    monitor.mark('single_graph')
    edges = d.synthetic(op)
    positions = d.boundary(s)
    d.mask40.verify(s, s.dynamic.raw, s.dynamic.post)
    require(not s.bank and not s.recording and s.kv_ptrs == s.addresses() and not e.enc_calls and
            not any('forward' in vars(layer.self_attn) for layer in s.decoder.layers),
            'graph or decoder binding')
    monitor.mark('frozen')
    monitor.start = None
    monitor.mark('ready')
    return dict(**meta,x_capture_calls=cross.calls, encoder_fia='E' in mode,
                cross_ifa='X' in mode, prefill_init_s=before_p4-start, p4_setup_s=before_bank-before_p4,
                bank_setup_s=before_validation-before_bank,
                validation_s=monitor.prep-(before_validation-start),
                edge_checks=len(edges), position_checks=len(positions))


def _decode(e, s, pcm16, prompt):
    import numpy as np
    from _full157 import bridge126
    pcm = np.frombuffer(pcm16, dtype='<i2').astype('float32') / 32768
    x = e.fe([pcm], sampling_rate=16000, return_tensors='pt',
             padding='max_length', truncation=False).input_features.contiguous()
    prior = e.enc_calls
    feature_end = monotonic_ns()
    import p4rows208
    stream214 = e.acc.current_stream()
    h = e.run_encoder(x.to(device=e.device, dtype=e.dtype))
    encoded = monotonic_ns()
    bridge126.input_layout(h, e.model.config.d_model)
    require(e.enc_calls == prior + 1 and h.data_ptr() != s.p4.h.data_ptr(), 'encoder ownership')
    # Prefix writes token index 3, clears self KV, refreshes cross KV, and resets pos and done.
    # First-token EOS is suppressed by the verified native mask.
    require(stream214 == e.acc.current_stream() and
            (e.link205 is None or e.link205[1] == s.t208_row), 'T208 stream or slot')
    if getattr(s,'mix389',False) and e.early214:
        import launch389
        relay,row=e.link205
        n,stop,first_checked=launch389.enter(relay,row,s,h,prompt,stream214,e.ticket205)
    else:
        p4rows208.replay(s,h,prompt)
    if getattr(s,'mix389',False) and e.early214:
        pass
    elif e.early214:
        relay,row = e.link205
        stream214.synchronize()
        first_checked = monotonic_ns()
        n,stop = relay.submit(row,e.ticket205,1)
    else:
        for n in range(2, 257):
            s.dynamic.replay()
            stop = bool(s.done.item())
            if n == 2:
                first_checked = monotonic_ns()
                if not stop and e.link205 is not None and e.join205:
                    relay,row=e.link205
                    n,stop=relay.submit(row,e.ticket205)
                    break
            if stop:
                break
    e.host_stages184 = (feature_end, encoded, first_checked, monotonic_ns())
    history = s.tokens[3:3+n, 0].contiguous().cpu().tolist()
    s.live = 3 + n
    require(int(s.pos.item()) == s.live and int(s.input.item()) == history[-1] and
            (history[-1] == e.eos) == stop and (stop or n == 256), 'position or stop')
    ids = history[:-1] if stop else history
    return dict(text=e.tok.decode(ids, skip_special_tokens=True).strip(), tokens=ids, eos=stop)


class Resident(base.Resident):
    """Reuse the 157 owner, lock, close and metadata protocol, never its length bank."""
    def transcribe(self, pcm16: bytes, language: str) -> dict:
        self._thread()
        if self._state != 'ready':
            raise RuntimeError('backend ' + self._state)
        require(type(pcm16) is bytes and 0 < len(pcm16) <= 960000 and len(pcm16) % 2 == 0,
                'PCM16LE mono at 16 kHz, (0,30] seconds')
        require(type(language) is str and language in self._prompts, 'unsupported language code')
        e, s = self._engine, self._slot
        self._state = 'busy'
        try:
            require(e.current is s and not e.busy and e.scores is None and
                    e.acc.current_stream() == self._stream and s.sealed and not s.recording and
                    s.kv_ptrs == s.addresses(), 'slot ownership')
            import torch_npu
            from attention175 import route
            with e.torch.inference_mode():
                row = _decode(e, s, pcm16, self._prompts[language])
            ids = row['tokens']
            require(type(row['text']) is str and ids and ids[0] not in e.first and
                    all(0 <= i < len(e.vocab) and i != e.eos and i not in self._suppress for i in ids),
                    'invalid content tokens')
            self._monitor.mark('request')
            self._state = 'ready'
            return row
        except BaseException as exc:
            self._state = 'failed'
            if isinstance(exc, Exception):
                raise RuntimeError('D inference failed, close this owner') from exc
            raise


def build(config: dict):
    if not base._active.acquire(blocking=False):
        raise RuntimeError('one live backend per process')
    start = perf_counter()
    try:
        verify()
        weight, lib, binary = validate_options(config)
        require(__debug__ and sys.platform == 'linux' and sys.version_info[:2] == (3, 11),
                'requires Linux Python 3.11')
        versions = {k: metadata.version(k) for k in ('torch', 'torch-npu', 'transformers')}
        require([v.split('+')[0] for v in versions.values()] == ['2.9.0', '2.9.0', '4.57.6'],
                'unsupported stack')
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        from _full157.engine33 import Engine, PLAN, load
        import torch
        import torch_npu
        require(torch.npu.is_available() and torch.npu.device_count() == 1, 'one visible NPU')
        torch.npu.set_device(0)
        require(torch.npu.get_device_name(0) == 'Ascend910B3', 'unsupported device')
        mode = config['mode']
        key = config['model']
        model = PLAN[key]
        with tempfile.TemporaryDirectory(prefix='full174-') as root:
            source = load(key, weight, Path(root))
        c = source.model.config
        require(Shape.parse(c.to_dict())==ABI, 'unsupported geometry')
        # Same fixed decoder storage as the paired experiment. The actual slot has budget zero.
        e = Engine(source, 'position_graphs', budget=128)
        e.acc.reset_peak_memory_stats()
        monitor = base.Monitor(e.acc)
        monitor.mark('loaded')
        with torch.inference_mode():
            details = prepare(e, model, lib, monitor, mode)
        frontend = config.get('frontend', 'hf')
        if frontend == 'fft4_full_mel':
            import feature165
            require(base.sha(Path(feature165.__file__)) == FRONT, 'unexpected FFT-4 frontend')
            e.fe = feature165.Front165(e.fe)
        info = dict(stack=versions, card=source.host['name'], build_s=perf_counter()-start,
                    prepare_s=monitor.prep, setup_growth_mib=monitor.lim.high,
                    setup_legacy_crossings=dict(monitor.lim.first), kernel_sha256=binary,
                    warm=[3, 3], capability='research', frontend=frontend)
        owner = Resident(e, mode, key, model, info, monitor, None)
        owner._metadata.update(version='183', mode=mode, base_mode='FG', p4='graph',
                               graphs=1, prefill_graphs=1, total_graphs=2,
                               dynamic_position=True, check_every=1, bitwise=False,
                               independent_quality='pending', **details)
        return owner
    except BaseException:
        base._active.release()
        raise


