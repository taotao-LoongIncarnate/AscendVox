"""Per-model execution resources and per-request synthesis state."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from threading import Lock
from time import perf_counter

import torch
from torch.nn import functional as F

from core.batching.streams import ContinuousBatcher, StreamBatcher, check_cancelled
from core.graph import fingerprint
from core.runtime import Unsupported
from .decode_graph import CAPACITIES, ContinuousDecode, DecodeGraph, IncrementalGraph, PrefillGraph
from .flow import Flow
from .flow_graph import FlowGraph, graph_estimator, graph_options
from .frontend import AcousticFrontend
from .hift import HiFT, HiFTGraph, HOP
from .limits import (HIFT_BATCH_FRAMES, MULTISTEP_WEIGHTS, OVERLAP, SEGMENT_LIMIT, SPEECH_LIMIT, flow_nodes,
                     flow_widths, hift_shapes, prefill_shapes, stream_ends)
from .llm import Qwen
from .onset import trim_leading, validate_trim
from .text import Text
from .token_cache import offline_ids
from .weights import load_state

SAMPLES = OVERLAP * HOP
_FORMAT_LOCK = Lock()
_BASE_FORMAT = False


def _overlap_window():
    # Complementary raised cosines keep identical overlaps at unity gain.
    # The endpoints take exactly the old tail and the new head, respectively.
    up = (0.5 * (1 - torch.linspace(0, torch.pi, SAMPLES, dtype=torch.float64).cos())).float()
    return torch.cat((up, 1 - up))


def use_npu_base_format(device):
    """Configure a new, dedicated inference process before any NPU model.

    This option changes torch_npu's process-wide tensor layout policy. It is
    never applied by model construction, profiling, or automatic selection.
    """
    global _BASE_FORMAT
    if device != "npu" and not (isinstance(device, str) and device.startswith("npu:")):
        raise Unsupported("NPU base format requires an Ascend device")
    try:
        import torch_npu
    except ImportError as exc:
        raise Unsupported("NPU base format requires torch_npu") from exc
    with _FORMAT_LOCK:
        if torch.npu.is_initialized():
            raise Unsupported("select base format in a fresh process before NPU initialization")
        _resolve(device, "auto", "auto")
        torch.npu.config.allow_internal_format = False
        _BASE_FORMAT = True


def base_format_selected():
    return _BASE_FORMAT


@dataclass(frozen=True)
class _Audio:
    prefix: list
    offset: int
    final: bool
    prompt: tuple
    rng: torch.Generator | Future
    previous: tuple | None
    speed: float
    flow_prompt: torch.Tensor | None = None

    def start_noise(self, pool, limit=256):
        """Schedule exactly this chunk's CPU random draws while the Flow job waits."""
        frames = 2 * (len(self.prefix) - self.offset - (0 if self.final else 3))
        if self.previous:
            frames += OVERLAP
        # Keep larger jobs on demand. Resampling can also change
        # the number of draws, so leave non-unit playback speed alone.
        if self.speed != 1 or not 0 < frames <= limit:
            return self
        return replace(self, rng=pool.submit(HiFT._noise, 1, frames * HOP, self.rng))

    @property
    def frames(self):
        return 2 * (self.prompt[0].shape[1] + len(self.prefix) - (0 if self.final else 3))


def _resolve(device, precision, profile):
    if device == "cpu":
        npu = None
    elif device == "npu" or (isinstance(device, str) and device.startswith("npu:")):
        try:
            import torch_npu as npu
        except ImportError as exc:
            raise Unsupported("install torch_npu and matching CANN to use Ascend") from exc
        device = torch.device("npu:0" if device == "npu" else device)
        if not torch.npu.is_available() or device.index >= torch.npu.device_count():
            raise Unsupported("requested Ascend device unavailable")
        torch.npu.set_device(device)
    else:
        raise Unsupported("device must be cpu or npu:<index>")
    if precision == "auto":
        precision = "bf16" if npu else "fp32"
    if precision not in ("fp32", "bf16", "fp16") or (not npu and precision != "fp32"):
        raise Unsupported("unsupported language model precision for device")
    fused = bool(npu and precision != "fp32" and all(hasattr(npu, op) for op in ("npu_rms_norm", "npu_swiglu")))
    if profile == "graph":
        if not fused or not hasattr(npu, "scatter_update_") or not hasattr(torch.npu, "NPUGraph"):
            raise Unsupported("graph requires fused Ascend kernels, scatter_update_ and NPUGraph")
        return device, precision, profile, "executor pinned to graph"
    if profile not in ("auto", "eager", "fused") or (profile == "fused" and not fused):
        raise Unsupported("requested execution profile unavailable")
    selected = "fused" if fused and profile != "eager" else "eager"
    reason = ("executor pinned to " + selected if profile != "auto" or selected == "fused"
              else "fusion requires a supported lower-precision Ascend backend")
    return torch.device(device), precision, selected, reason


def _segments(tokens, p, stream, hop, first_hop=None, extra_hops=()):
    """Keep exactly three lookahead tokens and commit each prefix only once."""
    prefix = []
    offset = 0
    ends = stream_ends(p, hop, first_hop, extra_hops)
    end = next(ends)
    for token in tokens:
        prefix.append(token)
        if stream and len(prefix) == end + 3:
            yield list(prefix), offset, False
            offset, end = end, next(ends)
    if not prefix or len(prefix) <= offset:
        raise RuntimeError("decoder produced no final speech")
    yield prefix, offset, True


@dataclass(frozen=True)
class _PendingAudio:
    future: Future
    index: int

    def resolve(self):
        value = self.future.result()[self.index]
        if isinstance(value, BaseException):
            raise value
        return value


class Engine:
    def __init__(self, inventory, *, device, precision, profile, max_batch, batch_wait_ms,
                 flow_steps=10, flow_schedule="cosine", first_hop=None, flow_graph_frames=(), trace=None,
                 w8a8=False, calibration=None, calibration_sha256=None, skip_layers=(),
                 trim_leading_ms=0, flow_batch_size=1, flow_graph_precision="fp32", continuous=False,
                 flow_encoder_graph=False, fast_decode=False, hift_graph_frames=(), prefill_graph_lengths=(),
                 lexicon=None, flow_prompt_frames=0, npu_prompts=False, duplex_hops=(), duplex_first_hop=None,
                 offline_pipeline=False):
        if type(max_batch) is not int or not 1 <= max_batch <= 32:
            raise ValueError("max_batch must be 1..32")
        if type(batch_wait_ms) not in (int, float) or not 0 <= batch_wait_ms <= 1000:
            raise ValueError("bad batch wait")
        if first_hop is not None and (type(first_hop) is not int or not 5 <= first_hop <= 100):
            raise ValueError("first_hop must be 5..100 tokens")
        if (not isinstance(duplex_hops, (tuple, list)) or len(duplex_hops) > 8
                or any(type(n) is not int or not 5 <= n <= 100 for n in duplex_hops)):
            raise ValueError("expected up to eight incremental speech hops of 5..100 tokens")
        if duplex_first_hop is not None and (type(duplex_first_hop) is not int or not 5 <= duplex_first_hop <= 100):
            raise ValueError("duplex_first_hop must be 5..100 tokens")
        self.duplex_first_hop = duplex_first_hop
        self.duplex_hops = tuple(duplex_hops)
        grid = flow_nodes(flow_steps, flow_schedule)
        self.device, precision, self.profile, self.reason = _resolve(device, precision, profile)
        if type(fast_decode) is not bool or fast_decode and (self.profile != "graph" or precision != "bf16"):
            raise Unsupported("fast_decode requires the BF16 Ascend graph profile")
        if fast_decode:
            import torch_npu
            required = ("npu_add_rms_norm", "npu_rotary_mul", "npu_fused_infer_attention_score")
            if not all(callable(getattr(torch_npu, name, None)) for name in required):
                raise Unsupported("missing Ascend fused decode operators")
        self.fast_decode = fast_decode
        if type(npu_prompts) is not bool or npu_prompts and self.device.type != "npu":
            raise Unsupported("npu_prompts requires an Ascend device")
        self.request_frontend = None
        if npu_prompts:
            from .campplus import PIN as SPEAKER_PIN
            from .speech_tokenizer import PIN
            device_speaker = any(a.name == "campplus.onnx" and a.sha256 == SPEAKER_PIN for a in inventory.files)
            if not any(a.name == "speech_tokenizer_v2.onnx" and a.sha256 == PIN for a in inventory.files):
                raise Unsupported("npu_prompts requires the official speech_tokenizer_v2.onnx")
        if type(continuous) is not bool or continuous and (self.profile != "graph" or max_batch < 2):
            raise Unsupported("continuous batching requires the graph profile and at least two lanes")
        self.continuous = continuous
        self.closed = self._stopped = self._released = False
        self._lifecycle, self._users = Lock(), 0
        self._count_lock = Lock()
        self._counts = {key: {} for key in ("decode", "flow", "hift")}
        if type(w8a8) is not bool or not isinstance(skip_layers, (tuple, list)):
            raise ValueError("invalid W8A8 setting")
        if not w8a8 and (calibration is not None or skip_layers or calibration_sha256 is not None):
            raise ValueError("W8A8 options require w8a8=True")
        if w8a8 and (self.device.type != "npu" or precision == "fp32"):
            raise Unsupported("W8A8 requires Ascend BF16 or FP16 execution")
        self.w8a8 = w8a8
        self.trim_leading_ms = validate_trim(trim_leading_ms)
        buckets = graph_options(flow_graph_frames, flow_batch_size, flow_graph_precision)
        self.prefill_lengths = prefill_shapes(prefill_graph_lengths)
        if self.prefill_lengths:
            if self.profile != "graph":
                raise Unsupported("prefill_graph_lengths requires the graph profile")
            import torch_npu
            if not callable(getattr(torch_npu, "npu_fusion_attention", None)):
                raise Unsupported("missing Ascend npu_fusion_attention")
            self._counts["prefill"] = {}
        live_frames = {2 * hop + OVERLAP for hop in self.duplex_hops}
        if self.duplex_first_hop:
            live_frames.add(2 * self.duplex_first_hop)
        vocoder_shapes = hift_shapes(hift_graph_frames, flow_batch_size, live_frames=live_frames)
        if type(offline_pipeline) is not bool or offline_pipeline and (
                self.profile != "graph" or flow_batch_size < 2 or vocoder_shapes or duplex_hops or flow_prompt_frames):
            raise Unsupported("offline_pipeline needs batched Ascend Flow without live or HiFT graphs")
        if vocoder_shapes and self.profile != "graph":
            raise Unsupported("hift_graph_frames requires the graph profile")
        if buckets and self.profile != "graph":
            raise Unsupported("flow_graph_frames requires the graph profile")
        if type(flow_encoder_graph) is not bool or flow_encoder_graph and not buckets:
            raise ValueError("flow_encoder_graph requires flow_graph_frames")
        if (type(flow_prompt_frames) is not int or not 0 <= flow_prompt_frames <= 1494
                or flow_prompt_frames % (2 * inventory.chunk_size)
                or buckets and flow_prompt_frames >= buckets[-1]):
            raise ValueError("flow prompt must fit complete chunks inside a graph and prompt")
        self.flow_prompt_frames = flow_prompt_frames
        self._flow_prompts, self._suffix_graphs = {}, {}
        self.flow_encoder_graph = flow_encoder_graph
        if flow_graph_precision == "fp16":
            import torch_npu
            if not hasattr(torch_npu, "npu_fused_infer_attention_score"):
                raise Unsupported("fp16 flow requires npu_fused_infer_attention_score")
        self.flow_batch_size, self.flow_graph_precision = flow_batch_size, flow_graph_precision
        widths = flow_widths(flow_batch_size, flow_graph_precision, fast_decode)
        spec = ["cosyvoice2-v10", fast_decode, self.prefill_lengths, vocoder_shapes, flow_encoder_graph,
                self.device.type == "npu" and _BASE_FORMAT,
                continuous, flow_steps, first_hop, buckets, flow_batch_size,
                flow_graph_precision, self.trim_leading_ms,
                CAPACITIES if self.profile == "graph" else ()]
        if self.duplex_first_hop is not None:
            spec.append(["duplex-first-hop", self.duplex_first_hop])
        if self.duplex_hops:
            spec.append(["duplex-hops", self.duplex_hops])
            if self.trim_leading_ms:
                spec.append("duplex-reserve-960ms")
        if self.trim_leading_ms:
            spec.append("stream-onset-reserve-v1")
        if self.profile == "graph":
            spec.extend(("compact-kv-token-input-v1", "incremental-kv-buckets-v1"))
        adaptive = continuous and fast_decode and not w8a8 and 4 <= max_batch <= 8
        if adaptive:
            spec.extend(("adaptive-decode-1-2-4-v1", "ready-incremental-4-v1"))
            if self.duplex_hops:
                spec.append("live-exact-prefill-v1")
        overlap_noise = (adaptive or offline_pipeline) and flow_batch_size > 1
        if offline_pipeline:
            spec.append("offline-hift-stream-1024-v1")
        if len(widths) > 2:
            spec.append(["flow-widths", widths])
        if overlap_noise:
            spec.append("overlap-hift-noise-v1")
        if npu_prompts:
            spec.append("request-speech-tokenizer-v2-fp32")
            if device_speaker:
                spec.append("request-campplus-graph-v1-fp32")
        if flow_graph_precision == "fp16":
            spec.append("flow-btc-v1")
        if flow_prompt_frames:
            self._counts["flow_prompt"] = {}
            spec.append(["flow_prompt_frames", flow_prompt_frames])
        if grid is not None:
            spec.append([flow_schedule, list(grid)])
            if flow_schedule == "multistep":
                spec.append(MULTISTEP_WEIGHTS)
        self.max_batch, self.trace = max_batch, trace
        self.hop, self.first_hop = inventory.chunk_size, first_hop
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        self.text = Text(inventory, lexicon=lexicon)
        if lexicon is not None:
            spec.append(["pronunciation", lexicon.sha256])
        self._inventory, self._frontend = inventory, None
        # Validate all components on the host before allocating model memory on the NPU.
        def weights(name):
            return {k: v.float() for k, v in load_state(inventory, name).items()}
        self.lm = Qwen(weights("llm"), fused=self.profile in ("fused", "graph")).eval()
        self.lm.fast_decode = fast_decode
        if w8a8:
            from .quantization import apply_w8a8
            spec.append(apply_w8a8(self.lm, inventory, precision=precision, calibration=calibration,
                                   skip_layers=skip_layers, expected_sha256=calibration_sha256))
        self.model = inventory.model_ref(str(self.device), precision, fingerprint(spec))
        self.flow = Flow(weights("flow"), chunk_size=self.hop, steps=flow_steps, schedule=flow_schedule).eval()
        self.hift = HiFT(weights("hift")).eval()
        inventory.verify()
        estimate = graph_estimator(self.flow, flow_graph_precision).to(self.device) if buckets else None
        self.lm.to(device=self.device, dtype=self.dtype)
        self.flow.to(self.device)
        self.hift.to(self.device)
        self.fade = _overlap_window().to(self.device)
        self.vocoder_lock = Lock()
        self.lm_lock = Lock()
        self.decode_stream = self.decoder = self.incremental = self.acoustic_stream = None
        self.flow_graphs = []
        self.hift_graphs = {}
        if self.device.type == "npu":
            self.decode_stream = torch.npu.Stream(device=self.device)
            if flow_batch_size > 1:
                self.acoustic_stream = torch.npu.Stream(device=self.device)
            torch.npu.synchronize(self.device)
            if self.profile == "graph":
                self.decoder = DecodeGraph(self.lm, max_batch, token_input=True, adaptive=adaptive)
                if not offline_pipeline:
                    self.incremental = IncrementalGraph(self.lm, ready_width=4 if adaptive else 1)
                torch.npu.synchronize(self.device)
                self.decoder.capture(self.lm, self.decode_stream)
                if self.prefill_lengths:
                    self.decoder.record = self._record
                    for length in self.prefill_lengths:
                        graph = PrefillGraph(self.lm, length)
                        graph.capture(self.lm, self.decode_stream)
                        self.decoder.prefills[length] = graph
                if self.incremental is not None:
                    self.incremental.capture(self.lm, self.decode_stream, live_text=bool(self.duplex_hops))
                encoder = None
                if flow_encoder_graph:
                    from .encoder_graph import graph_encoder
                    encoder = graph_encoder(self.flow, buckets[-1])
                for width in widths:
                    for extent in buckets:
                        graph = FlowGraph(self.flow, extent, compute=estimate, width=width,
                                          precision=flow_graph_precision, encoder=encoder)
                        torch.npu.synchronize(self.device)
                        graph.capture(self.decode_stream)
                        self.flow_graphs.append(graph)
                        if 0 < flow_prompt_frames < extent:
                            suffix = FlowGraph(self.flow, extent, compute=estimate, width=width,
                                               precision=flow_graph_precision, prefix_frames=flow_prompt_frames)
                            torch.npu.synchronize(self.device)
                            suffix.capture(self.decode_stream)
                            self._suffix_graphs[graph] = suffix
                for width, frames in vocoder_shapes:
                    graph = HiFTGraph(self.hift, width, frames)
                    torch.npu.synchronize(self.device)
                    graph.capture(self.decode_stream)
                    self.hift_graphs[width, frames] = graph
        if npu_prompts:
            from .speech_tokenizer import NpuPrompts
            self.request_frontend = NpuPrompts(inventory, self.device, device_speaker=device_speaker)
        wait = batch_wait_ms / 1000
        self.batcher = (ContinuousBatcher(self._continuous, max_batch, wait) if continuous
                        else StreamBatcher(self._produce, max_batch, wait))
        self.acoustic = (StreamBatcher(self._produce_audio, flow_batch_size, wait, output_limit=1)
                         if flow_batch_size > 1 else None)
        self._noise_pool = (ThreadPoolExecutor(max_workers=min(flow_batch_size, 4), thread_name_prefix="cv2-hift")
                            if overlap_noise else None)
        self._vocoder_pool = self._vocoder_stream = None
        if offline_pipeline:
            self._vocoder_stream = torch.npu.Stream(device=self.device)
            self._vocoder_pool = ThreadPoolExecutor(max_workers=1, initializer=self._select_device,
                                                    thread_name_prefix="cv2-vocoder")

    @property
    def frontend(self):
        # Pack and SFT users need no ONNX sessions for synthesis. All assets
        # were pinned during load. AcousticFrontend rechecks the actual bytes
        # on first use. Never cache a partial initialization after a failure.
        with self._lifecycle:
            if self.closed:
                raise RuntimeError("model closed")
            if self._frontend is None:
                self._frontend = AcousticFrontend(self._inventory)
            return self._frontend

    def _select_device(self):
        if self.device.type == "npu":
            torch.npu.set_device(self.device)

    def _event(self, name, start, **fields):
        if self.trace is not None:
            self.trace({"event": name, "seconds": perf_counter() - start, **fields})

    def _record(self, stage, key):
        # Host-only counters. Never sync an NPU stream just for coverage.
        with self._count_lock:
            counts = self._counts[stage]
            counts[key] = counts.get(key, 0) + 1

    def execution_counts(self, *, reset=False):
        if type(reset) is not bool:
            raise ValueError("expected boolean reset")
        with self._count_lock:
            snapshot = {key: dict(value) for key, value in self._counts.items()}
            if reset:
                for value in self._counts.values():
                    value.clear()
            return snapshot

    def _produce(self, rows):
        self._select_device()
        context = torch.npu.stream(self.decode_stream) if self.decode_stream is not None else nullcontext()
        steps = (ContinuousDecode.batch(self.lm, self.decoder, rows)
                 if self.decoder is not None else self.lm.generate(rows))
        with self.lm_lock, context, closing(steps):
            start = perf_counter()
            count = 0
            for step, values in enumerate(steps):
                # Step zero is ordinary prefill even under the graph profile.
                if step == (1 if self.decoder is not None else 0):
                    self._record("decode", str(len(rows)))
                if count == 0:
                    self._event("first_token", start, batch=len(rows),
                                lengths=[2 + sum(map(len, r[:3])) for r in rows])
                count += sum(type(v) is int for v in values)
                yield values
            self._event("decode", start, batch=len(rows), tokens=count)

    @contextmanager
    def _continuous(self):
        self._select_device()
        with self.lm_lock, torch.npu.stream(self.decode_stream), closing(ContinuousDecode(self.lm, self.decoder)) as run:
            def step(lanes, admitted):
                start = perf_counter()
                result = run.step(lanes, admitted)
                if admitted:
                    self._record("decode", "prefill/" + str(len(admitted)))
                continuing = len(lanes) - len(admitted)
                if continuing:
                    self._record("decode", "replay/" + str(continuing))
                if admitted and continuing:
                    self._record("decode", f"join/{len(admitted)}/{continuing}")
                self._event("continuous_step", start, active=len(lanes), admitted=len(admitted))
                return result
            yield step

    def _tokens(self, row, text):
        if row.source:
            yield from row.source
            return
        prefix = row.prompt.text if row.mode == "zero_shot" else row.instruction
        speech = row.prompt.speech if row.mode == "zero_shot" else ()
        rng = torch.Generator().manual_seed(row.seed)
        if isinstance(text, list):
            if self.decoder is not None:
                # All graph lanes use their own prefix length and speech budget.
                prefill = 2 + len(text) + len(prefix) + len(speech)
                limit = self.decoder.slot.capacity
                if prefill + len(text) * SPEECH_LIMIT > limit:
                    raise ValueError("instruction and text exceed the decode graph context")
            yield from self.batcher.stream((text, prefix, speech, rng))
        else:
            # Only ready embedding steps can join another caller. Text intake,
            # sampling state and the full KV stay with the individual request.
            session = self.incremental.session() if self.incremental is not None else nullcontext()
            with session as decoder:
                yield from self.lm.bistream(self._input(text), prefix, speech, rng, decoder=decoder)

    def _input(self, text):
        it = iter(text)
        while True:
            check_cancelled()
            if self.closed:
                raise RuntimeError("model closed")
            try:
                yield next(it)
            except StopIteration:
                return

    def _produce_audio(self, jobs):
        self._select_device()
        with self.vocoder_lock, torch.npu.stream(self.acoustic_stream):
            if self.closed:
                raise RuntimeError("model closed")
            result = self._render(jobs)
        yield result

    @torch.inference_mode()
    def cache_flow_prompts(self, prompts):
        """Install a complete snapshot while idle. No user-generated audio enters it."""
        from .flow_prefix import prepare_prompt
        with self._lifecycle:
            if self.closed or self._users or not self.flow_prompt_frames:
                raise ValueError("need an idle model configured with flow_prompt_frames")
            self._select_device()
            graph = self.flow_graphs[0] if self.flow_graphs else None
            options = dict(compute=graph.compute, dtype=graph.dtype) if graph else {}
            tables = {}
            for p in prompts:
                data = prepare_prompt(self.flow, p, self.flow_prompt_frames, **options)
                # Retain the key object for as long as the entry exists. Two
                # registrations with equal lengths need not be the same voice.
                tables[id(p)] = p, data
            if self.device.type == "npu":
                torch.npu.synchronize(self.device)
            self._flow_prompts = tables
            return sum(t.numel() * t.element_size() for _, t in tables.values())

    def _acoustics(self, prepared):
        frames = max(job.frames for job, _ in prepared)
        graph = next((g for g in self.flow_graphs if g.extent >= frames and g.width >= len(prepared)), None)
        # A final row needs global attention. A mixed batch keeps the full
        # solve, as does an out-of-bucket FP32 fallback from a graph model.
        reuse = (graph is not None or not self.flow_graphs) and all(
            not j.final and j.flow_prompt is not None for j, _ in prepared)
        cut = self.flow_prompt_frames if reuse else 0
        if graph is None:
            if len(prepared) != 1:
                raise RuntimeError("missing batched flow graph")
            job, args = prepared[0]
            raw = [self.flow.solve(*args, prefix=job.flow_prompt, frames=cut) if reuse else self.flow.solve(*args)]
        else:
            rows = [args for _, args in prepared]
            if graph.encoder_graph is not None:
                rows = graph.encoder_graph.prepare_many(self.flow, rows)
            if reuse:
                suffix = self._suffix_graphs[graph]
                raw = suffix.solve_many(self.flow, rows, prefixes=[j.flow_prompt for j, _ in prepared])
            else:
                raw = graph.solve_many(self.flow, rows)
        if reuse:
            self._record("flow_prompt", f"{cut}/{len(prepared)}")
        mels = [x[:, :, job.prompt[1].shape[1] + 2 * job.offset - cut:].float()
                for x, (job, _) in zip(raw, prepared, strict=True)]
        return mels, graph

    @torch.inference_mode()
    def _render(self, jobs):
        """One writer on a dedicated stream, including all per-speaker overlap state."""
        check_cancelled()
        start = perf_counter()
        results = [None] * len(jobs)
        fits, singles = [], []
        largest = max((g.extent for g in self.flow_graphs), default=0)
        for index, job in enumerate(jobs):
            try:
                ids = torch.tensor([job.prefix], dtype=torch.int32, device=self.device)
                if job.frames <= largest and getattr(self, "flow_encoder_graph", False):
                    self.flow.validate_prefix(ids, job.prompt[0], job.prompt[1], final=job.final)
                    args = (ids, *job.prompt, job.final)
                else:
                    args = self.flow.prepare(ids, *job.prompt, final=job.final)
            except (ValueError, RuntimeError) as exc:
                results[index] = exc.with_traceback(None)
                continue
            if job.frames <= largest:
                fits.append((index, job, args))
            else:
                singles.append([(index, job, args)])
        for group in ([fits] if fits else []) + singles:
            check_cancelled()
            try:
                mels, graph = self._acoustics([(j, args) for _, j, args in group])
            except (ValueError, RuntimeError) as exc:
                for i, _, _ in group:
                    results[i] = (RuntimeError("batched flow solve failed") if len(group) > 1
                                  else exc.with_traceback(None))
                start = perf_counter()
                continue
            if self.trace is not None and self.device.type == "npu":
                torch.npu.synchronize(self.device)
            fmt = self.flow_graph_precision
            if graph is not None and graph.encoder_graph is not None:
                fmt += "+encoder"
            self._record("flow", (f"{fmt}/{graph.extent}/{graph.width}/{len(group)}"
                                  if graph is not None else "fp32/0/1/1"))
            self._event("flow", start, **self._flow_event(group, graph))
            if getattr(self, "_vocoder_pool", None) is None:
                self._vocode_group(group, mels, results)
            else:
                self._submit_vocoder(group, mels, results)
            start = perf_counter()
        return results

    def _flow_event(self, group, graph):
        job = group[0][1]
        return dict(tokens=sum(len(j.prefix) for _, j, _ in group), final=all(j.final for _, j, _ in group),
                    frames=job.frames if len(group) == 1 else [j.frames for _, j, _ in group],
                    batch=len(group), graph_frames=graph.extent if graph else None,
                    graph_batch=graph.width if graph else None,
                    encoder_graph=bool(graph and graph.encoder_graph is not None),
                    precision=self.flow_graph_precision if graph else "fp32",
                    fallback="outside flow graph sizes" if self.flow_graphs and graph is None else None)

    def _submit_vocoder(self, group, mels, results):
        # A replay can reuse the Flow graph outputs as soon as this method
        # returns. Copy on its producer stream before releasing that graph.
        owned = [mel.clone() for mel in mels]
        ready = torch.npu.Event()
        ready.record(self.acoustic_stream)
        rows = [(i, job, None) for i, job, _ in group]
        future = self._vocoder_pool.submit(self._vocode_ready, ready, rows, owned, len(results))
        for index, _, _ in rows:
            results[index] = _PendingAudio(future, index)

    @torch.inference_mode()
    def _vocode_ready(self, ready, group, mels, count):
        output = [None] * count
        with torch.npu.stream(self._vocoder_stream):
            self._vocoder_stream.wait_event(ready)
            try:
                self._vocode_group(group, mels, output)
            finally:
                # Keep all cross-stream input allocations alive even if an
                # exception prevents the normal blocking copy to the host.
                self._vocoder_stream.synchronize()
        return output

    def _vocode_group(self, group, mels, results):
        # The vocoder is non-causal. Never right-pad a short row to match a
        # neighbour. Only the true length including any overlap can be shared.
        lengths = {}
        for (index, job, _), mel in zip(group, mels, strict=True):
            if job.speed != 1.0:
                mel = F.interpolate(mel, size=max(1, int(mel.shape[-1] / job.speed)),
                                    mode="linear", align_corners=False)
            if job.previous:
                mel = torch.cat((job.previous[0], mel), dim=-1)
            lengths.setdefault(mel.shape[-1], []).append((index, job, mel))
        for frames, rows in lengths.items():
            limit = max(1, HIFT_BATCH_FRAMES // frames)
            for offset in range(0, len(rows), limit):
                check_cancelled()
                batch = rows[offset:offset+limit]
                graph = getattr(self, "hift_graphs", {}).get((len(batch), frames))
                vocoder = graph or self.hift
                start = perf_counter()
                try:
                    if len(batch) == 1:
                        _, job, mel = batch[0]
                        wave, source = vocoder(mel, job.rng, job.previous[1] if job.previous else None)
                    else:
                        wave, source = vocoder(torch.cat([mel for _, _, mel in batch]),
                                               [j.rng for _, j, _ in batch],
                                               [j.previous[1] if j.previous else None for _, j, _ in batch])
                except (ValueError, RuntimeError) as exc:
                    for i, _, _ in batch:
                        results[i] = (RuntimeError("batched vocoder failed") if len(batch) > 1
                                      else exc.with_traceback(None))
                    continue
                for r, (i, job, mel) in enumerate(batch):
                    try:
                        results[i] = self._finish_audio(mel, wave[r:r+1], source[r:r+1], job)
                    except (ValueError, RuntimeError) as exc:
                        results[i] = exc.with_traceback(None)
                self._record("hift", f"graph/{frames}/{len(batch)}" if graph else str(len(batch)))
                self._event("hift", start, batch=len(batch), frames=frames, graph=graph is not None,
                            final=all(j.final for _, j, _ in batch),
                            samples=sum(results[i][0].numel() for i, _, _ in batch
                                        if not isinstance(results[i], BaseException)))

    def _finish_audio(self, mel, wave, source, job):
        previous = job.previous
        if previous:
            wave[:, :SAMPLES] = wave[:, :SAMPLES] * self.fade[:SAMPLES] + previous[2] * self.fade[SAMPLES:]
        tail = None
        if not job.final:
            if wave.shape[-1] <= SAMPLES:
                raise RuntimeError("first chunk shorter than HiFT overlap")
            tail = (mel[:, :, -OVERLAP:].clone(), source[:, :, -SAMPLES:].clone(), wave[:, -SAMPLES:].clone())
            wave = wave[:, :-SAMPLES]
        # A host result is consumable when yielded, independent of device scheduling.
        audio = wave.to("cpu", copy=True).contiguous()
        if not audio.numel() or not torch.isfinite(audio).all():
            raise RuntimeError("invalid generated speech")
        return audio, tail

    def run(self, row, *, stream):
        if getattr(self, "_vocoder_pool", None) is not None and (
                stream or not row.source and not isinstance(row.text, str)):
            raise Unsupported("offline_pipeline requires stream=False and complete input")
        with self._lifecycle:
            if self.closed:
                raise RuntimeError("model closed")
            self._users += 1
        try:
            chunks = self._run(row, stream=stream)
            if self.trim_leading_ms and row.mode != "vc":
                live = bool(self.duplex_hops) and not isinstance(row.text, str)
                yield from trim_leading(chunks, self.trim_leading_ms, trace=self.trace, stream=stream, duplex=live)
            else:
                yield from chunks
        finally:
            with self._lifecycle:
                self._users -= 1
                self._release_if_idle()

    def _run(self, row, *, stream):
        check_cancelled()
        if self.closed:
            raise RuntimeError("model closed")
        if type(row.speed) not in (int, float) or not 0.5 <= row.speed <= 2 or (stream and row.speed != 1):
            raise ValueError("speed must be 0.5..2 and 1 for streams")
        self._select_device()
        p = row.prompt
        entry = self._flow_prompts.get(id(p)) if stream else None
        flow_prompt = entry[1] if entry is not None and entry[0] is p else None
        prompt = (torch.tensor([p.speech], dtype=torch.int32, device=self.device),
                  p.mel.to(self.device), p.embedding.to(self.device))
        if row.source:
            texts = [None]
        elif isinstance(row.text, str):
            texts = self.text.segments(row.text, row.text_frontend, limit=SEGMENT_LIMIT, language=row.text_language)
        else:
            texts = [self.text.incremental(row.text)]
        # Distinct generators keep the output independent of worker scheduling.
        rng = torch.Generator().manual_seed(row.seed)
        for index, text in enumerate(texts):
            check_cancelled()
            if self.closed:
                raise RuntimeError("model closed")
            segment = replace(row, seed=(row.seed + index) % 2**63)
            state = None
            with closing(self._tokens(segment, text)) as ids:
                if not stream:
                    ids = offline_ids(self, segment, text, ids)
                # Additional early audio only for live text. Whole utterances,
                # source audio and offline synthesis keep their original cadence.
                live = stream and not row.source and not isinstance(row.text, str)
                first = self.duplex_first_hop if live and self.duplex_first_hop is not None else self.first_hop
                extra = self.duplex_hops if live else ()
                for prefix, offset, final in _segments(ids, len(p.speech), stream, self.hop, first, extra):
                    check_cancelled()
                    job = _Audio(prefix, offset, final, prompt, rng, state, row.speed, None if final else flow_prompt)
                    if self.acoustic is not None:
                        if self._noise_pool is not None:
                            # The caller waits for this chunk before enqueueing the next.
                            # Only this request ever accesses its vocoder generator.
                            limit = 1024 if self._vocoder_pool is not None else 256
                            job = job.start_noise(self._noise_pool, limit)
                        with closing(self.acoustic.stream(job)) as chunks:
                            item = next(chunks)
                        # Wait on the requesting thread, never on the Flow worker.
                        audio, state = item.resolve() if isinstance(item, _PendingAudio) else item
                    else:
                        with self.vocoder_lock:
                            if self.closed:
                                raise RuntimeError("model closed")
                            result = self._render([job])[0]
                            if isinstance(result, BaseException):
                                raise result
                            audio, state = result
                    yield {"tts_speech": audio}
                    check_cancelled()
                    if self.closed:
                        raise RuntimeError("model closed")

    def close(self):
        with self._lifecycle:
            if self.closed:
                return
            self.closed = True
        self.batcher.close()
        if self.acoustic is not None:
            self.acoustic.close()
        with self._lifecycle:
            self._stopped = True
            self._release_if_idle()

    def _release_if_idle(self):
        # A caller may close the model while a generator is suspended at
        # a yield. Its buffers live until the iterator closes or resumes.
        if not self._stopped or self._users or self._released:
            return
        self._select_device()
        if getattr(self, "_vocoder_pool", None) is not None:
            self._vocoder_pool.shutdown(wait=True, cancel_futures=True)
            self._vocoder_pool = self._vocoder_stream = None
        if self.decode_stream is not None:
            torch.npu.synchronize(self.device)
        if self.decoder is not None:
            self.decoder.close()
        if self.incremental is not None:
            self.incremental.close()
        for graph in self.flow_graphs:
            graph.close()
        self.flow_graphs.clear()
        for graph in getattr(self, "_suffix_graphs", {}).values():
            graph.close()
        self._flow_prompts, self._suffix_graphs = {}, {}
        for graph in getattr(self, "hift_graphs", {}).values():
            graph.close()
        self.hift_graphs = {}
        if getattr(self, "_noise_pool", None) is not None:
            self._noise_pool.shutdown(wait=True, cancel_futures=True)
            self._noise_pool = None
        self.incremental = self.decoder = self.decode_stream = self.batcher = None
        self.acoustic_stream = self.acoustic = None
        if getattr(self, "request_frontend", None) is not None:
            self.request_frontend.close()
        self._inventory = self._frontend = self.request_frontend = self.text = None
        self.lm = self.flow = self.hift = self.fade = None
        self._released = True
