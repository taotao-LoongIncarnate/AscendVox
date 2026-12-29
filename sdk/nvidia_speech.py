"""Resident inference engine shared by the NVIDIA speech adapters."""
from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from importlib.util import find_spec
from threading import RLock
from weakref import WeakSet

import torch
from torch.nn import functional as F

from core.contract import ModelRef
from core.graph import fingerprint
from core.runtime import Unsupported

from models.fastconformer.adapter import Adapter, Batch, catalog
from models.fastconformer.frontend import MatrixFrontend, waveform
from models.fastconformer.graphs import GraphPool
from models.fastconformer.network import Architecture, construct
from models.fastconformer.source import load_source


# torch_npu's format policy is process-wide. Serialize our temporary
# changes, including during a graph capture, and restore the caller's value.
_NPU_CONFIG = RLock()


@contextmanager
def _base_format(device):
    import torch_npu

    with _NPU_CONFIG, torch.npu.device(device):
        # torch_npu 2.9 exposes a write-only configuration property. The
        # unset value ("") and an explicitly selected mode must stay distinct.
        backend = torch_npu._C
        previous = backend._npu_getOption("ALLOW_INTERNAL_FORMAT")
        if isinstance(previous, bytes):
            previous = previous.decode("ascii")
        if previous not in ("", "enable", "disable"):
            raise Unsupported("unrecognized Ascend internal format setting")
        try:
            if previous != "disable":
                torch.npu.config.allow_internal_format = False
            yield
        finally:
            if previous != "disable":
                backend._npu_setOption({"ALLOW_INTERNAL_FORMAT": previous})


@dataclass(frozen=True)
class Hypothesis:
    text: str
    y_sequence: tuple[int, ...]
    timestamp: tuple[int, ...]
    duration: tuple[int, ...]
    execution: object
    stop: str = "end_of_audio"
    decisions: int = 0
    prompt_ids: tuple[int, ...] = ()


def _device(device, precision):
    if not isinstance(device, str):
        raise ValueError("expected a device name")
    reason = "requested device"
    if device in ("auto", "npu") or device.startswith("npu:"):
        if find_spec("torch_npu") is not None:
            import torch_npu  # registers the private-use device
        if device == "auto":
            if hasattr(torch, "npu") and torch.npu.is_available():
                device, reason = "npu:0", "available Ascend device"
            else:
                device, reason = "cpu", "no available Ascend device"
        elif not hasattr(torch, "npu") or not torch.npu.is_available():
            raise Unsupported("requested Ascend device is unavailable")
    target = torch.device(device)
    if target.type == "npu":
        target = torch.device("npu", target.index if target.index is not None else 0)
        if target.index >= torch.npu.device_count():
            raise Unsupported("requested Ascend index is unavailable")
    elif target.type == "cuda":
        if not torch.cuda.is_available():
            raise Unsupported("requested CUDA device is unavailable")
        target = torch.device("cuda", target.index if target.index is not None else 0)
    elif device != "cpu":
        raise Unsupported("choose cpu, npu[:index] or cuda[:index]")
    if precision == "auto":
        precision = "float32" if target.type == "cpu" else "float16"
    if precision not in ("float32", "float16", "bfloat16"):
        raise ValueError("expected float32, float16 or bfloat16")
    return target, getattr(torch, precision), precision, reason


class Engine:
    def _load_source(self, source, *, expected_id):
        return load_source(source, expected_id=expected_id)

    def __init__(self, source, *, family=None, device="auto", precision="auto", profile="auto",
                 expected_id=None, head=None, context=None, languages=None, max_batch=64,
                 decoder="auto", block_size=8, frame_bucket=32, max_graphs=8, attention_tile=256,
                 pack_gates=False, kernel_dir=None, expected_kernel_id=None, replay_interval=0,
                 frontend="stft", fuse_gates=False, fuse_input=False, fuse_norm=False, fusion_attention=False,
                 coalesce_stream=False, tail_block_size=0, batch_subsample=False):
        from sdk import Client, Runtime

        if profile not in ("auto", "eager", "packed", "graph"):
            raise Unsupported("unknown FastConformer profile")
        if frontend not in ("stft", "dft"):
            raise Unsupported("choose stft or dft")
        self.frontend = frontend
        self.matrix = None
        if type(coalesce_stream) is not bool:
            raise ValueError("coalesce_stream must be boolean")
        self.coalesce_stream = coalesce_stream
        if type(batch_subsample) is not bool:
            raise ValueError("batch_subsample must be boolean")
        self.batch_subsample = batch_subsample
        for n, limit, field in ((max_batch, 1024, "max_batch"), (block_size, 64, "block_size"),
                                (frame_bucket, 2048, "frame_bucket"), (max_graphs, 128, "max_graphs"),
                                (attention_tile, 65536, "attention_tile")):
            if type(n) is not int or not 1 <= n <= limit:
                raise ValueError(f"expected {field} in 1..{limit}")
        self.device, self.dtype, precision, self.reason = _device(device, precision)
        if type(fuse_norm) is not bool or type(fusion_attention) is not bool:
            raise ValueError("encoder fusion options must be boolean")
        self.fuse_norm, self.fusion_attention = fuse_norm, fusion_attention
        if (fuse_norm or fusion_attention) and (self.device.type != "npu" or self.dtype != torch.float16
                                               or profile == "eager"):
            raise Unsupported("encoder fusion requires packed or graph execution and an FP16 NPU")
        if kernel_dir is None and expected_kernel_id is not None:
            raise ValueError("a kernel identity requires a trusted kernel directory")
        if type(fuse_gates) is not bool or fuse_gates and (kernel_dir is None or not pack_gates):
            raise Unsupported("fused gates require gate packing and a trusted kernel directory")
        self.gate = fuse_gates
        if type(fuse_input) is not bool or fuse_input and (kernel_dir is None or not pack_gates):
            raise Unsupported("fused predictor input requires gate packing and a trusted kernel directory")
        self.decision_input = fuse_input
        if kernel_dir is not None and (profile == "eager" or self.device.type != "npu"
                                       or precision != "float16"):
            raise Unsupported("temporal kernels require packed or graph execution and an FP16 NPU")
        self.graph_capable = (self.device.type == "npu" and hasattr(torch.npu, "NPUGraph")
                              and hasattr(torch.npu, "graph"))
        if profile == "graph" and not self.graph_capable:
            raise Unsupported("graph requires an available graph-capable Ascend device")
        self.allow_internal_format = False if self.device.type == "npu" else None
        self._sessions = WeakSet()
        self.profile, self.decoder, self.block_size = profile, decoder, block_size
        self.frame_bucket = frame_bucket
        self.disabled = ""
        self.lock = RLock()
        self.closed = False
        self.max_batch = max_batch
        self.default_batch, self.tuning_id = min(4, max_batch), None
        self.default_order = "fifo"
        self.counts = Counter()
        self._positions = OrderedDict()
        self._bytes = 0
        bundle = self._load_source(source, expected_id=expected_id)
        arch = Architecture.read(bundle)
        if family is not None and family != arch.family:
            raise ValueError("checkpoint belongs to " + arch.family)
        # A shared encoder or transducer library alone never grants a model route.
        from ascendvox import registry
        registry().get(arch.family)
        if (coalesce_stream or batch_subsample) and (arch.family != "nemotron" or frontend != "stft"):
            raise Unsupported("stream frontend options require Nemotron with incremental features")
        net = construct(bundle, arch, head=head, languages=languages, context=context)
        self.network = net
        self.sample_rate = arch.frontend.rate
        self.minimum_samples = arch.frontend.hop
        self.frame_seconds = arch.frontend.hop * arch.encoder.factor / self.sample_rate
        self.vocab_size = arch.vocabulary
        modes = ("auto", "eager", "reference")
        if net.kind in ("tdt", "rnnt"):
            modes += ("blocked",)
            if decoder not in ("auto", "blocked"):
                self.disabled = "decoder graphs require blocked execution"
        if net.kind == "canary":
            modes = ("auto", "eager", "sdpa", "packed")
            if decoder == "packed" and profile == "eager":
                raise Unsupported("packed Canary projections require an optimized profile")
        if decoder not in modes:
            raise Unsupported(f"{decoder!r} is unavailable for {net.kind}")
        if profile == "graph" and self.disabled:
            raise Unsupported(self.disabled)
        self.transducer = net.kind in ("tdt", "rnnt")
        if type(replay_interval) is not int or not 0 <= replay_interval <= 8:
            raise ValueError("replay_interval must be in 0..8")
        if replay_interval and (profile != "graph" or not self.transducer):
            raise Unsupported("grouped replay requires an explicit TDT or RNNT graph profile")
        self.replay_interval = replay_interval
        if type(tail_block_size) is not int or not 0 <= tail_block_size <= 64:
            raise ValueError("tail_block_size must be in 0..64")
        if tail_block_size and (arch.family != "nemotron" or not replay_interval or frontend != "stft"
                                or tail_block_size == block_size or max_graphs < 3):
            raise Unsupported("a stream tail needs Nemotron graph replay, distinct block sizes and three graph slots")
        self.tail_block_size = tail_block_size
        self._warming_streams = False
        if type(pack_gates) is not bool or pack_gates and (
                not self.transducer or decoder == "reference" or profile == "eager"):
            raise Unsupported("gate packing requires a packed TDT/RNNT decoder")
        spec = arch.encoder
        if fuse_norm or fusion_attention:
            from functools import partial
            import torch_npu
            from kernels.transformer import biased_attention, capabilities, residual_norm

            supported = capabilities(torch_npu, spec)
            if fuse_norm and not supported["fuse_norm"]:
                raise Unsupported("residual fusion needs npu_add_layer_norm and an aligned FP16 block")
            if fusion_attention and not supported["fusion_attention"]:
                raise Unsupported("relative fusion needs npu_fusion_attention and aligned heads up to 256")
            net.encoder.bind_fusions(add_norm=partial(residual_norm, torch_npu) if fuse_norm else None,
                                     attend=partial(biased_attention, torch_npu) if fusion_attention else None)
        temporal = None
        self.kernel_id = None
        self.depthwise = self.causal_depthwise = self.decision = False
        if kernel_dir is not None:
            from kernels.temporal import Temporal

            self.depthwise = Temporal.compatible(spec.width, spec.kernel, spec.causal, spec.layer_norm)
            self.causal_depthwise = Temporal.supports_causal(spec)
            self.decision = decoder != "reference" and Temporal.accepts_head(net.head)
            if self.decision_input and not (self.decision and Temporal.accepts_input(net.head)):
                raise Unsupported("fused predictor input requires a compatible TDT or RNNT embedding")
            if self.gate and not Temporal.accepts_gate(net.head):
                raise Unsupported("fused gates require a compatible unprojected LSTM")
            if not (self.depthwise or self.causal_depthwise or self.decision or self.gate):
                raise Unsupported("the temporal package has no compatible operator for this model")
            temporal = Temporal(torch, kernel_dir, self.device, expected_kernel_id)
            self.kernel_id = temporal.kernel_id
        self.layout = (spec.features, spec.channels, spec.factor, spec.width, spec.heads, spec.layers,
                       spec.kernel, arch.vocabulary)
        settings = [bundle.metadata, bundle.vocabulary, net.kind, net.encoder.context,
                    getattr(net.codec, "languages", ()), decoder, block_size, frame_bucket,
                    attention_tile, pack_gates, self.kernel_id, replay_interval, frontend, self.gate,
                    self.decision_input]
        if fuse_norm or fusion_attention:
            settings.extend((fuse_norm, fusion_attention))
        if coalesce_stream:
            settings.append("coalesce_stream")
        if batch_subsample:
            settings.append("batch_subsample")
        if tail_block_size:
            settings.extend(("stream_tail", tail_block_size))
        identity = fingerprint(settings)
        self.ref = ModelRef(arch.family, bundle.model_id, bundle.weights, identity, str(self.device), precision)
        self.model_id = self.ref.model_id
        self.graphs = GraphPool(self.ref, max_graphs)
        net.encoder.tile = attention_tile
        # Keep the state_dict on CPU only until any weight changes (folding,
        # casting and transfer) have completed. Never reuse another model's cache.
        del bundle
        with self.device_context(), torch.no_grad():
            if frontend == "dft":
                self.matrix = MatrixFrontend(net.frontend, self.device)
            if profile != "eager":
                net.encoder.optimize()
            if net.kind == "canary" and decoder == "packed":
                net.head.pack_projections()
            for module in (net.encoder, net.head, net.prompt):
                if module is not None:
                    module.to(device=self.device, dtype=self.dtype)
            if pack_gates:
                net.head.pack_gates()
            if self.depthwise or self.causal_depthwise:
                for layer in net.encoder.layers:
                    layer.conv.bind(temporal)
            if self.decision:
                if self.decision_input:
                    net.head.decision_input_kernel = temporal.decide_input
                else:
                    net.head.decision_kernel = temporal.decide
                net.head.gather_kernel = temporal.gather
            if self.gate:
                net.head.gate_kernel = temporal.gate
        self.client = Client(Runtime(catalog(self.ref, self.layout, max_batch, self.graph_capable,
                                             self.depthwise, self.decision, self.matrix is not None, self.gate,
                                             self.decision_input, self.causal_depthwise, fuse_norm, fusion_attention))
                             .register(Adapter(self)))

    def device_context(self):
        if self.device.type == "npu":
            return _base_format(self.device)
        if self.device.type == "cuda":
            return torch.cuda.device(self.device)
        return nullcontext()

    def options(self, batch):
        if self.network.kind == "canary":
            if batch.language is not None:
                raise ValueError("use source_lang and target_lang for Canary")
            prompts = self.network.codec.batch(len(batch.audio), batch.source_lang, batch.target_lang, batch.pnc)
            return dict(prompts=prompts, max_new_tokens=batch.max_new_tokens)
        if any(v is not None for v in (batch.source_lang, batch.target_lang, batch.pnc, batch.max_new_tokens)):
            raise Unsupported("only Canary accepts source/target, punctuation or a generation limit")
        return dict(languages=tuple(self.network.language(v) for v in batch.column(batch.language)))

    def validate_transcription(self, *, language=None, source_lang=None, target_lang=None, pnc=None):
        """Validate a single request's prompts before it can join a batch."""
        if self.closed:
            raise Unsupported("released FastConformer session")
        if any(v is not None and (not isinstance(v, str) or not v or len(v) > 64)
               for v in (language, source_lang, target_lang)) or (pnc is not None and type(pnc) is not bool):
            raise ValueError("expected scalar language codes and a boolean punctuation flag")
        self.options(Batch((None,), language, source_lang, target_lang, pnc))

    def positions(self, steps, counts):
        enc = self.network.encoder
        if steps in self._positions:
            counts["position_hits"] += 1
            self._positions.move_to_end(steps)
            return self._positions[steps]
        counts["position_builds"] += 1
        size = (2 * steps - 1) * enc.spec.width * enc.spec.layers * self.dtype.itemsize
        if not enc.packed or size > 128 << 20:
            return enc.positions(steps, project=False)
        while self._positions and self._bytes + size > 128 << 20:
            n, _ = self._positions.popitem(last=False)
            self._bytes -= (2 * n - 1) * enc.spec.width * enc.spec.layers * self.dtype.itemsize
        result = enc.positions(steps, project=True)
        self._positions[steps] = result
        self._bytes += size
        return result

    def encode(self, features, lengths, plan, counts, *, frame_multiple=None):
        net = self.network
        enc = net.encoder
        graph = plan.profile == "graph"
        if self.matrix is not None:
            steps = features.shape[1] // net.arch.frontend.hop
            valid = lengths // net.arch.frontend.hop
            x = features.to(self.device)
            counts["dft_batches"] += 1
        else:
            valid = lengths
            if graph and net.kind != "canary":
                multiple = (frame_multiple or self.frame_bucket) * enc.spec.factor
                pad = -features.shape[1] % multiple
                features = F.pad(features, (0, 0, 0, pad))
            steps = features.shape[1]
            x = features.to(self.device, dtype=self.dtype)
        extent = enc.spec.reduced(steps)
        n = lengths.to(self.device)
        counts["encoder_batches"] += 1
        if self.depthwise:
            counts["ascendc_depthwise_silu"] += enc.spec.layers
        if self.causal_depthwise:
            counts["ascendc_causal9"] += enc.spec.layers
        counts["valid_mel_frames"] += int(valid.sum())
        counts["physical_mel_frames"] += len(x) * steps
        counts["valid_encoder_frames"] += int(enc.spec.reduced(valid).sum())
        counts["physical_encoder_frames"] += len(x) * extent
        # Positions are immutable and shared across batch widths. The slot
        # retains its own reference even if the position cache evicts an entry.
        matrix, dtype = self.matrix, self.dtype
        def step(data, sizes):
            if matrix is not None:
                data, sizes = matrix(data, sizes)
                data = data.to(dtype=dtype)
            return enc(data, sizes, pos)
        pos = self.positions(extent, counts)
        if not graph:
            return step(x, n)
        return self.graphs.run(self.ref, "encoder", plan.graph_key, step, (x, n), counts)

    def _decoder_replay(self, plan, counts):
        previous = None

        def replay(fn, width, *values):
            nonlocal previous
            # Silence may complete in the first block. Prime the optional
            # shorter graph with the same input geometry before doing any
            # useful decoding. Discard its outputs, including predictor state.
            if self._warming_streams and previous is None and self.tail_block_size:
                tail = self.tail_block_size
                self.graphs.run(self.ref, "decoder", (plan.graph_key, tail),
                                lambda *args: fn(tail, *args), values, counts)
                counts["decoder_tail_warmups"] += 1
            # Only a consecutive use of the same graph has the immutable
            # encoder, lengths and lookup for *this* chunk in its buffers.
            # An existing tail graph may still contain another session's data.
            skip = 3 if self.replay_interval and previous == width else 0
            result = self.graphs.run(self.ref, "decoder", (plan.graph_key, width),
                                     lambda *args: fn(width, *args), values, counts, skip_prefix=skip)
            previous = width
            return result

        return replay

    def decode(self, x, lengths, options, plan, counts, *, state=None):
        net = self.network
        opts = dict(options)
        if net.kind != "canary":
            x = net.condition(x, opts.pop("languages"))
            opts["state"] = state
        if self.transducer:
            opts["block_size"] = self.block_size
            if plan.profile == "graph":
                opts["block_runner"] = self._decoder_replay(plan, counts)
                if self.replay_interval:
                    opts["replay_interval"] = self.replay_interval
                    if self.tail_block_size and plan.request.operation == "online":
                        opts["tail_block_size"] = self.tail_block_size
        result, next_state, counters = net.head(x, lengths, strategy=self.decoder, **opts)
        counts.update(counters)
        return result, next_state

    def execution(self, plan, counts):
        from ascendvox import Execution
        spec = self.network.encoder.spec
        batches = counts.get("encoder_batches", 0) + counts.get("stream_batches", 0)
        if self.dtype == torch.float16 and spec.scale and batches:
            counts["fp32_scaled_residual_batches"] = batches
        if self.fuse_norm and batches:
            counts["npu_add_layer_norm"] = 4 * (spec.layers - int(spec.scale)) * batches
        if self.fusion_attention and batches:
            counts["npu_fusion_attention_layers"] = spec.layers * batches
        if self.decision:
            if self.decision_input:
                counts["ascendc_decision_input"] = counts["decoder_decision_input_calls"]
            else:
                counts["ascendc_decision"] = counts["decoder_joint_calls"]
            counts["ascendc_gather_joint"] = counts["decoder_joint_calls"]
        if self.gate:
            counts["ascendc_lstm_gate"] = counts["decoder_gate_kernel_calls"]
        self.counts.update(counts)
        return Execution(self.ref.family, self.model_id, self.ref.device, self.ref.precision,
                         plan.profile, self.reason, "none", plan.rejected, dict(counts))

    @torch.inference_mode()
    def infer(self, plan, batch):
        with self.lock, self.device_context():
            if self.closed or plan.request.model != self.ref:
                raise Unsupported("released FastConformer session")
            net = self.network
            options = self.options(batch)
            counts = Counter()
            if batch.frame_multiple is not None:
                counts["planned_bucket_batches"] = 1
            audio = [waveform(x, self.sample_rate) for x in batch.audio]
            if self.matrix is None:
                features, lengths = net.frontend(audio)
            else:
                bucket = plan.profile == "graph" and net.kind != "canary"
                multiple = (batch.frame_multiple or self.frame_bucket) * net.arch.encoder.factor if bucket else 1
                features, lengths = self.matrix.prepare(audio, multiple)
            encoded, sizes = self.encode(features, lengths, plan, counts, frame_multiple=batch.frame_multiple)
            decoded, _ = self.decode(encoded, sizes, options, plan, counts)
            receipt = self.execution(plan, counts)
            return [Hypothesis(net.codec.decode(row.ids), row.ids, row.frames, row.durations, receipt,
                               getattr(row, "stop", "end_of_audio"), getattr(row, "decisions", 0),
                               options["prompts"][i].ids if "prompts" in options else ())
                    for i, row in enumerate(decoded)]

    def transcribe(self, audio, *, batch_size=None, return_hypotheses=False, language=None, source_lang=None,
                   target_lang=None, pnc=None, max_new_tokens=None, order=None):
        """NeMo-style list of strings or hypotheses, in original input order."""
        from core.batching import chunked

        if batch_size is None:
            batch_size = self.default_batch
        if order is None:
            order = self.default_order
        if type(batch_size) is not int or not 1 <= batch_size <= self.max_batch:
            raise ValueError("invalid physical batch size")
        if order not in ("fifo", "duration", "throughput", "compact", "balanced"):
            raise ValueError("expected fifo, duration, throughput, compact or balanced ordering")
        if order in ("compact", "balanced") and (self.profile != "graph" or self.ref.family == "canary"):
            raise Unsupported("compact and balanced orders require an explicit Parakeet or Nemotron graph profile")
        items = list(audio) if isinstance(audio, (tuple, list)) else [audio]
        output = [None] * len(items)
        if self.closed:
            raise Unsupported("released FastConformer session")
        if not items:
            return []
        ids = list(range(len(items)))
        if order != "fifo":
            from models.fastconformer.orders import samples, plan_groups
            from core.batching import order as schedule
            sizes = [samples(x) for x in items]
            ids = schedule(ids, "duration", length=sizes.__getitem__, rank=None, limits=())
        batch = Batch(tuple(items), language, source_lang, target_lang, pnc, max_new_tokens)
        batch.validate()
        groups = list(chunked(ids, batch_size))
        multiples = [None] * len(groups)
        if (order in ("throughput", "compact", "balanced") and self.profile in ("graph", "auto") and self.graph_capable
                and not self.disabled and self.network.kind != "canary"):
            limits = dict(self.recording_layout(), slots=self.graphs.capacity // (2 if self.transducer else 1))
            if order in ("compact", "balanced"):
                from models.fastconformer.orders import balanced_order, compact_order
                plan = balanced_order if order == "balanced" else compact_order
                groups, multiples = plan(sizes, ids, batch_size, **limits)
            else:
                multiples = plan_groups(sizes, groups, **limits)
        mode = "single" if len(items) == 1 else "batch"
        # NeMo 2.6.2 merges even a single Canary recording at the end of
        # transcribe(). A batch tail of one still belongs to a batch request.
        finish_canary = mode == "single" and self.ref.family == "canary"
        for group, multiple in zip(groups, multiples, strict=True):
            data = batch.select(group, multiple)
            task = data.task()
            result = self.client.run_task(self.ref, task, data, mode=mode, width=len(group), profile=self.profile)
            for index, hyp in zip(group, result, strict=True):
                if finish_canary:
                    text = hyp.text.strip()
                    if text != hyp.text:
                        hyp = replace(hyp, text=text)
                output[index] = hyp if return_hypotheses else hyp.text
        return output

    def recording_layout(self):
        arch = self.network.arch
        return dict(hop=arch.frontend.hop, pad_to=arch.frontend.pad_to, factor=arch.encoder.factor,
                    quantum=self.frame_bucket)

    def recording_extent(self, samples):
        from models.fastconformer.orders import recording_extent
        return recording_extent(samples, **self.recording_layout())

    def warm_recordings(self, *, batch_size, recording_seconds, fixed_width=False):
        """Capture the entire Parakeet HTTP recording envelope before admitting traffic.

        Synthetic audio is never mixed with customer inputs. Count every
        shape used by the dispatch policy, including the last partial bucket.
        A larger envelope needs a new session. Call once before serving.
        """
        from itertools import islice
        from time import perf_counter_ns
        from models.fastconformer.orders import recording_shapes

        with self.lock:
            if self.closed or self.ref.family != "parakeet" or self.profile != "graph":
                raise Unsupported("recording warmup requires a live Parakeet graph session")
            if self.graphs.slots:
                raise Unsupported("warm recordings before the first request")
            if (type(fixed_width) is not bool
                    or type(batch_size) is not int or not 1 <= batch_size <= min(512, self.max_batch)
                    or type(recording_seconds) is not int or not 1 <= recording_seconds <= 600):
                raise ValueError("invalid recording warmup limits")
            layout = self.recording_layout()
            widths = (batch_size,) if fixed_width else range(1, batch_size + 1)
            per_length = len(widths) * (2 if self.transducer else 1)
            limit = self.sample_rate * recording_seconds
            shapes = list(islice(recording_shapes(limit, **layout), self.graphs.capacity // per_length + 1))
            expected = per_length * len(shapes)
            if not shapes or expected > self.graphs.capacity:
                raise ValueError("recording limits do not fit max_graphs, adjust frame_bucket or capacity")
            before = self.counts.copy()
            start = perf_counter_ns()
            for _, samples in shapes:
                row = torch.zeros(samples, dtype=torch.float32)
                for width in widths:
                    self.transcribe([row] * width, batch_size=width, order="fifo")
            torch.npu.synchronize(self.device)
            counts = self.counts - before
            batches = len(widths) * len(shapes)
            if (len(self.graphs.slots) != expected or counts["graph_evictions"]
                    or counts["encoder_captures"] != batches
                    or counts["decoder_captures"] != (batches if self.transducer else 0)):
                raise RuntimeError("incomplete Parakeet recording graph coverage")
            return dict(layout=layout, shapes=[list(s) for s in shapes], transducer=self.transducer,
                        fixed_width=fixed_width,
                        slots=expected, counts=dict(counts), wall_ns=perf_counter_ns()-start)

    @torch.inference_mode()
    def warm_streams(self, *, batch_size):
        """Capture all resident native streaming widths before opening traffic."""
        from contextlib import ExitStack
        from time import perf_counter_ns

        with self.lock:
            if (self.closed or self.ref.family != "nemotron" or self.profile != "graph"
                    or self.frontend != "stft"):
                raise Unsupported("stream warmup requires a live Nemotron graph session with incremental features")
            if self.graphs.slots or any(not s.closed for s in self._sessions):
                raise Unsupported("warm streams before the first request")
            if type(batch_size) is not int or not 1 <= batch_size <= self.max_batch:
                raise ValueError("invalid stream warmup batch size")
            decoder_graphs = 1 + bool(self.tail_block_size)
            expected = batch_size * (1 + decoder_graphs)
            if expected > self.graphs.capacity:
                raise ValueError("stream widths do not fit max_graphs, adjust batch size or capacity")
            # Every terminal stride-two layer emits floor(n/2) + 1.
            # Supply exactly one full chunk, also for zero lookahead.
            net = self.network
            chunk = net.encoder.context[1] + 1
            samples = max(1, (chunk - 1) * net.arch.encoder.factor) * net.arch.frontend.hop
            before = self.counts.copy()
            start = perf_counter_ns()
            silence = torch.zeros(samples, dtype=torch.float32)
            self._warming_streams = True
            try:
                for width in range(1, batch_size + 1):
                    with ExitStack() as stack:
                        entries = [(stack.enter_context(self.open_stream()), silence, True)
                                   for _ in range(width)]
                        result = self.stream_step(entries)
                        if len(result) != width or any(not r.final or r.encoded_frames != chunk for r in result):
                            raise RuntimeError("unexpected stream warmup output shape")
                torch.npu.synchronize(self.device)
            finally:
                self._warming_streams = False
            counts = self.counts - before
            if (len(self.graphs.slots) != expected or counts["graph_evictions"]
                    or counts["stream_batches"] != batch_size or counts["stream_encoder_captures"] != batch_size
                    or counts["decoder_captures"] != batch_size * decoder_graphs):
                raise RuntimeError("incomplete Nemotron stream graph coverage")
            return dict(batch_size=batch_size, chunk=chunk, samples=samples, slots=expected,
                        counts=dict(counts), wall_ns=perf_counter_ns()-start)

    def transcribe_long(self, audio, **options):
        """Bounded windows with raw hypotheses and explicit join decisions."""
        if self.closed or self.ref.family not in ("canary", "parakeet"):
            raise Unsupported("windowed transcription requires an open Parakeet or Canary model")
        if self.ref.family == "parakeet":
            from models.parakeet.longform import transcribe_long
        else:
            from models.canary import transcribe_long
        return transcribe_long(self, audio, **options)

    def stream_packet_sizes(self, *, full_chunk=None):
        """Suggested first and regular PCM lengths in samples for native streaming.

        Every complete non-final chunk becomes available at a multiple of
        the encoder stride plus half the centered FFT. Offer the first
        positive offset on that grid. A coalescing stream can also send
        one full chunk per call, up to the two-second HTTP limit.
        """
        if self.ref.family != "nemotron":
            raise Unsupported("native packet timing requires Nemotron")
        if full_chunk is None:
            full_chunk = self.coalesce_stream
        if type(full_chunk) is not bool:
            raise ValueError("full_chunk must be boolean")
        arch = self.network.arch
        stride = arch.frontend.hop * arch.encoder.factor
        if stride > 2 * self.sample_rate:
            return None
        right = self.network.encoder.context[1]
        period = stride * (right + 1)
        first = stride * right + arch.frontend.fft // 2
        if full_chunk and period <= 2 * self.sample_rate:
            return (first - 1) % period + 1, period
        return (first - 1) % stride + 1, stride

    def open_stream(self, *, language=None):
        with self.lock:
            s = self.client.run_task(self.ref, "transcribe", None, mode="stream", profile=self.profile)
            try:
                s.set_language(language)
            except BaseException:
                s.close()
                raise
            return s

    def stream_step(self, entries):
        """Submit (stream, PCM16LE or mono float samples, final) triples in order."""
        from models.nemotron.streaming import process
        return process(self, list(entries))

    def stream(self, plan):
        from models.nemotron.streaming import Session
        with self.lock:
            if self.closed or plan.request.model != self.ref:
                raise Unsupported("released FastConformer session")
            session = Session(self, plan)
            self._sessions.add(session)
            return session

    def close(self):
        with self.lock:
            if not self.closed:
                with self.device_context():
                    for s in list(self._sessions):
                        s.cancel()
                    self._sessions.clear()
                    self.graphs.close()
                    self._positions.clear()
                    self.matrix = None
                    self.network = None
                    self.closed = True

    def __enter__(self):
        if self.closed:
            raise Unsupported("released FastConformer session")
        return self

    def __exit__(self, *args):
        self.close()


def open_engine(source, *, tuning=None, **options):
    if tuning is None:
        return Engine(source, **options)
    from sdk.nvidia_tuning import restore
    return restore(source, tuning, **options)
