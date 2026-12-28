"""Greedy NeMo heads over *valid* FastConformer frames.

Weights keep NeMo's state_dict paths. A chunk contains new encoder frames
only. Its result contains new emissions only. No stream state lives on a model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_MAX_FRAME = torch.iinfo(torch.long).max


@dataclass(frozen=True)
class Decoded:
    ids: tuple[int, ...]
    frames: tuple[int, ...]       # absolute zero-based emission frames
    durations: tuple[int, ...]    # raw TDT duration, one frame for RNNT/CTC


@dataclass(frozen=True, repr=False, eq=False)
class DecoderState:
    owner: object
    offset: Tensor               # valid encoder frames consumed per row
    carry: Tensor                # TDT overshoot, RNNT zero, CTC previous raw label
    predictor: tuple[Tensor, ...]  # projected prediction, h, c (empty for CTC)


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"expected positive integer {name}")
    return value


def _target(section, module, name):
    target = section.get("_target_")
    root = "nemo.collections.asr.modules"
    if target is not None and target not in (f"{root}.{name}", f"{root}.{module}.{name}"):
        raise ValueError(f"expected NeMo {name}")


def _greedy(decoding):
    # NeMo's single-utterance greedy export also makes independent token
    # and duration decisions. Under greedy decoding, repeating a blank with
    # zero duration leaves the predictor unchanged and exhausts the frame
    # budget with the same decision. It can be advanced in one step.
    if decoding.get("strategy", "greedy_batch") not in ("greedy", "greedy_batch"):
        raise ValueError("unsupported saved greedy decoding strategy")
    greedy = decoding.get("greedy", {})
    tree = greedy.get("boosting_tree") or {}
    if (greedy.get("ngram_lm_model") is not None or greedy.get("enable_per_stream_biasing")
            or tree.get("model_path") is not None or tree.get("key_phrases_file") is not None
            or tree.get("key_phrases_list") or tree.get("key_phrase_items_list")):
        raise ValueError("language model fusion and context biasing are unsupported")
    return greedy


class _Head(nn.Module):
    def __init__(self, kind, width, blank):
        super().__init__()
        self.kind = kind
        self.width = _positive(width, "encoder width")
        self.blank = _positive(blank, "vocabulary size")
        self._reset()
        self.register_load_state_dict_post_hook(self._invalidate)

    def _reset(self):
        self._owner = object()
        self._packed = ()

    @staticmethod
    def _invalidate(module, incompatible_keys):
        module._reset()

    def _apply(self, fn, recurse=True):
        self._reset()
        return super()._apply(fn, recurse)

    def _check(self, x, lengths, state, *, measure_remaining=False):
        weight = next(self.parameters())
        if not isinstance(x, Tensor) or x.ndim != 3 or x.shape[2] != self.width or not x.shape[0]:
            raise ValueError(f"expected encoded [batch, time, {self.width}]")
        if x.dtype != weight.dtype or x.device != weight.device:
            raise ValueError("encoded precision or device does not match decoder")
        lengths = torch.as_tensor(lengths)
        if lengths.shape != (len(x),) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected one integer length per row")
        carry = None
        if state is not None:
            if not isinstance(state, DecoderState) or state.owner is not self._owner:
                raise ValueError("decoder state belongs to another model or load")
            if state.offset.shape != lengths.shape:
                raise ValueError("decoder state batch changed")
            if self.kind in ("tdt", "rnnt"):
                carry = state.carry
                if (not isinstance(carry, Tensor) or carry.shape != lengths.shape
                        or carry.device != x.device or carry.dtype != torch.long):
                    raise ValueError("invalid transducer carry")
                lengths = lengths.to(device=x.device, dtype=torch.long)
        invalid = (lengths < 0) | (lengths > x.shape[1])
        if carry is not None:
            # A negative local time could index a different row in a flattened batch.
            invalid |= carry < 0
        remaining = 0
        if measure_remaining:
            # Return a lower bound with the *same* scalar read as the range
            # check. A sentinel greater than any valid length wins the max.
            left = lengths.long() if carry is None else lengths - carry
            remaining = int(torch.where(invalid, x.shape[1] + 1, left).max())
            bad = remaining > x.shape[1]
        else:
            bad = invalid.any()
        if bad:
            raise ValueError("invalid encoded length or negative transducer carry")
        # Fast duration tables alias lengths as the unused lookup argument.
        # The optional native decision kernel requires a dense one-dimensional tensor.
        return lengths.to(device=x.device, dtype=torch.long).contiguous(), remaining

    def split_state(self, state):
        """Return independent single-stream snapshots for later rebatching."""
        if not isinstance(state, DecoderState) or state.owner is not self._owner:
            raise ValueError("decoder state belongs to another model or load")
        return [
            DecoderState(self._owner, state.offset[i:i+1].clone(), state.carry[i:i+1].clone(),
                         tuple(v.narrow(int(j > 0), i, 1).clone() for j, v in enumerate(state.predictor)))
            for i in range(len(state.offset))
        ]

    def merge_states(self, states):
        """Pack streams in caller order. Use an empty chunk to prime new rows."""
        states = tuple(states)
        if not states or any(not isinstance(s, DecoderState) or s.owner is not self._owner for s in states):
            raise ValueError("expected states owned by this decoder")
        return DecoderState(self._owner, torch.cat([s.offset for s in states]), torch.cat([s.carry for s in states]),
                            tuple(torch.cat(v, dim=int(i > 0)) for i, v in
                                  enumerate(zip(*(s.predictor for s in states), strict=True))))


class _CTC(_Head):
    def __init__(self, cfg, kind):
        root = cfg["aux_ctc"] if kind == "aux_ctc" else cfg
        head = root["decoder"]
        _target(head, "conv_asr", "ConvASRDecoder")
        _greedy(root.get("decoding", {}))
        if head.get("add_blank", True) is not True:
            raise ValueError("CTC requires a final blank class")
        n = head.get("num_classes")
        if n is None or (type(n) is int and n in (-1, 0)):
            n = len(head["vocabulary"])
        if head.get("vocabulary") and len(head["vocabulary"]) != n:
            raise ValueError("CTC vocabulary size differs from head")
        width = head.get("feat_in")
        super().__init__(kind, cfg["encoder"]["d_model"] if width is None else width, n)
        self._name = "ctc_decoder" if kind == "aux_ctc" else "decoder"
        layer = nn.Module()
        layer.decoder_layers = nn.Sequential(nn.Conv1d(self.width, n + 1, kernel_size=1))
        setattr(self, self._name, layer)

    @torch.inference_mode()
    def forward(self, encoded, lengths, *, state=None, strategy="auto"):
        lengths, _ = self._check(encoded, lengths, state)
        if strategy == "auto":
            strategy = "eager"
        if strategy not in ("eager", "reference"):
            raise ValueError("CTC strategy must be auto, eager or reference")
        offset = torch.zeros_like(lengths) if state is None else state.offset
        prev = torch.full_like(lengths, self.blank) if state is None else state.carry
        conv = getattr(self, self._name).decoder_layers[0]
        # Bound logit storage independently of recording length.
        tile = max(1, (1 << 22) // (len(encoded) * (self.blank + 1)))
        labels = [prev[:, None]]
        for start in range(0, encoded.shape[1], tile):
            part = encoded[:, start:start + tile]
            if strategy == "reference":
                logits = conv(part.transpose(1, 2)).transpose(1, 2).log_softmax(-1)
            else:
                logits = F.linear(part, conv.weight.squeeze(-1), conv.bias)
            scores, ids = logits.max(-1)
            labels.append(torch.where(scores.isfinite(), ids, -2))
        raw = torch.cat(labels, dim=1)
        valid = torch.arange(encoded.shape[1], device=encoded.device) < lengths[:, None]
        keep = valid & (raw[:, 1:] != raw[:, :-1]) & (raw[:, 1:] != self.blank)
        ids = torch.where(keep, raw[:, 1:], -1)
        rows = []
        valid_steps = 0
        for origin, n, *row in torch.cat((offset[:, None], lengths[:, None], ids), 1).tolist():
            valid_steps += n
            if -2 in row:
                raise ValueError("non-finite CTC score")
            token = tuple(i for i in row if i >= 0)
            frames = tuple(origin + i for i, label in enumerate(row) if label >= 0)
            rows.append(Decoded(token, frames, (1,) * len(token)))
        carry = raw.gather(1, lengths[:, None]).squeeze(1)
        next_state = DecoderState(self._owner, offset + lengths, carry, ())
        return rows, next_state, {
            f"decode_{self.kind}": 1, f"decode_{strategy}": 1,
            "decoder_projection_calls": len(labels) - 1, "decoder_valid_steps": valid_steps,
            "decoder_emissions": sum(len(row.ids) for row in rows),
        }


class _LSTMWeights(nn.Module):
    """NeMo-compatible parameters, without an opaque RNN module in the graph."""
    def __init__(self, hidden, cells, layers):
        super().__init__()
        self.input_size, self.hidden_size, self.num_layers = hidden, cells, layers
        self.proj_size = hidden if hidden < cells else 0
        rnn = nn.LSTM(hidden, cells, layers, proj_size=self.proj_size)
        for name, value in rnn.named_parameters():
            self.register_parameter(name, value)

    def forward(self, x, state=None):
        # Only the reference path calls ATen's sequence LSTM. Keeping the
        # optimized path free of nn.LSTM avoids a forced Dynamo graph break.
        if state is None:
            state = (x.new_zeros(self.num_layers, x.size(1), self.input_size),
                     x.new_zeros(self.num_layers, x.size(1), self.hidden_size))
        y, h, c = torch.ops.aten.lstm.input(x, list(state), list(self.parameters()), True,
                                           self.num_layers, 0.0, False, False, False)
        return y, (h, c)


class _Transducer(_Head):
    def __init__(self, cfg, kind):
        dec, joint = cfg["decoder"], cfg["joint"]
        _target(dec, "rnnt", "RNNTDecoder")
        _target(joint, "rnnt", "RNNTJoint")
        pred, net = dec["prednet"], joint["jointnet"]
        super().__init__(kind, net["encoder_hidden"], dec["vocab_size"])
        if (_positive(joint["num_classes"], "joint classes") != self.blank
                or (joint.get("vocabulary") and len(joint["vocabulary"]) != self.blank)):
            raise ValueError("prediction and joint vocabulary sizes differ")
        if dec.get("blank_as_pad", True) is not True or dec.get("normalization_mode") is not None:
            raise ValueError("expected a blank-padded unnormalized NeMo LSTM predictor")
        decoding = cfg.get("decoding", {})
        greedy = _greedy(decoding)
        if greedy.get("loop_labels", True) is not True:
            raise ValueError("expected greedy decoding with label looping")
        limit = greedy.get("max_symbols")
        self.limit = _positive(greedy.get("max_symbols_per_step", 10) if limit is None else limit, "max_symbols")
        if self.limit > _MAX_FRAME:
            raise ValueError("max_symbols exceeds the int64 counter range")
        if decoding.get("big_blank_durations") or decoding.get("model_type", kind) != kind:
            raise ValueError("transducer type differs from decoder")
        self.durations = tuple(decoding.get("durations") or ())
        extra = joint.get("num_extra_outputs", 0)
        if (bool(self.durations) != (kind == "tdt") or type(extra) is not int or len(self.durations) != extra
                or any(type(v) is not int or not 0 <= v <= _MAX_FRAME for v in self.durations)
                or len(set(self.durations)) != len(self.durations)):
            raise ValueError("invalid transducer durations or joint output layout")
        defaults = cfg.get("model_defaults", {})
        loss = cfg.get("loss", {}).get("tdt_kwargs") or {}
        if (tuple(defaults.get("tdt_durations", self.durations)) != self.durations
                or defaults.get("num_tdt_durations", len(self.durations)) != len(self.durations)
                or tuple(loss.get("durations", self.durations)) != self.durations):
            raise ValueError("TDT training and decoding duration tables differ")
        self._lookup = self.durations != tuple(range(len(self.durations)))
        hidden = _positive(pred["pred_hidden"], "prediction width")
        layers = _positive(pred["pred_rnn_layers"], "prediction layers")
        if hidden != _positive(net["pred_hidden"], "joint prediction width"):
            raise ValueError("prediction and joint dimensions differ")
        cells = pred.get("rnn_hidden_size", -1)
        if cells == -1:
            cells = hidden
        if _positive(cells, "LSTM width") < hidden:
            raise ValueError("unsupported smaller LSTM cell width")
        self.decoder = nn.Module()
        prediction = self.decoder.prediction = nn.Module()
        prediction.embed = nn.Embedding(self.blank + 1, hidden, padding_idx=self.blank)
        prediction.dec_rnn = nn.Module()
        prediction.dec_rnn.lstm = _LSTMWeights(hidden, cells, layers)
        size = _positive(net["joint_hidden"], "joint width")
        self.joint = nn.Module()
        self.joint.enc = nn.Linear(self.width, size)
        self.joint.pred = nn.Linear(hidden, size)
        act = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}.get(net["activation"])
        if act is None:
            raise ValueError("unsupported joint activation")
        # The dropout slot determines the final layer's state_dict key.
        dropout = [nn.Identity()] if net.get("dropout") else []
        self.joint.joint_net = nn.Sequential(act(), *dropout, nn.Linear(size, self.blank + 1 + len(self.durations)))
        self._log_softmax = joint.get("log_softmax")
        self.decision_kernel = None
        self.decision_input_kernel = None
        self.gather_kernel = None
        self.gate_kernel = None

    @property
    def gates_packed(self):
        return bool(self._packed)

    @torch.inference_mode()
    def pack_gates(self):
        """Derive device-local gates after loading, before sessions or capture."""
        if self._packed:
            return self
        rnn = self.decoder.prediction.dec_rnn.lstm
        if any(p.is_meta for p in rnn.parameters()):
            raise ValueError("load the predictor weights before packing gates")

        def reorder(t):
            # Three sigmoid gates contiguous, followed by the tanh candidate.
            i, f, g, o = t.chunk(4, 0)
            return torch.cat((i, f, o, g), 0)

        packed = []
        for layer in range(rnn.num_layers):
            weight = torch.cat((getattr(rnn, f"weight_ih_l{layer}"), getattr(rnn, f"weight_hh_l{layer}")), 1)
            bias = getattr(rnn, f"bias_ih_l{layer}") + getattr(rnn, f"bias_hh_l{layer}")
            if not bias.isfinite().all():
                raise ValueError("packed predictor bias overflow")
            packed.append((reorder(weight), reorder(bias)))
        self._owner = object()
        self._packed = tuple(packed)
        return self

    def unpack_gates(self):
        if self._packed:
            self._reset()
        return self

    def _predict(self, labels, h, c, reference, paired=None):
        pred = self.decoder.prediction
        rnn = pred.dec_rnn.lstm
        x = pred.embed(labels) if paired is None else paired
        if reference:
            output, (h, c) = rnn(x.unsqueeze(0), (h, c))
            return self.joint.pred(output[0]), h, c
        # One recurrent step without packing a full sequence or invoking an
        # accelerator-specific RNN kernel. PyTorch LSTM gate order is i/f/g/o.
        hs, cs = [], []
        for layer in range(rnn.num_layers):
            if self._packed:
                joined = x if layer == 0 and paired is not None else torch.cat((x, h[layer]), 1)
                gates = F.linear(joined, *self._packed[layer])
                ifo, g = gates.split((3 * rnn.hidden_size, rnn.hidden_size), -1)
                i, f, o = ifo.sigmoid().chunk(3, -1)
            else:
                gates = F.linear(x, getattr(rnn, f"weight_ih_l{layer}"), getattr(rnn, f"bias_ih_l{layer}"))
                gates = gates + F.linear(h[layer], getattr(rnn, f"weight_hh_l{layer}"),
                                        getattr(rnn, f"bias_hh_l{layer}"))
                i, f, g, o = gates.chunk(4, -1)
                i, f, o = i.sigmoid(), f.sigmoid(), o.sigmoid()
            cell = f * c[layer] + i * g.tanh()
            x = o * cell.tanh()
            if rnn.proj_size:
                x = F.linear(x, getattr(rnn, f"weight_hr_l{layer}"))
            hs.append(x)
            cs.append(cell)
        return self.joint.pred(x), torch.stack(hs), torch.stack(cs)

    def _predict_gated(self, labels, h, c, emit, paired=None):
        """Fused IFoG activation and masked commit into independent layer slices."""
        if not self._packed or self.decoder.prediction.dec_rnn.lstm.proj_size:
            raise ValueError("gate kernel requires a packed predictor without an LSTM projection")
        x = self.decoder.prediction.embed(labels) if paired is None else paired
        after_h = torch.empty_like(h, memory_format=torch.contiguous_format)
        after_c = torch.empty_like(c, memory_format=torch.contiguous_format)
        for layer, affine in enumerate(self._packed):
            prev = h[layer]
            joined = x if layer == 0 and paired is not None else torch.cat((x, prev), 1)
            gates = F.linear(joined, *affine)
            x = after_h[layer]
            self.gate_kernel(self, gates, prev, c[layer], emit, x, after_c[layer])
            # For skipped rows the next layer will also copy its old state,
            # so using the retained hidden value as its input is sufficient.
        return self.joint.pred(x), after_h, after_c

    def _start(self, x, lengths, reference):
        rnn = self.decoder.prediction.dec_rnn.lstm
        h = x.new_zeros(rnn.num_layers, len(x), rnn.input_size)
        c = x.new_zeros(rnn.num_layers, len(x), rnn.hidden_size)
        # The batched NeMo path looks up the actual padding row, even for SOS.
        pred = self._predict(torch.full_like(lengths, self.blank), h, c, reference)
        return DecoderState(self._owner, torch.zeros_like(lengths), torch.zeros_like(lengths), pred)

    def _decision(self, logits, active, time, streak, lookup):
        """Tensor contract for decision kernels. A tie picks the lowest class."""
        scores, labels = logits[:, :self.blank + 1].max(-1)
        finite = scores.isfinite()
        if self.durations:
            d_scores, duration = logits[:, self.blank + 1:].max(-1)
            finite = finite & d_scores.isfinite()
            if self._lookup:
                duration = lookup.index_select(0, duration)
            reported = duration
        else:
            duration, reported = torch.zeros_like(time), torch.ones_like(time)
        emit = active & (labels != self.blank)
        # Blank must advance. A zero-duration emission may stay on this frame
        # until the configured symbol cap. Keep the raw duration in the output.
        forced = emit & (duration == 0) & (streak + 1 >= self.limit)
        stay = emit & (duration == 0) & ~forced
        delta = torch.where(active & ~stay, duration.clamp_min(1), 0)
        streak = torch.where(stay, streak + 1, 0)
        record = torch.stack((torch.where(active, torch.where(finite, labels, -2), -1),
                              time, reported, forced.long()), dim=-1)
        return labels, emit, time + delta, streak, record

    def _gather(self, enc, time, lengths, pred):
        """Select one projected frame per row and add the prediction."""
        active = time < lengths
        index = torch.where(active, time, 0)[:, None, None].expand(-1, 1, enc.size(-1))
        return active, enc.gather(1, index).squeeze(1) + pred

    def _step(self, strategy, enc, lengths, lookup, time, streak, pred, h, c, *, offsets=None):
        if strategy != "reference" and self.gather_kernel is not None:
            active, fused = self.gather_kernel(self, enc, time, lengths, pred)
        elif offsets is not None:
            # One index per row, rather than an index expanded over all D channels.
            active = time < lengths
            index = offsets + torch.where(active, time, 0)
            fused = enc.index_select(0, index) + pred
        else:
            active, fused = self._gather(enc, time, lengths, pred)
        logits = self.joint.joint_net(fused)
        if strategy == "reference" and (self._log_softmax or (self._log_softmax is None and not logits.is_cuda)):
            logits = logits.log_softmax(-1)
        paired = None
        if strategy != "reference" and self.decision_input_kernel is not None:
            if not self._packed:
                raise ValueError("decision input fusion requires a packed predictor")
            # The same launch returns the ordinary decision and the exact
            # [embedding[label], previous_hidden[0]] input for layer zero.
            labels, emit, time, streak, record, paired = self.decision_input_kernel(
                self, logits, active, time, streak, lookup, h[0])
        elif strategy != "reference" and self.decision_kernel is not None:
            labels, emit, time, streak, record = self.decision_kernel(self, logits, active, time, streak, lookup)
        else:
            labels, emit, time, streak, record = self._decision(logits, active, time, streak, lookup)
        if strategy == "blocked" or emit.any():
            keep = emit[:, None]
            if strategy != "reference" and self.gate_kernel is not None:
                new, h, c = self._predict_gated(labels, h, c, emit, paired)
            else:
                new, new_h, new_c = self._predict(labels, h, c, strategy == "reference", paired)
                h = torch.where(keep, new_h, h)
                c = torch.where(keep, new_c, c)
            pred = torch.where(keep, new, pred)
            predicted = 1
        else:
            predicted = 0
        return (time, streak, pred, h, c), record, predicted

    def _block_steps(self, block_size, enc, lengths, lookup, *carry):
        """Static tensor-only body. No data-dependent indexing shape or host reads."""
        events = []
        offsets = None
        if self.gather_kernel is None:
            offsets = torch.arange(enc.size(0), device=enc.device, dtype=torch.long) * enc.size(1)
            enc = enc.flatten(0, 1)
        for _ in range(block_size):
            carry, event, _ = self._step("blocked", enc, lengths, lookup, *carry, offsets=offsets)
            events.append(event)
        return carry, torch.stack(events, dim=1)

    def block(self, block_size, enc, lengths, lookup, *carry):
        carry, events = self._block_steps(block_size, enc, lengths, lookup, *carry)
        return (*carry, events, (carry[0] < lengths).any())

    def _distance_block(self, block_size, enc, lengths, lookup, *carry):
        # A final jump may overshoot every row. Non-positive means done.
        carry, events = self._block_steps(block_size, enc, lengths, lookup, *carry)
        return (*carry, events, (lengths - carry[0]).max())

    @torch.inference_mode()
    def forward(self, encoded, lengths, *, state=None, strategy="auto", block_size=8, block_runner=None,
                replay_interval=0, tail_block_size=0):
        if type(replay_interval) is not int or not 0 <= replay_interval <= 8:
            raise ValueError("replay_interval must be an integer in 0..8")
        if replay_interval and block_runner is None:
            raise ValueError("replay_interval requires a graph block_runner")
        if (type(tail_block_size) is not int or not 0 <= tail_block_size <= 64
                or tail_block_size and (not replay_interval or tail_block_size == block_size)):
            raise ValueError("tail_block_size requires staged replay and a distinct width in 1..64")
        lengths, remaining = self._check(encoded, lengths, state, measure_remaining=bool(replay_interval))
        if strategy == "auto":
            strategy = "eager" if encoded.device.type == "cpu" else "blocked"
        if strategy not in ("eager", "reference", "blocked"):
            raise ValueError("expected auto, eager, reference or blocked decoding")
        if block_runner is not None and strategy != "blocked":
            raise ValueError("block_runner requires blocked decoding")
        _positive(block_size, "block_size")
        max_advance = max(self.durations + (1,))
        # An active row can advance from any time in [0, T - 1]. Inactive
        # rows never advance, including overshoots carried from prior chunks.
        if max_advance + encoded.shape[1] - 1 > _MAX_FRAME:
            raise ValueError("duration plus encoded frame would overflow int64")
        initial = predictions = int(state is None)
        if state is None:
            state = self._start(encoded, lengths, strategy == "reference")
        carry = (state.carry, torch.zeros_like(lengths), *state.predictor)
        lookup = torch.tensor(self.durations, device=encoded.device, dtype=torch.long) if self._lookup else lengths
        events = []
        calls = checks = borrowed = clones = 0
        budget = (max(0, remaining) if replay_interval else encoded.shape[1]) * self.limit
        if budget:
            earliest = (remaining + max_advance - 1) // max_advance
            body = self._distance_block if replay_interval == 1 else self.block
            enc = self.joint.enc(encoded)
            while True:
                if strategy == "blocked":
                    steps = tail_block_size if tail_block_size and calls else block_size
                    if block_runner is None:
                        *carry, event, pending = self.block(steps, enc, lengths, lookup, *carry)
                    else:
                        result = block_runner(body, steps, enc, lengths, lookup, *carry)
                        if replay_interval:
                            # The runner copies all carry inputs before replay
                            # and owns the outputs until the next call. Only
                            # events need to survive every replay.
                            *carry, event, pending = result
                            event = event.clone()
                            borrowed += 1
                            clones += 1
                        else:
                            # Legacy runners need not stage their inputs.
                            *carry, event, pending = (v.clone() for v in result)
                            clones += len(carry) + 2
                    calls += steps
                    predictions += steps
                else:
                    carry, event, ran = self._step(strategy, enc, lengths, lookup, *carry)
                    calls += 1
                    predictions += ran
                    event = event[:, None, :]
                    pending = (carry[0] < lengths).any()
                events.append(event)
                # Keep the interval aligned to the first block. The original
                # symbol budget always forces a check, even for a stuck runner.
                if (replay_interval and calls < budget
                        and (calls < earliest or borrowed % replay_interval)):
                    continue
                checks += 1
                if replay_interval == 1:
                    # One host read. An older boolean runner reports 1 while
                    # active and therefore never skips an extra check.
                    left = int(pending)
                    if left <= 0:
                        break
                    earliest = calls + (left + max_advance - 1) // max_advance
                elif not pending:
                    break
                if calls >= budget:
                    raise RuntimeError("decoder failed to advance within symbol budget")
        predictor = tuple(carry[2:])
        if borrowed:
            # Offset and residual time below are independent allocations too.
            predictor = tuple(v.clone() for v in predictor)
            clones += len(predictor)
        counts = {
            f"decode_{self.kind}": 1, f"decode_{strategy}": 1,
            "decoder_projection_calls": int(bool(budget)),
            "decoder_joint_calls": calls, "decoder_predictor_calls": predictions,
            "decoder_decision_input_calls": (calls if self.decision_input_kernel is not None
                                             and strategy != "reference" else 0),
            "decoder_packed_predictor_calls": predictions if self._packed and strategy != "reference" else 0,
            "decoder_gate_kernel_calls": ((predictions - initial) * len(self._packed)
                                          if self.gate_kernel is not None and strategy != "reference" else 0),
            "decoder_progress_checks": checks, "decoder_valid_steps": 0,
            "decoder_borrowed_blocks": borrowed, "decoder_output_clones": clones,
            "decoder_forced_advances": 0, "decoder_emissions": 0,
        }
        if tail_block_size:
            counts.update(decoder_first_blocks=int(bool(borrowed)), decoder_tail_blocks=max(0, borrowed-1))
        rows = []
        if events:
            records = torch.cat(events, 1)
            records[:, :, 1].add_(state.offset[:, None])
            for entries in records.tolist():
                ids, frames, durations = [], [], []
                for token, frame, duration, forced in entries:
                    if token == -1:
                        break
                    if token == -2:
                        raise ValueError("non-finite transducer score")
                    counts["decoder_valid_steps"] += 1
                    if token != self.blank:
                        ids.append(token)
                        frames.append(frame)
                        durations.append(duration)
                        counts["decoder_forced_advances"] += forced
                counts["decoder_emissions"] += len(ids)
                rows.append(Decoded(tuple(ids), tuple(frames), tuple(durations)))
        else:
            rows = [Decoded((), (), ()) for _ in lengths]
        counts["decoder_idle_steps"] = calls * len(encoded) - counts["decoder_valid_steps"]
        result = DecoderState(self._owner, state.offset + lengths, carry[0] - lengths, predictor)
        return rows, result, counts


def build_decoder(cfg: dict, kind: str) -> nn.Module:
    """Build one head. The caller loads its exact NeMo tensors before use."""
    try:
        if kind in ("ctc", "aux_ctc"):
            return _CTC(cfg, kind).eval()
        if kind in ("tdt", "rnnt"):
            return _Transducer(cfg, kind).eval()
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid {kind} decoder configuration") from exc
    raise ValueError(f"unsupported decoder kind {kind!r}")
