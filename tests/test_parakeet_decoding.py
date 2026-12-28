"""Decoder-only CPU checks. No weights, audio, network or NPU required."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))


def options(kind="tdt", *, classes=3, durations=(0, 1, 4), limit=3, hidden=5, layers=2, cell=-1, dropout=.1):
    if kind in ("ctc", "aux_ctc"):
        args = dict(decoder=dict(feat_in=classes + 1, num_classes=classes))
        return dict(aux_ctc=args) if kind == "aux_ctc" else args
    durations = list(durations) if kind == "tdt" else []
    dim = classes + 1 + len(durations)
    return dict(
        decoder=dict(vocab_size=classes, prednet=dict(pred_hidden=hidden, pred_rnn_layers=layers,
                                                     rnn_hidden_size=cell)),
        joint=dict(num_classes=classes, num_extra_outputs=len(durations),
                   jointnet=dict(joint_hidden=dim, activation="relu", encoder_hidden=dim,
                                 pred_hidden=hidden, dropout=dropout)),
        decoding=dict(greedy=dict(max_symbols=limit), durations=durations),
    )


class _StagedBlock:
    """Simulate one graph slot. Poison its old outputs as soon as inputs are staged."""
    def __init__(self):
        self.static = self.outputs = ()
        self.begin()

    def begin(self, reuse=True):
        self.reuse, self.calls, self.copies, self.input_bytes = reuse, 0, 0, 0
        self.prefix = ()
        return self

    def poison(self):
        for dst in self.outputs:
            dst.fill_(1)

    def __call__(self, fn, steps, *args):
        import torch
        if not self.static:
            self.static = tuple(torch.empty_like(a.contiguous()) for a in args)
        skip = 3 if self.calls and self.reuse else 0
        if skip:
            if any(a is not b for a, b in zip(args[:3], self.prefix, strict=True)):
                raise AssertionError("invariant input changed inside decode")
            if any(a is not b for a, b in zip(args[3:], self.outputs[:5], strict=True)):
                raise AssertionError("carry was not borrowed")
        self.prefix = args[:3]
        for dst, src in zip(self.static[skip:], args[skip:], strict=True):
            dst.copy_(src)
            self.copies += 1
            self.input_bytes += src.numel() * src.element_size()
        self.poison()
        result = fn(steps, *self.static)
        # The signed remainder and the old boolean belong to distinct graphs.
        if not self.outputs or self.outputs[-1].dtype != result[-1].dtype:
            if self.calls:
                raise AssertionError("changed replay signature in one request")
            self.outputs = tuple(torch.empty_like(v) for v in result)
        for dst, src in zip(self.outputs, result, strict=True):
            dst.copy_(src)
        self.calls += 1
        return self.outputs


def _gate_reference(head, gates, old_h, old_c, emit, out_h, out_c):
    """Independent tensor implementation of the per-layer kernel contract."""
    import torch
    size = old_h.shape[1]
    ifo, g = gates.split((3 * size, size), -1)
    i, f, o = ifo.sigmoid().chunk(3, -1)
    c = f * old_c + i * g.tanh()
    h = o * c.tanh()
    out_h.copy_(torch.where(emit[:, None], h, old_h))
    out_c.copy_(torch.where(emit[:, None], c, old_c))


def _decision_input_reference(head, logits, active, time, streak, lookup, h0):
    """Reference for a launch that also prepares the packed predictor's first affine."""
    import torch
    values = head._decision(logits, active, time, streak, lookup)
    embedding = head.decoder.prediction.embed.weight.index_select(0, values[0])
    return *values, torch.cat((embedding, h0), dim=1)


class Decoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("requires CPU PyTorch")
        from models.parakeet.decoding import build_decoder, Decoded
        torch.set_num_threads(1)
        cls.t = torch
        cls.build = staticmethod(build_decoder)
        cls.Result = Decoded

    def setUp(self):
        self.t.manual_seed(417)

    def forced(self, kind, classes=3, **opts):
        """Identity projection, so each positive input logit controls the decision."""
        t = self.t
        dec = self.build(options(kind, classes=classes, **opts), kind)
        with t.no_grad():
            for p in dec.parameters():
                p.zero_()
            if kind in ("tdt", "rnnt"):
                dec.joint.enc.weight.copy_(t.eye(dec.width))
                dec.joint.joint_net[-1].weight.copy_(t.eye(dec.width))
            else:
                module = dec.ctc_decoder if kind == "aux_ctc" else dec.decoder
                module.decoder_layers[0].weight[:, :, 0].copy_(t.eye(dec.width))
        return dec

    def stimulus(self, dec, labels, jumps=None):
        x = self.t.eye(dec.width)[self.t.tensor(labels)]
        if jumps is not None:
            x += self.t.eye(dec.width)[self.t.tensor(jumps) + dec.blank + 1]
        return x

    def assert_state_close(self, a, b):
        self.assertIs(a.owner, b.owner)
        self.t.testing.assert_close(a.offset, b.offset)
        self.t.testing.assert_close(a.carry, b.carry)
        self.t.testing.assert_close(a.predictor, b.predictor, atol=2e-6, rtol=1e-5)

    def test_nonuniform_jumps_forced_advance_blank_and_final_emission(self):
        dec = self.forced("tdt")
        x = self.stimulus(dec, [[3, 0, 1, 2, 2, 2, 3, 0, 0, 0, 2, 2], [1]*12, [0]*12],
                           [[0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 1, 2], [2]*12, [1]*12])
        x[1, 4:], x[2] = float("nan"), float("nan")
        expected = [self.Result((0, 0, 0, 1, 2, 2), (1, 1, 1, 2, 10, 11), (0, 0, 0, 4, 1, 4)),
                    self.Result((1,), (0,), (4,)), self.Result((), (), ())]
        for strategy in ("reference", "eager", "blocked"):
            rows, state, counts = dec(x, [12, 4, 0], strategy=strategy, block_size=5)
            self.assertEqual(rows, expected)
            self.assertEqual(state.carry.tolist(), [3, 0, 0])
            self.assertEqual(counts["decoder_valid_steps"], 9)
            self.assertEqual(counts["decoder_emissions"], 7)
            self.assertEqual(counts["decoder_forced_advances"], 1)
            blocked = strategy == "blocked"
            self.assertEqual(counts["decoder_progress_checks"], 2 if blocked else 8)
            self.assertEqual(counts["decoder_joint_calls"], 10 if blocked else 8)
            self.assertEqual(counts["decoder_predictor_calls"], 11 if blocked else 8)
            self.assertEqual(counts["decoder_idle_steps"], counts["decoder_joint_calls"] * len(rows) - 9)

    def test_decision_contract_ties_nonfinite_sentinels_and_cap(self):
        t = self.t
        dec = self.build(options(durations=(0, 3, 5), limit=2), "tdt")
        logits = t.tensor([
            [3., 3, 0, 1, 2, 2, 0], [0., 0, 2, 1, 2, 1, 0],
            [0., 0, 1, 4, 3, 1, 0], [0., 1, 0, 4, 0, 1, 2],
            [0., 3, 0, 1, 0, 2, 2], [0., 0, 3, 1, 0, 1, t.inf],
            [t.nan, 1, 0, 3, 2, 0, 0], [0., 1, t.nan, 3, 1, 0, 0],
        ])
        lookup = t.tensor(dec.durations)
        time = t.arange(5, 13)
        streak = t.tensor([0, 1, 0, 0, 0, 0, 0, 0])
        active = t.arange(8) != 6
        ids, emit, after, next_streak, record = dec._decision(logits, active, time, streak, lookup)
        self.assertEqual(ids[:5].tolist(), [0, 2, 3, 3, 1])
        self.assertEqual(emit[:5].tolist(), [True, True, False, False, True])
        self.assertEqual(after[:5].tolist(), [5, 7, 8, 13, 12])
        self.assertEqual(next_streak[:5].tolist(), [1, 0, 0, 0, 0])
        self.assertEqual(record[:5].tolist(), [[0, 5, 0, 0], [2, 6, 0, 1], [3, 7, 0, 0],
                                               [3, 8, 5, 0], [1, 9, 3, 0]])
        self.assertFalse(emit[6])
        self.assertEqual(after[6].item(), time[6].item())
        self.assertEqual(record[5:, 0].tolist(), [-2, -1, -2])

    def test_jump_carry_survives_empty_and_short_chunks(self):
        dec = self.forced("tdt")
        for label in (0, 3):
            x = self.stimulus(dec, [[label, 1, 1, 1, 2]], [[2, 1, 1, 1, 1]])
            rows, state, _ = dec(x[:, :1], [1])
            self.assertEqual(rows[0].ids, (label,) if label != dec.blank else ())
            for a, b in ((1, 2), (2, 2), (2, 4)):
                rows, state, _ = dec(x[:, a:b], [b - a], state=state, strategy="blocked")
                self.assertEqual(rows[0].ids, ())
                self.assertEqual(state.carry.item(), 4 - b)
            rows, state, _ = dec(x[:, 4:], [1], state=state)
            self.assertEqual(rows, [self.Result((2,), (4,), (1,))])

    def test_rnnt_repeat_cap_and_zero_length(self):
        dec = self.forced("rnnt", limit=2)
        x = self.stimulus(dec, [[3, 1, 1, 3, 2, 3], [0]*6])
        for strategy in ("eager", "blocked", "reference"):
            rows, state, counts = dec(x, [6, 0], strategy=strategy, block_size=3)
            self.assertEqual(rows, [self.Result((1, 1, 1, 1, 2, 2), (1, 1, 2, 2, 4, 4), (1,)*6),
                                    self.Result((), (), ())])
            self.assertEqual(state.carry.tolist(), [0, 0])
            self.assertEqual(counts["decoder_forced_advances"], 3)

    def test_ctc_raw_previous_label_blank_separation_and_old_chunk_immutability(self):
        for kind in ("ctc", "aux_ctc"):
            dec = self.forced(kind)
            x = self.stimulus(dec, [[0, 0, 0, 3, 0, 1, 1, 3, 1], [3, 3, 2, 2, 2, 2, 2, 3, 2]])
            expected = [self.Result((0, 0, 1, 1), (0, 4, 5, 8), (1,)*4), self.Result((2,), (2,), (1,))]
            for strategy in ("reference", "eager"):
                rows, state, _ = dec(x, [9, 6], strategy=strategy)
                self.assertEqual(rows, expected)
                _, old, _ = dec(x[:, :3], [3, 3], strategy=strategy)
                _, empty, _ = dec(x[:, 3:3], [0, 0], state=old, strategy=strategy)
                self.assert_state_close(empty, old)
                out, final, _ = dec(x[:, 3:], [6, 3], state=empty, strategy=strategy)
                self.assertEqual(out, [self.Result((0, 1, 1), (4, 5, 8), (1,)*3), self.Result((), (), ())])
                self.assert_state_close(final, state)
                self.assertEqual(old.offset.tolist(), [3, 3])
                self.assertEqual(old.carry.tolist(), [0, 2])

    def test_large_ctc_output_across_projection_tiles(self):
        t = self.t
        head = self.build(dict(decoder=dict(feat_in=2, num_classes=2048)), "ctc")
        with t.no_grad():
            conv = head.decoder.decoder_layers[0]
            conv.weight.zero_()
            conv.bias.zero_()
            conv.bias[-1] = .5
            conv.weight[0, 0, 0] = 1
        x = t.ones(1, 2051, 2)
        x[0, 2048, 0] = 0
        rows, _, counts = head(x, [2051])
        self.assertEqual(counts["decoder_projection_calls"], 2)
        self.assertEqual(rows, [self.Result((0, 0), (0, 2049), (1, 1))])

    def test_actual_embedding_row_initializes_prediction(self):
        t = self.t
        dec = self.build(options(), "tdt")
        predictor = dec.decoder.prediction
        with t.no_grad():
            predictor.embed.weight[dec.blank].fill_(1.5)
            y, (h, c) = predictor.dec_rnn.lstm(predictor.embed.weight[-1].view(1, 1, -1))
            expected = (dec.joint.pred(y[0]), h, c)
        rows, state, counts = dec(t.zeros(1, 0, dec.width), [0])
        t.testing.assert_close(state.predictor, expected)
        self.assertEqual(counts["decoder_joint_calls"], 0)
        self.assertFalse(state.predictor[0].requires_grad)

    def test_different_rnn_shapes_sparse_duration_table_and_strict_nemo_paths(self):
        for kind in ("tdt", "rnnt"):
            for cell, dropout, layers in ((-1, 0, 1), (7, .2, 2)):
                with self.subTest(kind=kind, layers=layers):
                    cfg = options(kind, classes=9, layers=layers, cell=cell, dropout=dropout, durations=[0, 1, 3, 7])
                    dec = self.build(cfg, kind)
                    names = set(dec.state_dict())
                    self.assertIn("decoder.prediction.embed.weight", names)
                    self.assertIn("decoder.prediction.dec_rnn.lstm.weight_hh_l0", names)
                    self.assertIn(f"joint.joint_net.{2 if dropout else 1}.weight", names)
                    with self.t.device("meta"):
                        loaded = self.build(cfg, kind)
                    loaded.load_state_dict(dec.state_dict(), strict=True, assign=True)
                    x = self.t.randn(4, 25, dec.width)
                    lengths = self.t.tensor([23, 0, 25, 13], dtype=self.t.int32)
                    ref, memory, stats = dec(x, lengths, strategy="reference")
                    for strategy in ("blocked", "eager", "auto"):
                        rows, state, counts = loaded(x, lengths, strategy=strategy)
                        self.assertEqual(rows, ref)
                        self.t.testing.assert_close(state.predictor, memory.predictor, rtol=1e-5, atol=2e-6)
                        self.assertEqual(counts["decoder_valid_steps"], stats["decoder_valid_steps"])
                        self.assertEqual(counts["decoder_forced_advances"], stats["decoder_forced_advances"])

    def test_split_merge_reorder_padding_and_different_chunk_lengths(self):
        t = self.t
        for kind in ("ctc", "rnnt", "tdt"):
            dec = self.build(options(kind), kind)
            x = t.randn(3, 39, dec.width)
            lengths, split = t.tensor([35, 6, 39]), t.tensor([8, 6, 1])
            full, whole, _ = dec(x, lengths)
            prefix, state, _ = dec(x[:, :8], split)
            originals = dec.split_state(state)
            order = [2, 0, 1]
            suffix = t.nn.utils.rnn.pad_sequence([x[i, split[i]:lengths[i]] for i in order], batch_first=True)
            packed = dec.merge_states([originals[i] for i in order])
            second, last, _ = dec(suffix, (lengths-split)[order], state=packed)
            individual = dec.split_state(whole)
            for j, i in enumerate(order):
                for field in ("ids", "frames", "durations"):
                    self.assertEqual(getattr(prefix[i], field) + getattr(second[j], field), getattr(full[i], field))
                self.assert_state_close(dec.split_state(last)[j], individual[i])
                self.assertEqual(originals[i].offset.item(), split[i].item())

    def test_replayed_buffers_will_not_corrupt_old_results(self):
        t = self.t
        dec = self.forced("tdt")
        labels = [[0, 1, 2, 3] * 5]
        x = self.stimulus(dec, labels, [[1]*20])
        scratch = []

        def replay(fn, step_count, *args):
            out = fn(step_count, *args)
            if not scratch:
                scratch.extend(t.empty_like(v) for v in out)
            for dst, src in zip(scratch, out, strict=True):
                dst.copy_(src)
            return scratch

        rows, state, counts = dec(x, [20], strategy="blocked", block_size=3, block_runner=replay)
        with t.inference_mode():
            for v in scratch:
                v.zero_()
        expected, memory, _ = dec(x, [20])
        self.assertEqual(rows, expected)
        self.assert_state_close(state, memory)
        self.assertEqual(counts["decoder_progress_checks"], 7)
        self.assertEqual(counts["decoder_idle_steps"], 1)
        self.assertEqual(counts["decoder_output_clones"], 49)

    def test_first_and_tail_blocks_preserve_carry_and_absolute_frames(self):
        t = self.t
        for kind in ("rnnt", "tdt"):
            dec = self.build(options(kind, cell=7, durations=(1, 0, 4)), kind).pack_gates()
            for interval in (1, 2, 8):
                expected = actual = None
                slots = {5: _StagedBlock(), 2: _StagedBlock()}
                for sizes in ([27, 0, 23], [2, 27, 9]):
                    for slot in slots.values():
                        slot.begin()
                    x = t.randn(3, 27, dec.width)
                    lengths = t.tensor(sizes, dtype=t.int32)
                    opts = dict(strategy="blocked", block_size=5)
                    reference, expected, baseline = dec(x, lengths, state=expected, **opts)
                    def replay(fn, width, *args):
                        return slots[width](fn, width, *args)
                    rows, actual, counts = dec(x, lengths, state=actual, replay_interval=interval,
                                                tail_block_size=2, block_runner=replay, **opts)
                    with t.inference_mode():
                        for slot in slots.values():
                            slot.poison()
                    self.assertEqual(rows, reference)
                    self.assert_state_close(actual, expected)
                    self.assertEqual((slots[5].calls, counts["decoder_first_blocks"]), (1, 1))
                    self.assertEqual(slots[2].calls, counts["decoder_tail_blocks"])
                    self.assertGreater(slots[2].calls, 0)
                    self.assertEqual(counts["decoder_joint_calls"], 5+slots[2].calls*2)
                    self.assertEqual(counts["decoder_valid_steps"], baseline["decoder_valid_steps"])
            for bad in (-1, 65, True, 5):
                with self.assertRaisesRegex(ValueError, "tail_block_size"):
                    dec(x, lengths, replay_interval=1, tail_block_size=bad, block_runner=replay, **opts)
            with self.assertRaisesRegex(ValueError, "tail_block_size"):
                dec(x, lengths, tail_block_size=2, **opts)

    def test_staged_replay_owns_events_and_snapshots_across_requests(self):
        t = self.t
        for kind in ("tdt", "rnnt"):
            dec = self.build(options(kind, cell=7, durations=(1, 0, 4)), kind).pack_gates()
            runner = _StagedBlock()
            for interval in (0, 1, 2, 3, 8):
                expected = actual = None
                for sizes in ([21, 0, 11], [2, 21, 5]):
                    x = t.randn(3, 21, dec.width)
                    lengths = t.tensor(sizes, dtype=t.int32)
                    opts = dict(strategy="blocked", block_size=3)
                    rows, expected, normal = dec(x, lengths, state=expected, **opts)
                    output, actual, stats = dec(x, lengths, state=actual, replay_interval=interval,
                                                block_runner=runner.begin(bool(interval)), **opts)
                    with t.inference_mode():
                        runner.poison()
                    self.assertEqual(output, rows)
                    self.assert_state_close(actual, expected)
                    for name in ("decoder_valid_steps", "decoder_emissions", "decoder_forced_advances"):
                        self.assertEqual(stats[name], normal[name])
                    self.assertEqual(stats["decoder_joint_calls"], 3 * runner.calls)
                    self.assertEqual(stats["decoder_borrowed_blocks"], runner.calls if interval else 0)
                    self.assertEqual(stats["decoder_output_clones"], runner.calls + 3 if interval else 7 * runner.calls)
                    self.assertEqual(runner.copies, 5 * runner.calls + 3 if interval else 8 * runner.calls)

    def test_replay_checks_bound_jumps_inactive_rows_and_hard_budget(self):
        dec = self.forced("tdt")
        runner = _StagedBlock()
        opts = dict(strategy="blocked", block_size=2, block_runner=runner)
        x = self.stimulus(dec, [[1]*24], [[2]*24])
        rows, state, stats = dec(x, [17], replay_interval=1, **opts)
        self.assertEqual(rows[0].frames, (0, 4, 8, 12, 16))
        self.assertEqual((runner.calls, stats["decoder_progress_checks"]), (3, 1))
        self.assertEqual(state.carry.item(), 3)
        runner.begin()
        rows, after, stats = dec(x, [2], state=state, replay_interval=8, **opts)
        self.assertEqual(rows[0].ids, ())
        self.assertEqual((runner.calls, stats["decoder_progress_checks"], stats["decoder_output_clones"]), (0, 0, 0))
        self.assertEqual(after.carry.item(), 1)
        short, _, stats = dec(x, [3], state=after, replay_interval=8, **opts)
        self.assertEqual(short[0].frames, (20,))
        self.assertEqual((runner.calls, stats["decoder_progress_checks"]), (3, 1))
        runner.begin()
        x[:, 0].fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            dec(x, [17], replay_interval=8, **opts)

    def test_replay_refreshes_remaining_bound_without_changing_stop_block(self):
        dec = self.forced("tdt")
        # Row 0 starts longest, but row 1 takes more steps. The last jump
        # leaves both active rows beyond their ends. Row 2 has length zero.
        x = self.stimulus(dec, [[1]*200, [2]*200, [3]*200],
                          [[2]*200, [1]*127 + [2]*73, [0]*200])
        lengths = [199, 128, 0]
        opts = dict(strategy="blocked", block_size=8)
        expected, memory, normal = dec(x, lengths, **opts)
        self.assertEqual(memory.carry.tolist(), [1, 3, 0])
        for interval in range(1, 9):
            runner = _StagedBlock()
            rows, state, stats = dec(x, lengths, block_runner=runner, replay_interval=interval, **opts)
            self.assertEqual(rows, expected)
            self.assert_state_close(state, memory)
            self.assertEqual(stats["decoder_valid_steps"], normal["decoder_valid_steps"])
            self.assertEqual(runner.calls, ((16 + interval - 1) // interval) * interval)
            if interval == 1:
                self.assertEqual(runner.outputs[-1].dtype, self.t.long)
                self.assertEqual(stats["decoder_progress_checks"], 7)
            else:
                self.assertEqual(runner.outputs[-1].dtype, self.t.bool)
                self.assertEqual(stats["decoder_progress_checks"], runner.calls // interval - 6 // interval)

        # A boolean replay implementation remains correct without distances.
        def legacy(fn, n, *args):
            *outputs, distance = fn(n, *args)
            return *outputs, distance > 0

        rows, state, stats = dec(x, lengths, block_runner=legacy, replay_interval=1, **opts)
        self.assertEqual((rows, stats["decoder_progress_checks"]), (expected, 10))
        self.assert_state_close(state, memory)

    def test_replay_distance_handles_negative_overshoot_and_rnnt_forces(self):
        dec = self.forced("tdt")
        x = self.stimulus(dec, [[1]*9], [[2]*9])
        rows, state, stats = dec(x, [9], strategy="blocked", block_size=2,
                                 block_runner=_StagedBlock(), replay_interval=1)
        self.assertEqual(rows[0].frames, (0, 4, 8))
        self.assertEqual((state.carry.item(), stats["decoder_progress_checks"]), (3, 1))
        dec = self.forced("rnnt", limit=2)
        x = self.stimulus(dec, [[1]*64])
        rows, state, stats = dec(x, [64], strategy="blocked", block_size=8,
                                 block_runner=_StagedBlock(), replay_interval=1)
        self.assertEqual(rows[0].frames, tuple(i // 2 for i in range(128)))
        self.assertEqual((stats["decoder_joint_calls"], stats["decoder_progress_checks"]), (128, 5))
        self.assertEqual(stats["decoder_forced_advances"], 64)

    def test_cpu_storage_simulation_is_separate_from_graph_replay(self):
        dec = self.forced("tdt").pack_gates()
        x = self.stimulus(dec, [[1]*17, [2]*17], [[2]*17, [1]*17])
        n = self.t.tensor([17, 6])
        ref, whole, _ = dec(x, n)
        for chunk in (None, 5):
            first = None
            for interval in (0, 1):
                rows, state, result = simulate_replay(dec, x, n, chunk=chunk, block_size=2, replay_interval=interval)
                self.assertEqual(rows, ref)
                self.assert_state_close(state, whole)
                self.assertNotIn("timed_graph", result)
                storage = result["simulation"]
                self.assertEqual(storage["chunks"], 4 if chunk else 1)
                if interval:
                    self.assertLess(storage["input_bytes"], first)
                else:
                    first = storage["input_bytes"]
        with self.assertRaisesRegex(ValueError, "chunk"):
            simulate_replay(dec, x, n, chunk=0)

    def test_replay_interval_rejects_invalid_inputs_and_stalled_runner(self):
        dec = self.forced("rnnt", limit=2)
        x = self.stimulus(dec, [[3]*20])
        opts = dict(strategy="blocked", block_size=3)
        for interval in (-1, True, .5, None, 9):
            with self.assertRaisesRegex(ValueError, "replay_interval"):
                dec(x, [20], replay_interval=interval, block_runner=_StagedBlock(), **opts)
        with self.assertRaisesRegex(ValueError, "block_runner"):
            dec(x, [20], replay_interval=1, **opts)
        for n in (-1, 21):
            with self.assertRaisesRegex(ValueError, "length"):
                dec(x, [n], replay_interval=1, block_runner=_StagedBlock(), **opts)
        runner = _StagedBlock()
        _, _, stats = dec(x, [20], replay_interval=1, block_runner=runner, **opts)
        self.assertEqual((runner.calls, stats["decoder_progress_checks"]), (7, 1))

        def stalled(fn, steps, *args):
            *rest, pending = fn(steps, *args)
            return *rest, pending.fill_(True)

        for interval in (1, 8):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                dec(x, [2], replay_interval=interval, block_runner=stalled, **opts)

    def test_local_block_candidate_matches_each_result_and_cannot_replace_owner(self):
        dec = self.forced("tdt")
        x = self.stimulus(dec, [[0, 3, 2, 1]], [[1, 0, 0, 1]])
        decision = type(dec)._decision
        rows, _, report = verify_blocks(dec, x, [4], decision=decision, block_size=2, repeats=2)
        self.assertEqual(rows, dec(x, [4])[0])
        self.assertEqual(report["warmup"]["checked_blocks"], 3)
        self.assertTrue(report["non_graph_matched"])
        self.assertEqual(report["non_graph_decoder"]["decoder_output_clones"], 0)
        self.assertEqual(len(report["elapsed_ns"]), 2)

        def damaged(model, *args):
            labels, emit, after, streak, record = decision(model, *args)
            return labels, emit, after + 1, streak, record

        with self.assertRaisesRegex(AssertionError, "block 0"):
            verify_blocks(dec, x, [4], decision=damaged)
        self.assertIs(dec._decision.__func__, decision)
        self.assertIsNone(dec.decision_kernel)
        dec.decision_kernel = damaged
        self.assertEqual(dec(x, [4], strategy="reference")[0], rows)
        with self.assertRaisesRegex(AssertionError, "block 0"):
            verify_blocks(dec, x, [4])
        with self.assertRaisesRegex(ValueError, "Ascend"):
            verify_blocks(dec, x, [4], graph=True)

    def test_independent_decode_catches_state_corruption_outside_the_graph(self):
        from dataclasses import replace
        from unittest.mock import patch

        dec = self.forced("rnnt")
        x = self.stimulus(dec, [[0, 1, 3, 2]])
        forward = type(dec).forward

        def corrupt(model, *args, **kwargs):
            rows, state, stats = forward(model, *args, **kwargs)
            if kwargs.get("block_runner") is not None:
                # Every block still agrees. Only the exported snapshot is wrong.
                state = replace(state, offset=state.offset + 1)
            return rows, state, stats

        with patch.object(type(dec), "forward", corrupt), self.assertRaisesRegex(AssertionError, "non-graph"):
            verify_blocks(dec, x, [4], block_size=2)
        with self.assertRaisesRegex(ValueError, "replay_interval"):
            verify_blocks(dec, x, [4], replay_interval=1)

    def test_flat_indexing_and_optional_gather_match_legacy_even_on_long_overshoot(self):
        import copy
        t = self.t
        for kind in ("tdt", "rnnt"):
            dec = self.build(options(kind, hidden=7, layers=2), kind)
            legacy = copy.copy(dec)
            legacy.gather_kernel = type(dec)._gather
            x = t.randn(4, 12, dec.width)
            lengths = t.tensor([12, 4, 0, 8])
            now = t.tensor([11, 4, 1 << 62, 2])
            with t.inference_mode():
                enc = dec.joint.enc(x)
                s = dec._start(x, lengths, False)
                active, fused = dec._gather(enc, now, lengths, s.predictor[0])
                self.assertEqual(active.tolist(), [True, False, False, True])
                self.assertTrue(t.equal(fused, enc[t.arange(4), [11, 0, 0, 2]] + s.predictor[0]))
                args = (3, enc, lengths, t.tensor(dec.durations), now, t.zeros_like(now), *s.predictor)
                a, b = dec.block(*args), legacy.block(*args)
                self.assertTrue(all(t.equal(u, v) for u, v in zip(a, b, strict=True)))
            rows, _, report = verify_blocks(dec, x, lengths, block_size=4, gather=type(dec)._gather)
            self.assertEqual(rows, dec(x, lengths, strategy="reference")[0])
            self.assertTrue(report["non_graph_matched"])

        dec = self.forced("tdt")
        x = self.stimulus(dec, [[1, 2]], [[1, 1]])
        original = dec(x, [2], strategy="reference")[0]

        def wrong(model, enc, time, lengths, pred):
            return time < lengths, t.zeros_like(pred)

        dec.gather_kernel = wrong
        self.assertEqual(dec(x, [2], strategy="reference")[0], original)
        with self.assertRaisesRegex(AssertionError, "block 0"):
            verify_blocks(dec, x, [2])

    def test_invalid_carry_cannot_select_the_previous_stream(self):
        from dataclasses import replace
        t = self.t
        for kind in ("tdt", "rnnt"):
            dec = self.forced(kind)
            x = self.stimulus(dec, [[3, 1], [2, 2]])
            _, state, _ = dec(x[:, :0], [0, 0])
            # With width 2, row one's invalid local index -1 would silently
            # gather row zero's final frame from a flattened representation.
            for bad in (t.tensor([0, -1]), t.tensor([0]), t.zeros(2, dtype=t.int32), None):
                for interval in (0, 1):
                    runner = _StagedBlock()
                    with self.assertRaisesRegex(ValueError, "carry"):
                        dec(x, [0, 2], state=replace(state, carry=bad), strategy="blocked",
                            replay_interval=interval, block_runner=runner)
                    self.assertEqual(runner.calls, 0)

    def test_duration_and_time_must_fit_int64(self):
        last = self.t.iinfo(self.t.long).max
        with self.assertRaisesRegex(ValueError, "durations"):
            self.build(options(durations=(0, last + 1)), "tdt")
        with self.assertRaisesRegex(ValueError, "max_symbols"):
            self.build(options(limit=last + 1), "rnnt")
        dec = self.forced("tdt", durations=(0, 1, last))
        x = self.stimulus(dec, [[1, 2]], [[2, 2]])
        with self.assertRaisesRegex(ValueError, "overflow"):
            dec(x, [2], strategy="blocked")
        rows, state, _ = dec(x[:, :1], [1], strategy="blocked")
        self.assertEqual(rows[0].durations, (last,))
        self.assertEqual(state.carry.item(), last - 1)
        rows, state, _ = dec(x[:, :1], [1], state=state, strategy="blocked",
                             block_runner=_StagedBlock(), replay_interval=1)
        self.assertEqual(rows[0].ids, ())
        self.assertEqual(state.carry.item(), last - 2)

    def test_native_decision_inputs_are_dense_even_for_strided_lengths(self):
        dec = self.forced("rnnt")
        x = self.stimulus(dec, [[3, 0, 1], [0, 3, 2]])
        n = self.t.tensor([3, 0, 1, 0])[::2]
        self.assertFalse(n.is_contiguous())

        def check(model, *parts):
            self.assertTrue(all(v.is_contiguous() for v in parts))
            return model._decision(*parts)

        expected = dec(x, n)[0]
        dec.decision_kernel = check
        rows, _, _ = dec(x, n, strategy="blocked")
        self.assertEqual(rows, expected)

    def test_optional_gate_kernel_commits_only_emitted_rows_and_keeps_independent_layers(self):
        import copy
        t = self.t
        for kind in ("tdt", "rnnt"):
            dec = self.build(options(kind, hidden=16, layers=3), kind).pack_gates()
            plain = copy.copy(dec)
            calls = []

            def gate(head, gates, old_h, old_c, emit, out_h, out_c):
                self.assertTrue(all(x.is_contiguous() for x in (gates, old_h, old_c, emit, out_h, out_c)))
                self.assertEqual(gates.shape, (3, 64))
                self.assertEqual(len({v.data_ptr() for v in (old_h, old_c, out_h, out_c)}), 4)
                masked = gates.masked_fill(~emit[:, None], float("nan"))
                _gate_reference(head, masked, old_h, old_c, emit, out_h, out_c)
                self.assertTrue(t.equal(out_h[~emit], old_h[~emit]))
                self.assertTrue(t.equal(out_c[~emit], old_c[~emit]))
                calls.append(out_h.data_ptr())

            dec.gate_kernel = gate
            x = t.randn(3, 11, dec.width)
            for strategy in ("reference", "eager", "blocked"):
                calls.clear()
                actual = expected = None
                for part, lengths in ((x[:, :5], [5, 1, 0]), (x[:, 5:], [4, 6, 0])):
                    before = len(calls)
                    baseline, expected, _ = plain(part, lengths, strategy=strategy, state=expected)
                    rows, actual, counts = dec(part, lengths, strategy=strategy, state=actual)
                    self.assertEqual(rows, baseline)
                    self.assert_state_close(actual, expected)
                    self.assertEqual(len(calls) - before, counts["decoder_gate_kernel_calls"])
                    for start in range(before, len(calls), 3):
                        self.assertEqual(len(set(calls[start:start+3])), 3)
                if strategy == "reference":
                    self.assertFalse(calls)
                if strategy == "blocked":
                    self.assertTrue(calls)
            _, _, report = verify_blocks(plain, x, [10, 3, 0], gate=gate, block_size=4)
            self.assertTrue(report["non_graph_matched"])
            self.assertEqual(report["decoder"]["decoder_gate_kernel_calls"],
                             3 * report["decoder"]["decoder_joint_calls"])
            self.assertEqual(report["non_graph_decoder"]["decoder_gate_kernel_calls"], 0)

    def test_gate_kernel_rejects_incompatible_layout_and_detects_damaged_commit(self):
        t = self.t
        for size in (-1, 7):
            dec = self.build(options(cell=size), "tdt")
            if size != -1:
                dec.pack_gates()
            dec.gate_kernel = _gate_reference
            with self.assertRaisesRegex(ValueError, "packed predictor"):
                dec(t.randn(1, 1, dec.width), [1], strategy="blocked")
        dec = self.forced("rnnt", hidden=16).pack_gates()
        x = self.stimulus(dec, [[3, 3]])

        def wrong(*args):
            _gate_reference(*args)
            args[-1].fill_(1)

        with self.assertRaisesRegex(AssertionError, "block 0"):
            verify_blocks(dec, x, [2], gate=wrong)
        _, _, report = verify_blocks(dec, x, [2], gate=wrong, gate_diagnostics=True)
        self.assertFalse(report["non_graph_matched"])
        drift = report["gate_diagnostics"]
        self.assertEqual(drift["state"]["cell"]["max_abs"], 1)
        self.assertGreater(drift["blocks"]["cell"]["different"], 0)
        self.assertEqual(drift["rows"], dict(ids=0, frames=0, durations=0))
        self.assertTrue(drift["candidate_non_graph_matched"])
        with self.assertRaisesRegex(ValueError, "gate_diagnostics"):
            verify_blocks(dec, x, [2], gate_diagnostics=True)

    def test_decision_supplies_first_affine_without_repeating_embedding_lookup(self):
        import copy
        t = self.t
        for kind, cell, layers, gate in (("rnnt", -1, 1, False), ("tdt", 24, 2, False), ("tdt", -1, 3, True)):
            head = self.build(options(kind, hidden=16, cell=cell, layers=layers, durations=(4, 0, 1)), kind)
            head.pack_gates()
            target = copy.copy(head)
            target.decision_input_kernel = _decision_input_reference
            target.decision_kernel = lambda *args: self.fail("decision ran twice")
            if gate:
                target.gate_kernel = _gate_reference
            x = t.randn(3, 11, head.width)
            lengths = t.tensor([11, 6, 0])
            for strategy in ("reference", "eager", "blocked"):
                opts = dict(strategy=strategy, block_size=3)
                expected = head(x, lengths, **opts)
                lookups = []
                token = head.decoder.prediction.embed.register_forward_hook(
                    lambda module, args, result: lookups.append(args[0].tolist()))
                try:
                    runner = dict(block_runner=_StagedBlock(), replay_interval=2) if strategy == "blocked" else {}
                    actual = target(x, lengths, **opts, **runner)
                finally:
                    token.remove()
                _check_complete(actual, expected)
                report = actual[2]
                if strategy == "reference":
                    self.assertEqual(report["decoder_decision_input_calls"], 0)
                else:
                    self.assertEqual(lookups, [[head.blank] * 3])
                    self.assertEqual(report["decoder_decision_input_calls"], report["decoder_joint_calls"])
            _, _, stats = verify_blocks(head, x, lengths, decision_input=_decision_input_reference,
                                         gate=target.gate_kernel)
            self.assertTrue(stats["non_graph_matched"])
            self.assertEqual(stats["non_graph_decoder"]["decoder_decision_input_calls"], 0)

    def test_paired_decision_requires_packed_gates_and_exact_input_order(self):
        t = self.t
        dec = self.build(options(hidden=16), "tdt")
        x = t.randn(2, 4, dec.width)
        with self.assertRaisesRegex(ValueError, "packed predictor"):
            verify_blocks(dec, x, [4, 2], decision_input=_decision_input_reference)
        dec.pack_gates()

        def reversed_halves(*args):
            *values, joined = _decision_input_reference(*args)
            return *values, joined.roll(16, dims=1)

        # Force an emission so the wrong predictor input cannot be masked away.
        with t.no_grad():
            dec.joint.joint_net[-1].bias[0] = 100
        with self.assertRaisesRegex(AssertionError, "block 0"):
            verify_blocks(dec, x, [4, 2], decision_input=reversed_halves)

    def test_state_ownership_invalidated_by_load_and_conversion(self):
        for kind in ("ctc", "rnnt", "tdt"):
            a, b = (self.build(options(kind), kind) for _ in range(2))
            x = self.t.randn(1, 4, a.width)
            _, state, _ = a(x, [4])
            with self.assertRaises(ValueError):
                b(x, [4], state=state)
            with self.assertRaises(ValueError):
                a(x.expand(2, -1, -1), [4, 4], state=state)
            with self.assertRaises(ValueError):
                b.merge_states([state])
            a.load_state_dict(b.state_dict())
            with self.assertRaises(ValueError):
                a(x, [4], state=state)
            _, state, _ = a(x, [4])
            a.double()
            with self.assertRaises(ValueError):
                a(x.double(), [4], state=state)

    def test_gate_packing_lifecycle_and_order(self):
        t = self.t
        for kind, cell in (("tdt", -1), ("rnnt", 7)):
            cfg = options(kind, classes=5, cell=cell)
            dec = self.build(cfg, kind)
            with t.device("meta"):
                other = self.build(cfg, kind)
            with self.assertRaises(ValueError):
                other.pack_gates()
            params = dec.state_dict()
            x = t.randn(3, 13, dec.width)
            lengths = [11, 13, 0]
            rows, old, _ = dec(x, lengths)
            self.assertIs(dec.pack_gates(), dec)
            self.assertTrue(dec.gates_packed)
            self.assertEqual(set(params), set(dec.state_dict()))
            with self.assertRaises(ValueError):
                dec(x, lengths, state=old)
            for strategy in ("eager", "blocked", "reference"):
                actual, state, counts = dec(x, lengths, strategy=strategy)
                self.assertEqual(rows, actual)
                t.testing.assert_close(old.predictor, state.predictor, atol=2e-6, rtol=1e-5)
                self.assertEqual(counts["decoder_packed_predictor_calls"],
                                 counts["decoder_predictor_calls"] if strategy != "reference" else 0)
            dec.unpack_gates()
            self.assertFalse(dec.gates_packed)
            with self.assertRaises(ValueError):
                dec(x, lengths, state=state)
            dec.pack_gates().load_state_dict(params)
            self.assertFalse(dec.gates_packed)
            dec.pack_gates().double()
            self.assertFalse(dec.gates_packed)

    def test_packed_low_precision_and_overflow(self):
        t = self.t
        for dtype in (t.float16, t.bfloat16):
            dec = self.forced("tdt").to(dtype)
            x = self.stimulus(dec, [[0, 3, 1, 1, 3, 2]], [[1, 0, 0, 1, 1, 2]]).to(dtype)
            with t.no_grad():
                for parameter in dec.decoder.parameters():
                    parameter.uniform_(-.25, .25)
            rows, state, _ = dec(x, [6])
            packed, other, _ = dec.pack_gates()(x, [6], strategy="blocked")
            self.assertEqual(rows, packed)
            t.testing.assert_close(state.predictor, other.predictor, rtol=.02, atol=.004)
            dec.unpack_gates()
            rnn = dec.decoder.prediction.dec_rnn.lstm
            with t.no_grad():
                rnn.bias_ih_l0[0] = rnn.bias_hh_l0[0] = t.finfo(dtype).max
            with self.assertRaises(ValueError):
                dec.pack_gates()
            self.assertFalse(dec.gates_packed)

    def test_snapshot_does_not_hold_the_whole_model(self):
        import weakref
        for kind in ("tdt", "rnnt", "ctc"):
            dec = self.build(options(kind), kind)
            _, state, _ = dec(self.t.zeros(1, 1, dec.width), [1])
            ref = weakref.ref(dec)
            del dec
            self.assertIsNone(ref())
            self.assertEqual(state.offset.tolist(), [1])

    def test_single_greedy_exports_keep_independent_frame_budgets(self):
        for kind in ("tdt", "rnnt"):
            cfg = options(kind, limit=3)
            cfg["decoding"].update(strategy="greedy", model_type=kind, beam={"beam_size": 2})
            dec = self.build(cfg, kind)
            dec.load_state_dict(self.forced(kind).state_dict())
            x = self.stimulus(dec, [[3, 1, 2, 3], [2, 3, 0, 3]],
                              [[0, 0, 1, 0], [2, 0, 1, 0]] if kind == "tdt" else None)
            expected = [dec(x[i:i+1], [n], strategy="reference")[0][0] for i, n in enumerate((4, 3))]
            if kind == "tdt":
                self.assertEqual(expected, [self.Result((1, 1, 1, 2), (1, 1, 1, 2), (0, 0, 0, 1)),
                                            self.Result((2,), (0,), (4,))])
            for strategy in ("eager", "blocked"):
                self.assertEqual(dec(x, [4, 3], strategy=strategy)[0], expected)

    def test_incompatible_saved_decoding_and_training_tables(self):
        cfg = options()
        cfg["loss"] = {"tdt_kwargs": {"durations": [0, 1, 3]}}
        with self.assertRaises(ValueError):
            self.build(cfg, "tdt")
        cfg = options()
        cfg["model_defaults"] = {"tdt_durations": [0, 4, 1]}
        with self.assertRaises(ValueError):
            self.build(cfg, "tdt")
        cfg = options("rnnt")
        cfg["decoding"]["greedy"]["ngram_lm_model"] = "local-lm"
        with self.assertRaises(ValueError):
            self.build(cfg, "rnnt")
        for kind in ("tdt", "rnnt", "ctc"):
            cfg = options(kind)
            cfg.setdefault("decoding", {})["greedy"] = {"boosting_tree": {"key_phrases_list": ["term"]}}
            with self.assertRaises(ValueError):
                self.build(cfg, kind)
            cfg = options(kind)
            cfg["decoder"]["_target_"] = "example.other.Decoder"
            with self.assertRaises(ValueError):
                self.build(cfg, kind)
            cfg = options(kind)
            cfg.setdefault("decoding", {})["strategy"] = "beam"
            with self.assertRaises(ValueError):
                self.build(cfg, kind)

    def test_bad_layout_lengths_nonfinite_and_strategy_are_rejected(self):
        t = self.t
        for kind in ("tdt", "rnnt", "ctc"):
            dec = self.build(options(kind), kind)
            x = t.randn(1, 2, dec.width)
            for bad in ([-1], [3], [1.5], [True], [[1]], [1, 2], []):
                with self.assertRaises(ValueError):
                    dec(x, bad)
            with self.assertRaises(ValueError):
                dec(x[:, :, :-1], [1])
            with self.assertRaises(ValueError):
                dec(x.double(), [2])
            with self.assertRaises(ValueError):
                dec(x, [1], strategy="beam")
            x[:, 1].fill_(float("nan"))
            dec(x, [1])
            x[:, 0].fill_(float("nan"))
            with self.assertRaises(ValueError):
                dec(x, [2])
        dec = self.build(options(), "tdt")
        with self.assertRaises(ValueError):
            dec(t.randn(1, 1, dec.width), [1], strategy="blocked", block_size=0)
        for bad in ([0, -1, 1], [0, 1, 1], [0, True], []):
            with self.assertRaises(ValueError):
                self.build(options(durations=bad), "tdt")
        cfg = options()
        cfg["decoder"]["vocab_size"] = 4
        with self.assertRaises(ValueError):
            self.build(cfg, "tdt")
        with self.assertRaises(ValueError):
            self.build(options(limit=0), "tdt")
        with self.assertRaises(ValueError):
            self.build(options(), "rnnt")


def _replay_check():
    """Compare the original boolean block against the selected graph body on CPU."""
    from collections import Counter, defaultdict
    import random
    import torch
    from models.parakeet.decoding import build_decoder

    torch.set_num_threads(1)
    torch.manual_seed(177)
    rng = random.Random(177)
    totals = defaultdict(Counter)

    def tensors(state):
        return (state.offset, state.carry, *state.predictor)

    def storage(runner):
        return runner.calls, runner.copies, runner.input_bytes

    for durations in ((0, 1, 2, 3, 4), (0, 4, 1), (0,), ()):
        kind = "tdt" if durations else "rnnt"
        for size in (2, 4, 8):
            for batch in (1, 3):
                config = options(kind, limit=rng.choice((1, 2, 3)), durations=durations)
                old, new = (build_decoder(config, kind) for _ in range(2))
                new.load_state_dict(old.state_dict())
                if batch == 3:
                    old.pack_gates()
                    new.pack_gates()
                data = [torch.randn(batch, 25, new.width) for _ in range(2)]
                lengths = [[25], [19]] if batch == 1 else [[24, 9, 0], [4, 23, 25]]
                left, right = _StagedBlock(), _StagedBlock()

                def boolean(_fn, block_size, *args):
                    return left(old.block, block_size, *args)

                for interval in range(9):
                    opts = dict(strategy="blocked", block_size=size, replay_interval=interval)
                    a = b = None
                    for x, n in zip(data, lengths, strict=True):
                        left.begin(bool(interval))
                        right.begin(bool(interval))
                        rows, a, first = old(x, n, state=a, block_runner=boolean, **opts)
                        result, b, second = new(x, n, state=b, block_runner=right, **opts)
                        states = zip(tensors(a), tensors(b), strict=True)
                        if rows != result or any(not torch.equal(u, v) for u, v in states):
                            raise AssertionError("changed emissions or predictor state")
                        before = first.pop("decoder_progress_checks")
                        after = second.pop("decoder_progress_checks")
                        if first != second or storage(left) != storage(right):
                            raise AssertionError("changed graph execution or storage")
                        if after > before or (interval != 1 and after != before):
                            raise AssertionError("unexpected check count")
                        totals[kind, interval].update(cases=1, boolean=before, selected=after)
    for (kind, interval), counts in totals.items():
        print(kind, "interval", interval, dict(counts))


def _graph_check():
    """Check static FX capture without a graph break or a device-specific backend."""
    import torch
    from models.parakeet.decoding import build_decoder

    torch.set_num_threads(1)
    torch.manual_seed(177)
    for kind, packed in (("tdt", False), ("tdt", True), ("rnnt", False), ("rnnt", True)):
        dec = build_decoder(options(kind, hidden=8), kind)
        if packed:
            dec.pack_gates()
        graphs = []

        def backend(gm, inputs):
            graphs.append(len(list(gm.graph.nodes)))
            return gm.forward

        compiled = torch.compile(dec.block, fullgraph=True, backend=backend, dynamic=False)
        distances = []

        def distance_backend(gm, inputs):
            distances.append(len(list(gm.graph.nodes)))
            return gm.forward

        signed = torch.compile(dec._distance_block, fullgraph=True, backend=distance_backend, dynamic=False)
        runner = _StagedBlock()

        def replay(fn, n, *xs):
            return runner(signed if fn == dec._distance_block else compiled, n, *xs)

        for step in (1, 2):
            x = torch.randn(3, 17, dec.width)
            lens = [17, 3 * step, 2]
            opts = dict(strategy="blocked", block_size=4)
            rows, state, counts = dec(x, lens, **opts)
            runner.begin(False)
            actual, result, stats = dec(x, lens, block_runner=replay, **opts)
            counts["decoder_output_clones"] = counts["decoder_progress_checks"] * 7
            if rows != actual or counts != stats or len(graphs) != 1:
                raise AssertionError("changed results or recaptured the block")
            torch.testing.assert_close(state.carry, result.carry)
            torch.testing.assert_close(state.predictor, result.predictor)
            runner.begin()
            staged, after, staged_counts = dec(x, lens, block_runner=replay, replay_interval=2, **opts)
            if rows != staged or staged_counts["decoder_borrowed_blocks"] != runner.calls or len(graphs) != 1:
                raise AssertionError("borrowed outputs changed results or recaptured the block")
            torch.testing.assert_close(state.carry, after.carry)
            torch.testing.assert_close(state.predictor, after.predictor)
            runner.begin()
            staged, after, staged_counts = dec(x, lens, block_runner=replay, replay_interval=1, **opts)
            if (rows != staged or len(distances) != 1
                    or staged_counts["decoder_joint_calls"] != counts["decoder_joint_calls"]):
                raise AssertionError("dynamic checks changed results, replay length or graph count")
            torch.testing.assert_close(state.carry, after.carry)
            torch.testing.assert_close(state.predictor, after.predictor)
        print(kind, "packed" if packed else "unpacked", "CPU FX nodes per graph, boolean", graphs[0],
              "signed", distances[0], "both inputs matched")


def _inputs(path, width, model_id, *, first_row=False):
    import hashlib
    import torch

    supplied = False
    if path:
        data = torch.load(path, weights_only=True, map_location="cpu")
        if not isinstance(data, dict) or data.get("model_id", model_id) != model_id:
            raise ValueError("encoded input came from another model")
        x, lengths = data.get("x"), data.get("lengths")
        if (type(x) is not torch.Tensor or type(lengths) is not torch.Tensor or not x.is_floating_point()
                or lengths.dtype not in (torch.int32, torch.int64)):
            raise ValueError("expected integer lengths and floating point features")
        supplied = "model_id" in data
        x, lengths = x.float(), lengths.long()
    else:
        x = torch.randn(4, 16, width, generator=torch.Generator().manual_seed(177))
        lengths = torch.tensor([16, 11, 3, 0])
    if x.ndim != 3 or x.size(-1) != width or not len(x) or not x.size(1) or lengths.shape != (len(x),):
        raise ValueError("unexpected encoded shape")
    if ((lengths < 0) | (lengths > x.shape[1])).any():
        raise ValueError("length outside supplied frames")
    if first_row:
        if not lengths[0]:
            raise ValueError("first row has no valid frames")
        x, lengths = x[:1, :int(lengths[0])], lengths[:1]
    info = dict(shape=list(x.shape), lengths=lengths.tolist(), input="supplied" if path else "synthetic",
                input_id_supplied=supplied, x_sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest())
    return x, lengths, info


def _context(torch, device):
    from contextlib import nullcontext
    if device.type == "npu":
        from sdk.nvidia_speech import _base_format
        return _base_format(device)
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def _record_drift(summary, names, reference, candidate):
    """Compare same-shaped tensors outside timing. Reject any non-finite state."""
    import torch
    for key, a, b in zip(names, reference, candidate, strict=True):
        if a.dtype != b.dtype or a.device != b.device or a.shape != b.shape:
            raise AssertionError(f"changed gate diagnostic layout for {key}")
        a, b = a.cpu(), b.cpu()
        record = summary.setdefault(key, dict(elements=0, different=0))
        record["elements"] += a.numel()
        record["different"] += int((a != b).sum())
        if a.is_floating_point():
            delta = (a.float() - b.float()).abs()
            if not delta.isfinite().all():
                raise AssertionError(f"non-finite gate diagnostic for {key}")
            record["max_abs"] = max(record.get("max_abs", 0.0), float(delta.amax()))


_DECISIONS = ("decoder_emissions", "decoder_valid_steps", "decoder_forced_advances")


def _check_complete(result, baseline):
    import torch
    rows, after, report = result
    reference, memory, counters = baseline
    if rows != reference or any(report[k] != counters[k] for k in _DECISIONS):
        raise AssertionError("decisions differ from independent non-graph decode")
    before = (memory.offset, memory.carry, *memory.predictor)
    now = (after.offset, after.carry, *after.predictor)
    for i, (a, b) in enumerate(zip(before, now, strict=True)):
        if a.dtype != b.dtype or a.device != b.device or not torch.equal(a, b):
            raise AssertionError(f"state {i} differs from independent non-graph decode")


def simulate_replay(dec, x, lengths, *, chunk=None, block_size=8, replay_interval=0):
    """CPU storage test only. Deliberately report no graph count or timing."""
    import copy
    from collections import Counter
    import torch
    from models.parakeet.decoding import Decoded

    width = x.size(1) if chunk is None else chunk
    if not 1 <= width <= x.size(1) or not 1 <= block_size <= 64:
        raise ValueError("invalid simulation chunk or block size")
    if x.device.type != "cpu" or any((dec.decision_kernel, dec.decision_input_kernel,
                                      dec.gather_kernel, dec.gate_kernel)):
        raise ValueError("storage simulation requires a CPU transducer without external kernels")
    legacy = copy.copy(dec)
    legacy.gather_kernel = type(dec)._gather
    runner, parts = _StagedBlock(), []
    totals, unmodified, storage = Counter(), Counter(), Counter()
    state = reference = None
    opts = dict(strategy="blocked", block_size=block_size)
    with torch.inference_mode():
        for start in range(0, x.size(1), width):
            part = x[:, start:start + width]
            if part.size(1) < width:
                part = torch.nn.functional.pad(part, (0, 0, 0, width - part.size(1)))
            sizes = (lengths - start).clamp(0, width)
            baseline = legacy(part, sizes, state=reference, **opts)
            actual = dec(part, sizes, state=state, block_runner=runner.begin(bool(replay_interval)),
                         replay_interval=replay_interval, **opts)
            runner.poison()
            _check_complete(actual, baseline)
            rows, state, counts = actual
            reference = baseline[1]
            parts.append(rows)
            totals.update(counts)
            unmodified.update(baseline[2])
            storage.update(chunks=1, blocks=runner.calls, input_copies=runner.copies, input_bytes=runner.input_bytes)
    rows = [Decoded(*(tuple(v for row in utterance for v in getattr(row, key))
                      for key in ("ids", "frames", "durations"))) for utterance in zip(*parts, strict=True)]
    return rows, state, dict(decoder=dict(totals), non_graph_decoder=dict(unmodified), non_graph_matched=True,
                             simulation=dict(storage, chunk_frames=width))


def verify_blocks(dec, x, lengths, *, block_size=8, decision=None, decision_input=None, gather=None, gate=None,
                  graph=False, repeats=1, replay_interval=0, gate_diagnostics=False):
    """Check a local callable and/or actual graph replays without importing NeMo.

    Callables use _decision's, _gather's and _gate_reference's signatures. Use a private
    decoder with final dtype and weights. Default checks are exact. Explicit
    gate diagnostics measure drift against the baseline while retaining an
    exact check against a full independent replay-free run of the candidate.
    """
    from collections import Counter
    from contextlib import ExitStack
    import copy
    from time import perf_counter_ns

    import torch
    from models.fastconformer.graphs import GraphPool

    if dec.kind not in ("tdt", "rnnt") or repeats < 1 or not 1 <= block_size <= 64:
        raise ValueError("expected a transducer, positive repetitions and a block size in 1..64")
    if graph and x.device.type != "npu":
        raise ValueError("actual graph check requires an Ascend device")
    if replay_interval and not graph:
        raise ValueError("replay_interval requires graph replay")
    if gate_diagnostics and gate is None and dec.gate_kernel is None:
        raise ValueError("gate_diagnostics requires a gate kernel")
    with torch.inference_mode(), ExitStack() as stack:
        stack.enter_context(_context(torch, x.device))
        baseline_head = copy.copy(dec)
        baseline_head.decision_kernel = None
        baseline_head.decision_input_kernel = None
        baseline_head.gather_kernel = None
        baseline_head.gate_kernel = None
        target = copy.copy(dec)
        if decision is not None:
            target.decision_kernel = decision
        if decision_input is not None:
            target.decision_input_kernel = decision_input
        if gather is not None:
            target.gather_kernel = gather
        if gate is not None:
            target.gate_kernel = gate
        counts, owner = Counter(), object()
        if graph:
            pool = GraphPool(owner, capacity=2)
            stack.callback(pool.close)

        skip = 0
        drift = dict(blocks={}, state={})

        def replay(fn, n, *args):
            nonlocal skip
            result = pool.run(owner, "decoder", n, lambda *v: fn(n, *v), args, counts, skip_prefix=skip)
            if replay_interval:
                skip = 3
            return result

        def checked(fn, n, *args):
            baseline_fn = baseline_head._distance_block if replay_interval == 1 else baseline_head.block
            baseline = baseline_fn(n, *args)
            # Borrowed args can be overwritten by replay. Obtain the control
            # and the direct candidate output before touching any graph slot.
            direct = fn(n, *args) if gate_diagnostics and graph else None
            output = replay(fn, n, *args) if graph else fn(n, *args)
            if gate_diagnostics:
                fields = ("time", "streak", "prediction", "hidden", "cell", "events", "pending")
                _record_drift(drift["blocks"], fields, baseline, output)
                baseline = direct if graph else output
            for i, (a, b) in enumerate(zip(baseline, output, strict=True)):
                if a.dtype != b.dtype or a.device != b.device or not torch.equal(a, b):
                    raise AssertionError(f"block {counts['checked_blocks']}, result {i} differs")
            counts["checked_blocks"] += 1
            return output

        def sync():
            if x.device.type != "cpu":
                getattr(torch, x.device.type).synchronize()

        opts = dict(strategy="blocked", block_size=block_size, replay_interval=replay_interval)
        expected, state, stats = target(x, lengths, block_runner=checked, **opts)
        if not counts["checked_blocks"] or graph and not counts["decoder_captures"]:
            raise AssertionError("no block or graph was exercised")
        # Per-block checks consume the candidate's incoming carry. Separately
        # run the entire request without reusing any of that carry or storage.
        # Also keep an independent indexing implementation. Warmup blocks
        # above use flattened index_select, this pass uses the old 3D gather.
        legacy = copy.copy(baseline_head)
        legacy.gather_kernel = type(dec)._gather
        reference, memory, plain = legacy(x, lengths, strategy="blocked", block_size=block_size)
        matched, strict_stats = True, plain
        if gate_diagnostics:
            drift["rows"] = {k: sum(getattr(a, k) != getattr(b, k)
                                    for a, b in zip(reference, expected, strict=True))
                             for k in ("ids", "frames", "durations")}
            drift["count_delta"] = {k: stats[k] - plain[k] for k in _DECISIONS}
            _record_drift(drift["state"], ("offset", "carry", "prediction", "hidden", "cell"),
                          (memory.offset, memory.carry, *memory.predictor),
                          (state.offset, state.carry, *state.predictor))
            matched = (not any(drift["rows"].values()) and not any(drift["count_delta"].values())
                       and not any(v["different"] for v in drift["state"].values()))
            # The diagnostic allows drift relative to the original arithmetic
            # only. A graph/candidate mismatch is still a hard failure.
            reference, memory, strict_stats = target(x, lengths, strategy="blocked", block_size=block_size)

        strict = (reference, memory, strict_stats)
        _check_complete((expected, state, stats), strict)
        warmup = dict(counts)
        counts.clear()
        if not graph:
            # Only the warmup uses a comparison runner in this mode.
            stats["decoder_output_clones"] = 0
        times = []
        for _ in range(repeats):
            skip = 0
            sync()
            start = perf_counter_ns()
            rows, after, current = target(x, lengths, block_runner=replay if graph else None, **opts)
            sync()
            times.append(perf_counter_ns() - start)
            _check_complete((rows, after, current), strict)
            if current != stats:
                raise AssertionError("decoder counters changed on repeat")
        if graph and (counts["decoder_captures"] or counts["decoder_replays"] != repeats * warmup["checked_blocks"]):
            raise AssertionError("missing graph replay or unexpected recapture")
        if graph:
            blocks = warmup["checked_blocks"]
            expected_copies = (5 * blocks + 3) if replay_interval else (8 * blocks)
            if counts["decoder_input_copies"] != repeats * expected_copies:
                raise AssertionError("unexpected graph input copy count")
        report = dict(warmup=warmup, timed_graph=dict(counts), decoder=stats, elapsed_ns=times,
                      non_graph_decoder=plain, non_graph_matched=matched)
        if gate_diagnostics:
            report["gate_diagnostics"] = dict(drift, candidate_non_graph_matched=True)
        return expected, state, report


def _block_check():
    import argparse
    import json
    import torch
    from models.fastconformer.network import Architecture
    from models.fastconformer.source import load_source
    from models.parakeet.decoding import build_decoder
    from sdk.nvidia_speech import _device

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--block-check", action="store_true")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--encoded", type=Path)
    parser.add_argument("--first-row", action="store_true", help="select the first recording without frame padding")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16", "auto"), default="auto")
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--replay-interval", type=int, choices=range(9), default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--pack-gates", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--simulate-replay", action="store_true", help="CPU storage and copy-count test only")
    parser.add_argument("--chunk", type=int, help="split encoded frames for --simulate-replay")
    parser.add_argument("--gather", action="store_true", help="also use the fused frame gather from --kernel-dir")
    parser.add_argument("--gate", action="store_true", help="also use the packed LSTM gate kernel from --kernel-dir")
    parser.add_argument("--decision-input", action="store_true",
                        help="fuse decision with embedding lookup and the first packed predictor input")
    parser.add_argument("--gate-diagnostics", action="store_true",
                        help="measure gate drift while strictly checking candidate versus its non-graph run")
    parser.add_argument("--kernel-dir", type=Path, help="trusted local Ascend C build, separate from model files")
    parser.add_argument("--expected-kernel-id", help="optional identity of that trusted local build")
    args = parser.parse_args()
    if args.expected_kernel_id is not None and args.kernel_dir is None:
        parser.error("--expected-kernel-id requires explicit --kernel-dir")
    if args.gather and args.kernel_dir is None:
        parser.error("--gather requires explicit --kernel-dir")
    if args.gate and (not args.pack_gates or args.kernel_dir is None):
        parser.error("--gate requires --pack-gates and explicit --kernel-dir")
    if args.decision_input and (not args.pack_gates or args.kernel_dir is None):
        parser.error("--decision-input requires --pack-gates and explicit --kernel-dir")
    if args.gate_diagnostics and not args.gate:
        parser.error("--gate-diagnostics requires --gate")
    device, dtype, precision, _ = _device(args.device, args.precision)
    if args.kernel_dir is not None and (device.type != "npu" or device.index is None or dtype != torch.float16):
        parser.error("--kernel-dir requires an FP16 Ascend910B3 target")
    if args.graph and device.type != "npu":
        parser.error("--graph requires an Ascend device")
    if args.simulate_replay and (device.type != "cpu" or args.repeats != 1 or args.graph):
        parser.error("--simulate-replay requires CPU with no graph and no timed repetitions")
    if args.chunk is not None and not args.simulate_replay:
        parser.error("--chunk requires --simulate-replay")
    if args.replay_interval and not (args.graph or args.simulate_replay):
        parser.error("--replay-interval requires --graph or --simulate-replay")
    torch.set_num_threads(1)
    with torch.inference_mode():
        bundle = load_source(args.model)
        kind = Architecture.read(bundle).heads[0]
        if kind not in ("tdt", "rnnt"):
            parser.error("expected a TDT or RNN-T model")
        model_id = bundle.model_id
        with torch.device("meta"):
            dec = build_decoder(bundle.config, kind)
        dec.load_state_dict({k: bundle.state[k] for k in dec.state_dict()}, strict=True, assign=True)
        del bundle
        dec.float()
        x, lengths, inputs = _inputs(args.encoded, dec.width, model_id, first_row=args.first_row)
        original, reference, _ = dec(x, lengths, strategy="eager")
        with _context(torch, device):
            dec.to(device=device, dtype=dtype)
            if args.pack_gates:
                dec.pack_gates()
            kernel = None
            if args.kernel_dir is not None:
                from kernels.temporal import Temporal
                kernel = Temporal(torch, args.kernel_dir, device, expected_id=args.expected_kernel_id)
            opts = dict(block_size=args.block_size, replay_interval=args.replay_interval)
            if args.simulate_replay:
                rows, state, report = simulate_replay(dec, x.to(dtype=dtype), lengths, chunk=args.chunk, **opts)
            else:
                rows, state, report = verify_blocks(dec, x.to(device, dtype), lengths.to(device), **opts,
                                                    graph=args.graph, repeats=args.repeats,
                                                    gather=kernel.gather if args.gather else None,
                                                    gate=kernel.gate if args.gate else None,
                                                    gate_diagnostics=args.gate_diagnostics,
                                                    decision_input=kernel.decide_input if args.decision_input else None,
                                                    decision=kernel.decide if kernel is not None else None)
            diff = {field: sum(getattr(a, field) != getattr(b, field) for a, b in zip(rows, original, strict=True))
                    for field in ("ids", "frames", "durations")}
            diff["carry"] = int((state.carry.cpu() != reference.carry).sum())
            delta = max(float((a.cpu().float() - b).abs().amax()) for a, b in
                        zip(state.predictor, reference.predictor, strict=True))
        report.update(model_id=model_id, torch=torch.__version__, head=kind, device=str(device), precision=precision,
                      block_size=args.block_size, gate_packing=dec.gates_packed, graph=args.graph,
                      replay_interval=args.replay_interval, gather_kernel=args.gather, gate_kernel=args.gate,
                      decision_input_kernel=args.decision_input,
                      kernel_id=kernel.kernel_id if kernel is not None else None,
                      **inputs, cpu_eager_fp32_mismatched_rows=diff,
                      cpu_eager_fp32_state_max_abs=delta)
        print(json.dumps(report, sort_keys=True, allow_nan=False))


def _native(cfg, dec):
    """Build NeMo's own label-looping decoder, never the local reference path."""
    from nemo.collections.asr.modules.rnnt import RNNTDecoder, RNNTJoint
    from nemo.collections.asr.parts.submodules.transducer_decoding.rnnt_label_looping import (
        GreedyBatchedRNNTLabelLoopingComputer,
    )
    from nemo.collections.asr.parts.submodules.transducer_decoding.tdt_label_looping import (
        GreedyBatchedTDTLabelLoopingComputer,
    )
    from models.parakeet.decoding import Decoded

    predictor = RNNTDecoder(**{k: v for k, v in cfg["decoder"].items() if not k.startswith("_")}).eval()
    joint = RNNTJoint(**{k: v for k, v in cfg["joint"].items() if not k.startswith("_")}).eval()
    predictor.load_state_dict(dec.decoder.state_dict())
    joint.load_state_dict(dec.joint.state_dict())
    options = dict(decoder=predictor, joint=joint, blank_index=dec.blank,
                   max_symbols_per_step=dec.limit, allow_cuda_graphs=False)
    if dec.kind == "tdt":
        engine = GreedyBatchedTDTLabelLoopingComputer(**options, durations=list(dec.durations), include_duration=True)
    else:
        engine = GreedyBatchedRNNTLabelLoopingComputer(**options)

    def run(x, lengths, state=None):
        hyp, state = engine.torch_impl(x, lengths, prev_batched_state=state)
        rows = []
        for i, n in enumerate(hyp.current_lengths.tolist()):
            durations = tuple(hyp.token_durations[i, :n].tolist()) if hyp.token_durations is not None else (1,)*n
            rows.append(Decoded(tuple(hyp.transcript[i, :n].tolist()), tuple(hyp.timestamps[i, :n].tolist()),
                                durations))
        return rows, state

    return run


def _compare():
    """Optional component comparison. Requires local weights and NeMo 3.1.0."""
    import argparse
    import json
    import time
    from importlib.metadata import version

    import torch
    from models.fastconformer.source import load_nemo
    from models.parakeet.decoding import build_decoder

    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", required=True, type=Path)
    parser.add_argument("--encoded", type=Path, help="trusted CPU tensor dictionary with x [B,T,D] and lengths [B]")
    parser.add_argument("--chunk", type=int, default=7)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--order", choices=("ABBA", "BAAB"), default="ABBA")
    parser.add_argument("--candidate", choices=("reference", "eager", "blocked"), default="eager")
    parser.add_argument("--pack-gates", action="store_true")
    parser.add_argument("--baseline", choices=("nemo", "unpacked"), default="nemo")
    args = parser.parse_args()
    if args.baseline == "unpacked" and not args.pack_gates:
        parser.error("unpacked baseline requires --pack-gates")
    if args.pack_gates and args.candidate == "reference":
        parser.error("the reference path bypasses packed gates")
    if min(args.chunk, args.block_size, args.repeats) <= 0:
        parser.error("sizes and repetitions must be positive")
    torch.set_num_threads(1)
    with torch.inference_mode():
        bundle = load_nemo(args.compare)
        cfg = bundle.config
        kind = "tdt" if cfg.get("decoding", {}).get("durations") else "rnnt"
        with torch.device("meta"):
            dec = build_decoder(cfg, kind)
        dec.load_state_dict({k: bundle.state[k] for k in dec.state_dict()}, assign=True, strict=True)
        report = dict(model_id=bundle.model_id, kind=kind, torch=torch.__version__,
                      nemo=version("nemo_toolkit"), precision="float32", cpu_threads=torch.get_num_threads())
        del bundle
        dec.float()
        native = _native(cfg, dec)
        if args.baseline == "unpacked":
            with torch.device("meta"):
                plain = build_decoder(cfg, kind)
            plain.load_state_dict(dec.state_dict(), assign=True, strict=True)
        if args.pack_gates:
            dec.pack_gates()
        x, lens, inputs = _inputs(args.encoded, dec.width, report["model_id"])
        report.update(inputs, chunk=args.chunk, block_size=args.block_size)
        expected, original = native(x, lens)
        report["emissions"] = [len(row.ids) for row in expected]

        def check(rows, state, reference, target):
            if rows != reference or not torch.equal(state.offset, target.decoded_lengths):
                raise AssertionError("token IDs, frames, durations or consumed lengths differ from NeMo")
            jumps = torch.zeros_like(state.carry) if target.time_jumps is None else target.time_jumps
            torch.testing.assert_close(state.carry, jumps)
            ref = (target.predictor_outputs[:, 0], *target.predictor_states)
            return max((a - b).abs().amax().item() for a, b in zip(state.predictor, ref, strict=True))

        states = {name: None for name in ("reference", "eager", "blocked")}
        for strategy in states:
            rows, memory, counts = dec(x, lens, strategy=strategy, block_size=args.block_size)
            report[strategy] = dict(counts=counts, state_max_abs=check(rows, memory, expected, original),
                                    chunk_state_max_abs=0.0)
        chunks, official = [], None
        for start in range(0, x.shape[1], args.chunk):
            part = x[:, start:start + args.chunk]
            n = (lens - start).clamp(min=0, max=args.chunk)
            ref, official = native(part, n, official)
            chunks.append(ref)
            for strategy, previous in states.items():
                emitted, states[strategy], _ = dec(part, n, strategy=strategy, state=previous,
                                                    block_size=args.block_size)
                delta = check(emitted, states[strategy], ref, official)
                record = report[strategy]
                record["chunk_state_max_abs"] = max(record["chunk_state_max_abs"], delta)
        report["chunks"] = len(chunks)
        report["chunk_whole_mismatches"] = sum(
            any(tuple(v for rows in chunks for v in getattr(rows[i], key)) != getattr(row, key)
                for key in ("ids", "frames", "durations"))
            for i, row in enumerate(expected)
        )
        report.update(candidate=args.candidate, baseline=args.baseline, packed=dec.gates_packed,
                      order=args.order, repeats=args.repeats, elapsed_ns=[])
        if args.baseline == "unpacked":
            output, _, _ = plain(x, lens, strategy=args.candidate, block_size=args.block_size)
            if output != expected:
                raise AssertionError("unpacked candidate disagrees with NeMo")
        for arm in args.order:
            start = time.perf_counter_ns()
            for _ in range(args.repeats):
                if arm == "A" and args.baseline == "nemo":
                    output, _ = native(x, lens)
                else:
                    model = plain if arm == "A" else dec
                    output, _, _ = model(x, lens, strategy=args.candidate, block_size=args.block_size)
                if output != expected:
                    raise AssertionError("free output changed during timing")
            report["elapsed_ns"].append(time.perf_counter_ns() - start)
        print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    if "--compare" in sys.argv:
        _compare()
    elif "--block-check" in sys.argv:
        _block_check()
    elif "--replay-check" in sys.argv:
        _replay_check()
    elif "--graph-check" in sys.argv:
        _graph_check()
    else:
        unittest.main()
