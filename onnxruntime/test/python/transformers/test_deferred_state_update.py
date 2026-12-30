# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Deferred state updates (pending_state_update / pending_count) for GatedDeltaNet and VarlenCausalConvWithState.

A deferred call must match committing the kept prefix of the previous call's tokens first and then running the
new tokens from that state. Rows that capture all their tokens keep the post-pending state as final_state.
"""

import unittest

import numpy as np
from onnx import TensorProto, helper

import onnxruntime as ort


def _has_cuda() -> bool:
    return "CUDAExecutionProvider" in ort.get_available_providers()


def _legacy_cuda_alloc_available() -> bool:
    # Plugin-only CUDA builds have no in-tree provider, so legacy "cuda" OrtValue allocation fails there.
    try:
        ort.OrtValue.ortvalue_from_shape_and_type([1], np.float32, "cuda", 0)
    except Exception:
        return False
    return True


def _providers():
    providers = [["CPUExecutionProvider"]]
    if _has_cuda():
        providers.append(["CUDAExecutionProvider"])
    return providers


def _vi(name, elem_type, shape):
    return helper.make_tensor_value_info(name, elem_type, shape)


def _session(model, providers):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if "CUDAExecutionProvider" in providers:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return ort.InferenceSession(model.SerializeToString(), options, providers=providers)


def _cu_seqlens(lengths):
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)


class _Gdn:
    # packed: one [T, 2 * hk * dk + hv * dv] QKV input and uniform rows (no cu_seqlens), as GenAI binds the verify
    # window of Qwen3.5. That geometry (hk=16, hv=48, dk=128, dv=128) takes the staged decode kernel on CUDA.
    def __init__(self, hk, hv, dk, dv, capacity, packed=False, per_key_decay=False):
        self.hk, self.hv, self.dk, self.dv, self.capacity = hk, hv, dk, dv, capacity
        self.packed = packed
        self.per_key_decay = per_key_decay
        decay_w = hv * dk if per_key_decay else hv
        self.width = capacity * (decay_w + hk * dk + hv * dv)

    def model(self, pending, with_update=True):
        f16, f32, i32 = TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.INT32
        if self.packed:
            qkv = [_vi("q", f16, ["T", 2 * self.hk * self.dk + self.hv * self.dv])]
        else:
            qkv = [
                _vi("q", f16, ["T", self.hk, self.dk]),
                _vi("k", f16, ["T", self.hk, self.dk]),
                _vi("v", f16, ["T", self.hv, self.dv]),
                _vi("cu", i32, ["B1"]),
            ]
        a_shape = ["T", self.hv, self.dk] if self.per_key_decay else ["T", self.hv]
        dt_shape = [self.hv, self.dk] if self.per_key_decay else [self.hv]
        inputs = [
            *qkv,
            _vi("a", f16, a_shape),
            _vi("b", f16, ["T", self.hv]),
            _vi("s0", f32, ["B", self.hv, self.dv, self.dk]),
            _vi("a_log", f32, [self.hv]),
            _vi("dt_bias", f32, dt_shape),
            _vi("capture", i32, ["B"]),
            _vi("active", i32, [1]),
        ]
        names = [i.name for i in inputs]
        if self.packed:
            names = ["q", "", "", "", *names[1:]]
        if pending:
            inputs += [_vi("pending", f32, ["B", self.width]), _vi("pending_count", i32, ["B"])]
            names += ["pending", "pending_count"]
        node = helper.make_node(
            "GatedDeltaNet",
            names,
            ["out", "final", "update"] if with_update else ["out", "final"],
            domain="com.microsoft",
            gate_activation="kda" if self.per_key_decay else "qwen",
            beta_activation="sigmoid",
            qk_l2_norm=1,
            state_update_capacity=self.capacity,
        )
        outputs = [
            _vi("out", f16, ["T", self.hv, self.dv]),
            _vi("final", f32, ["B", self.hv, self.dv, self.dk]),
        ]
        if with_update:
            outputs.append(_vi("update", f32, ["B", self.width]))
        graph = helper.make_graph([node], "gdn", inputs, outputs)
        return helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
        )

    def tokens(self, rng, n):
        q = rng.standard_normal((n, self.hk, self.dk)).astype(np.float16)
        k = rng.standard_normal((n, self.hk, self.dk)).astype(np.float16)
        v = (0.5 * rng.standard_normal((n, self.hv, self.dv))).astype(np.float16)
        a_shape = (n, self.hv, self.dk) if self.per_key_decay else (n, self.hv)
        gates = {
            "a": rng.standard_normal(a_shape).astype(np.float16),
            "b": rng.standard_normal((n, self.hv)).astype(np.float16),
        }
        if self.packed:
            return {"q": np.concatenate([q.reshape(n, -1), k.reshape(n, -1), v.reshape(n, -1)], axis=1), **gates}
        return {"q": q, "k": k, "v": v, **gates}


class TestDeferredStateUpdate(unittest.TestCase):
    def _gdn_case(self, providers, geo, lengths1, lengths2, kept, capture2, active2=1, alias_state=False):
        if alias_state and "CUDAExecutionProvider" in providers and not _legacy_cuda_alloc_available():
            raise unittest.SkipTest("legacy 'cuda' OrtValue allocation unavailable (CUDA plugin-only build)")
        rng = np.random.default_rng(7)
        batch = len(lengths1)
        plain = _session(geo.model(False), providers)
        deferred = _session(geo.model(True), providers)
        dt_shape = (geo.hv, geo.dk) if geo.per_key_decay else (geo.hv,)
        params = {
            "a_log": rng.uniform(-1.0, 0.5, geo.hv).astype(np.float32),
            "dt_bias": rng.uniform(-0.5, 0.5, dt_shape).astype(np.float32),
        }
        s0 = (0.1 * rng.standard_normal((batch, geo.hv, geo.dv, geo.dk))).astype(np.float32)
        x1 = geo.tokens(rng, sum(lengths1))
        x2 = geo.tokens(rng, sum(lengths2))

        def run(sess, s, tokens, lengths, capture, active=1, alias=False, **extra):
            feeds = dict(tokens, **params)
            if not geo.packed:
                feeds["cu"] = _cu_seqlens(lengths)
            feeds.update(
                s0=s,
                capture=np.asarray(capture, np.int32),
                active=np.asarray([active], np.int32),
                **extra,
            )
            if not alias:
                return sess.run(None, feeds)
            dev = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
            s_buf = np.ascontiguousarray(s.copy())
            kept_refs = [s_buf]
            s_inplace = ort.OrtValue.ortvalue_from_numpy(s_buf, dev, 0)
            out_val = ort.OrtValue.ortvalue_from_shape_and_type([sum(lengths), geo.hv, geo.dv], np.float16, dev, 0)
            upd_val = ort.OrtValue.ortvalue_from_shape_and_type([batch, geo.width], np.float32, dev, 0)
            io = sess.io_binding()
            for k_name, arr in feeds.items():
                if k_name == "s0":
                    io.bind_ortvalue_input("s0", s_inplace)
                elif k_name in ("cu", "capture", "active", "pending_count"):
                    c_arr = np.ascontiguousarray(arr)
                    kept_refs.append(c_arr)
                    io.bind_cpu_input(k_name, c_arr)
                else:
                    c_arr = np.ascontiguousarray(arr)
                    ov = ort.OrtValue.ortvalue_from_numpy(c_arr, dev, 0)
                    kept_refs.extend((c_arr, ov))
                    io.bind_ortvalue_input(k_name, ov)
            io.bind_ortvalue_output("out", out_val)
            io.bind_ortvalue_output("final", s_inplace)
            io.bind_ortvalue_output("update", upd_val)
            sess.run_with_iobinding(io)
            res = [out_val.numpy().copy(), s_inplace.numpy().copy(), upd_val.numpy().copy()]
            del kept_refs
            return res

        # Step 1 captures every token; its compact transitions are the pending updates of step 2.
        _, _, update1 = run(plain, s0, x1, lengths1, lengths1)

        # Reference: commit each row's kept prefix explicitly, then run step 2 from that state.
        offsets = _cu_seqlens(lengths1)
        s_kept = s0.copy()
        for r in range(batch):
            if kept[r] > 0:
                row_tokens = {n: v[offsets[r] : offsets[r] + kept[r]] for n, v in x1.items()}
                _, s_row, _ = run(plain, s0[r : r + 1], row_tokens, [kept[r]], [0])
                s_kept[r] = s_row[0]
        out_ref, final_ref, update_ref = run(plain, s_kept, x2, lengths2, capture2, active2)

        out, final, update = run(
            deferred,
            s0,
            x2,
            lengths2,
            capture2,
            active2,
            alias=alias_state,
            pending=update1,
            pending_count=np.asarray(kept, np.int32),
        )
        np.testing.assert_allclose(out.astype(np.float32), out_ref.astype(np.float32), rtol=2e-2, atol=2e-2)
        for r in range(batch):
            deferred_row = active2 != 0 and max(0, min(capture2[r], geo.capacity)) == lengths2[r]
            want = s_kept[r] if deferred_row else final_ref[r]
            np.testing.assert_allclose(final[r], want, rtol=1e-3, atol=1e-3, err_msg=f"final_state row {r}")
        if active2:
            # Only the captured prefix of each section (decay, key, delta) is specified.
            decay_w = geo.hv * geo.dk if geo.per_key_decay else geo.hv
            sections = ((0, decay_w), (geo.capacity * decay_w, geo.hk * geo.dk))
            sections += ((geo.capacity * (decay_w + geo.hk * geo.dk), geo.hv * geo.dv),)
            for r in range(batch):
                n = max(0, min(capture2[r], geo.capacity, lengths2[r]))
                for offset, width in sections:
                    np.testing.assert_allclose(
                        update[r, offset : offset + n * width],
                        update_ref[r, offset : offset + n * width],
                        rtol=1e-3,
                        atol=1e-3,
                        err_msg=f"state_update row {r}",
                    )

    def test_gdn_verify_window(self):
        geo = _Gdn(hk=2, hv=4, dk=128, dv=128, capacity=4)
        for providers in _providers():
            for kept in ([0, 0], [1, 3], [2, 0], [3, 2]):
                with self.subTest(providers=providers[0], kept=kept):
                    # Row 0 captures every token (deferred); row 1 captures only a prefix.
                    self._gdn_case(providers, geo, [3, 3], [3, 3], kept, [3, 1])
            with self.subTest(providers=providers[0], case="capture exceeds seq_len"):
                # capacity=4, capture_count=4, seq_len=3: clamp(4, 0, 4) != 3, so final_state must commit tokens.
                self._gdn_case(providers, geo, [3, 3], [3, 3], [2, 1], [4, 3])
            with self.subTest(providers=providers[0], case="capture inactive"):
                self._gdn_case(providers, geo, [3, 3], [3, 3], [2, 1], [3, 3], active2=0)

    def test_gdn_chunked_128_handoff_and_per_key_decay(self):
        """Exercise fold-and-relaunch chunked 128x128 engines (scalar + per-key decay) with pending updates."""
        for per_key_decay in (False, True):
            geo = _Gdn(hk=2, hv=4, dk=128, dv=128, capacity=4, per_key_decay=per_key_decay)
            for providers in _providers():
                with self.subTest(providers=providers[0], per_key_decay=per_key_decay, case="mixed_and_tail"):
                    self._gdn_case(providers, geo, [4, 3, 2], [72, 3, 96], [3, 2, 1], [0, 3, 2])
                with self.subTest(providers=providers[0], per_key_decay=per_key_decay, case="aliased_state"):
                    self._gdn_case(providers, geo, [4, 3, 2], [72, 3, 96], [4, 1, 2], [4, 3, 0], alias_state=True)
                with self.subTest(providers=providers[0], per_key_decay=per_key_decay, case="capture_inactive"):
                    self._gdn_case(providers, geo, [4, 2], [80, 68], [2, 1], [4, 4], active2=0, alias_state=True)

    def test_gdn_without_state_update_output_commits(self):
        """Without the state_update output nothing is deferred: final_state commits the tokens of every row."""
        for geo in (
            _Gdn(hk=2, hv=4, dk=128, dv=128, capacity=4),
            _Gdn(hk=16, hv=48, dk=128, dv=128, capacity=3, packed=True),
        ):
            for providers in _providers():
                with self.subTest(providers=providers[0], packed=geo.packed):
                    rng = np.random.default_rng(23)
                    lengths = [3] if geo.packed else [3, 2]
                    batch = len(lengths)
                    plain = _session(geo.model(False), providers)
                    no_update = _session(geo.model(True, with_update=False), providers)
                    s0 = (0.1 * rng.standard_normal((batch, geo.hv, geo.dv, geo.dk))).astype(np.float32)
                    params = {
                        "a_log": rng.uniform(-1.0, 0.5, geo.hv).astype(np.float32),
                        "dt_bias": rng.uniform(-0.5, 0.5, geo.hv).astype(np.float32),
                    }
                    x1, x2 = geo.tokens(rng, sum(lengths)), geo.tokens(rng, sum(lengths))

                    def feeds(tokens, s, capture, params=params, geo=geo, lengths=lengths, **extra):
                        f = dict(tokens, **params, s0=s, capture=np.asarray(capture, np.int32))
                        f["active"] = np.asarray([1], np.int32)
                        if not geo.packed:
                            f["cu"] = _cu_seqlens(lengths)
                        return dict(f, **extra)

                    # Pending transitions are every token of step 1; each step-2 row captures all its tokens, which
                    # would defer it if state_update were produced.
                    _, s1, update1 = plain.run(None, feeds(x1, s0, lengths))
                    out_ref, final_ref, _ = plain.run(None, feeds(x2, s1, lengths))
                    out, final = no_update.run(
                        None,
                        feeds(x2, s0, lengths, pending=update1, pending_count=np.asarray(lengths, np.int32)),
                    )
                    np.testing.assert_allclose(out.astype(np.float32), out_ref.astype(np.float32), rtol=2e-2, atol=2e-2)
                    np.testing.assert_allclose(final, final_ref, rtol=1e-3, atol=1e-3)

    def test_gdn_small_heads_and_prefill(self):
        geo = _Gdn(hk=2, hv=2, dk=32, dv=64, capacity=3)
        for providers in _providers():
            with self.subTest(providers=providers[0], case="short"):
                self._gdn_case(providers, geo, [2, 3], [2, 3], [2, 1], [2, 3])
            with self.subTest(providers=providers[0], case="prefill"):
                # A long step runs the chunked engine after the pending updates were folded in.
                self._gdn_case(providers, geo, [3, 2], [70, 90], [3, 1], [0, 3])

    def test_gdn_qwen_packed_window(self):
        geo = _Gdn(hk=16, hv=48, dk=128, dv=128, capacity=3, packed=True)
        for providers in _providers():
            for kept in ([0], [1], [3]):
                for capture2 in ([3], [1]):
                    with self.subTest(providers=providers[0], kept=kept, capture=capture2):
                        self._gdn_case(providers, geo, [3], [3], kept, capture2)

    def test_gdn_windowed_long_rows_match_cpu(self):
        """Rows averaging at least 64 tokens with 128-wide keys and 64-wide values take the CUDA windowed recurrent
        engine (three rows per window). It must match the CPU kernel for ragged rows, including a short row and rows
        that end inside a window, captures, a deferred row, and pending updates folded into the initial state."""
        if not _has_cuda():
            self.skipTest("CUDA is not available")
        geo = _Gdn(hk=2, hv=4, dk=128, dv=64, capacity=4)
        lengths1, lengths2 = [4, 3, 2, 4], [161, 3, 96, 70]
        kept, capture2 = [3, 0, 2, 4], [4, 3, 0, 2]
        rng = np.random.default_rng(31)
        batch = len(lengths2)
        params = {
            "a_log": rng.uniform(-1.0, 0.5, geo.hv).astype(np.float32),
            "dt_bias": rng.uniform(-0.5, 0.5, geo.hv).astype(np.float32),
        }
        s0 = (0.1 * rng.standard_normal((batch, geo.hv, geo.dv, geo.dk))).astype(np.float32)
        x1, x2 = geo.tokens(rng, sum(lengths1)), geo.tokens(rng, sum(lengths2))

        def feeds(tokens, lengths, capture, **extra):
            return dict(
                tokens,
                **params,
                cu=_cu_seqlens(lengths),
                s0=s0,
                capture=np.asarray(capture, np.int32),
                active=np.asarray([1], np.int32),
                **extra,
            )

        cpu = ["CPUExecutionProvider"]
        _, _, update1 = _session(geo.model(False), cpu).run(None, feeds(x1, lengths1, lengths1))
        deferred_feeds = feeds(x2, lengths2, capture2, pending=update1, pending_count=np.asarray(kept, np.int32))
        cases = (
            ("plain", geo.model(False), feeds(x2, lengths2, capture2)),
            ("deferred", geo.model(True), deferred_feeds),
        )
        decay_w = geo.hv
        sections = (
            (0, decay_w),
            (geo.capacity * decay_w, geo.hk * geo.dk),
            (geo.capacity * (decay_w + geo.hk * geo.dk), geo.hv * geo.dv),
        )
        for name, model, case_feeds in cases:
            with self.subTest(case=name):
                out_ref, final_ref, update_ref = _session(model, cpu).run(None, case_feeds)
                out, final, update = _session(model, ["CUDAExecutionProvider"]).run(None, case_feeds)
                np.testing.assert_allclose(out.astype(np.float32), out_ref.astype(np.float32), rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(final, final_ref, rtol=1e-3, atol=1e-3)
                for r in range(batch):
                    n = max(0, min(capture2[r], geo.capacity, lengths2[r]))
                    for offset, width in sections:
                        np.testing.assert_allclose(
                            update[r, offset : offset + n * width],
                            update_ref[r, offset : offset + n * width],
                            rtol=1e-3,
                            atol=1e-3,
                            err_msg=f"state_update row {r}",
                        )
        with self.subTest(case="aliased_state"):
            self._gdn_case(["CUDAExecutionProvider"], geo, lengths1, lengths2, kept, capture2, alias_state=True)

    def _conv_model(self, channels, kernel_size, capacity, pending, tree=False):
        f16, i32 = TensorProto.FLOAT16, TensorProto.INT32
        pad = kernel_size - 1
        inputs = [
            _vi("x", f16, ["T", channels]),
            _vi("w", f16, [channels, 1, kernel_size]),
            _vi("cu", i32, ["B1"]),
            _vi("bias", f16, [channels]),
            _vi("s0", f16, ["B", channels, pad]),
            _vi("capture", i32, ["B"]),
        ]
        names = [i.name for i in inputs]
        if pending:
            inputs += [_vi("pending", f16, ["B", capacity, channels]), _vi("pending_count", i32, ["B"])]
            names += ["", "", "", "", "", "pending", "pending_count"]
        if tree:
            inputs.append(_vi("tree", i32, ["T"]))
            names += ([] if pending else ["", "", "", "", "", "", ""]) + ["tree"]
        node = helper.make_node(
            "VarlenCausalConvWithState",
            names,
            ["y", "final", "update"],
            domain="com.microsoft",
            activation="silu",
            state_update_capacity=capacity,
        )
        outputs = [
            _vi("y", f16, ["T", channels]),
            _vi("final", f16, ["B", channels, pad]),
            _vi("update", f16, ["B", capacity, channels]),
        ]
        graph = helper.make_graph([node], "conv", inputs, outputs)
        return helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
        )

    def _conv_case(self, providers, channels, lengths1, lengths2, kept, capture2):
        rng = np.random.default_rng(11)
        kernel_size, capacity, batch = 4, 4, len(lengths1)
        plain = _session(self._conv_model(channels, kernel_size, capacity, False), providers)
        deferred = _session(self._conv_model(channels, kernel_size, capacity, True), providers)
        w = rng.standard_normal((channels, 1, kernel_size)).astype(np.float16)
        bias = rng.standard_normal(channels).astype(np.float16)
        s0 = rng.standard_normal((batch, channels, kernel_size - 1)).astype(np.float16)
        x1 = rng.standard_normal((sum(lengths1), channels)).astype(np.float16)
        x2 = rng.standard_normal((sum(lengths2), channels)).astype(np.float16)

        def run(sess, s, x, lengths, capture, **extra):
            return sess.run(
                None,
                dict(
                    x=x, w=w, bias=bias, s0=s, cu=_cu_seqlens(lengths), capture=np.asarray(capture, np.int32), **extra
                ),
            )

        _, _, update1 = run(plain, s0, x1, lengths1, lengths1)
        # The committed window after keeping k tokens is the last pad samples of [state, kept tokens].
        offsets = _cu_seqlens(lengths1)
        s_kept = np.empty_like(s0)
        for r in range(batch):
            window = np.concatenate([s0[r], x1[offsets[r] : offsets[r] + kept[r]].T], axis=1)
            s_kept[r] = window[:, window.shape[1] - (kernel_size - 1) :]
        y_ref, final_ref, update_ref = run(plain, s_kept, x2, lengths2, capture2)
        y, final, update = run(
            deferred, s0, x2, lengths2, capture2, pending=update1, pending_count=np.asarray(kept, np.int32)
        )
        np.testing.assert_allclose(y.astype(np.float32), y_ref.astype(np.float32), rtol=1e-3, atol=1e-3)
        np.testing.assert_array_equal(update, update_ref)
        for r in range(batch):
            deferred_row = min(capture2[r], capacity) == lengths2[r]
            np.testing.assert_array_equal(final[r], s_kept[r] if deferred_row else final_ref[r], err_msg=f"row {r}")

    def test_conv(self):
        for providers in _providers():
            for kept in ([0, 0], [1, 3], [3, 2], [4, 1]):
                with self.subTest(providers=providers[0], kept=kept):
                    self._conv_case(providers, 300, [4, 3], [3, 3], kept, [3, 1])
            with self.subTest(providers=providers[0], case="single token"):
                # One token per row takes the decode route without pending updates.
                self._conv_case(providers, 300, [2, 2], [1, 1], [2, 1], [1, 0])
            with self.subTest(providers=providers[0], case="prefill"):
                self._conv_case(providers, 300, [3, 2], [60, 70], [3, 1], [0, 4])

    def test_conv_empty_rows_apply_pending_updates(self):
        """An empty request still shifts in its pending values and writes final_state, matching CPU."""
        for providers in _providers():
            with self.subTest(providers=providers[0], case="general"):
                self._conv_case(providers, 300, [3, 2], [0, 5], [2, 1], [0, 2])
            with self.subTest(providers=providers[0], case="prefix and body"):
                self._conv_case(providers, 300, [3, 2], [60, 0], [3, 1], [4, 0])

    def test_conv_uneven_rows_with_one_token_per_row_on_average(self):
        """total_tokens == batch_size does not mean one token per row; the decode shortcut must not skip rows."""
        if not _has_cuda():
            self.skipTest("CUDAExecutionProvider is required")
        rng = np.random.default_rng(13)
        channels, kernel_size, capacity = 96, 4, 4
        model = self._conv_model(channels, kernel_size, capacity, False)
        cpu = _session(model, ["CPUExecutionProvider"])
        cuda = _session(model, ["CUDAExecutionProvider"])
        for lengths in ([0, 2], [2, 0], [0, 3, 0], [1, 1, 1]):
            with self.subTest(lengths=lengths):
                batch = len(lengths)
                feeds = {
                    "x": rng.standard_normal((sum(lengths), channels)).astype(np.float16),
                    "w": rng.standard_normal((channels, 1, kernel_size)).astype(np.float16),
                    "cu": _cu_seqlens(lengths),
                    "bias": rng.standard_normal(channels).astype(np.float16),
                    "s0": rng.standard_normal((batch, channels, kernel_size - 1)).astype(np.float16),
                    "capture": np.asarray(lengths, np.int32),
                }
                for want, got in zip(cpu.run(None, feeds), cuda.run(None, feeds), strict=True):
                    np.testing.assert_allclose(got.astype(np.float32), want.astype(np.float32), rtol=1e-3, atol=1e-3)

    def test_conv_tree_branch_handoff_next_to_empty_row(self):
        """Accept a non-prefix tree branch and hand it to the next call as pending values, beside an empty row."""
        rng = np.random.default_rng(17)
        channels, kernel_size, capacity = 64, 4, 4
        pad = kernel_size - 1
        w = rng.standard_normal((channels, 1, kernel_size)).astype(np.float16)
        bias = rng.standard_normal(channels).astype(np.float16)
        s0 = rng.standard_normal((2, channels, pad)).astype(np.float16)
        # Step 1: row 0 is a tree (tokens 1 and 2 are siblings, 3 follows 2); row 1 is linear.
        lengths1 = [4, 3]
        x1 = rng.standard_normal((sum(lengths1), channels)).astype(np.float16)
        tree1 = np.array([-1, 0, 0, 2, -2, -2, -2], dtype=np.int32)
        accepted = [[0, 2, 3], [0, 1]]  # row 0 keeps the branch 0 -> 2 -> 3, skipping token 1
        # Step 2: row 0 has no new tokens, row 1 continues.
        lengths2 = [0, 5]
        x2 = rng.standard_normal((sum(lengths2), channels)).astype(np.float16)
        offsets1 = _cu_seqlens(lengths1)
        s_kept = np.empty_like(s0)
        for r in range(2):
            kept_tokens = x1[offsets1[r] + np.asarray(accepted[r])].T
            s_kept[r] = np.concatenate([s0[r], kept_tokens], axis=1)[:, -pad:]
        for providers in _providers():
            with self.subTest(providers=providers[0]):
                tree = _session(self._conv_model(channels, kernel_size, capacity, False, tree=True), providers)
                plain = _session(self._conv_model(channels, kernel_size, capacity, False), providers)
                deferred = _session(self._conv_model(channels, kernel_size, capacity, True), providers)
                _, _, update1 = tree.run(
                    None,
                    {
                        "x": x1,
                        "w": w,
                        "cu": _cu_seqlens(lengths1),
                        "bias": bias,
                        "s0": s0,
                        "capture": np.asarray(lengths1, np.int32),
                        "tree": tree1,
                    },
                )
                # The caller compacts the accepted branch into the leading pending slots.
                pending = np.zeros_like(update1)
                for r in range(2):
                    pending[r, : len(accepted[r])] = update1[r, accepted[r]]
                common = {"x": x2, "w": w, "cu": _cu_seqlens(lengths2), "bias": bias}
                y_ref, final_ref, _ = plain.run(None, {**common, "s0": s_kept, "capture": np.zeros(2, np.int32)})
                y, final, _ = deferred.run(
                    None,
                    {
                        **common,
                        "s0": s0,
                        "capture": np.zeros(2, np.int32),
                        "pending": pending,
                        "pending_count": np.asarray([len(a) for a in accepted], np.int32),
                    },
                )
                np.testing.assert_allclose(y.astype(np.float32), y_ref.astype(np.float32), rtol=1e-3, atol=1e-3)
                np.testing.assert_array_equal(final[0], s_kept[0])
                np.testing.assert_array_equal(final, final_ref)


if __name__ == "__main__":
    unittest.main()
