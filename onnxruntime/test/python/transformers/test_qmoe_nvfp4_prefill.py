# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""NVFP4 QMoE on CUDA with a Qwen4 expert geometry: decode windows and prompts against a NumPy reference, and the shared
expert inputs against the MatMulNBits and GatedAdd they replace. Needs no PyTorch."""

import concurrent.futures
import contextlib
import functools
import os
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np
from onnx import TensorProto, helper
from test_gated_delta_net_mixer import _copy_to_cuda_value, _cuda_value, _cuda_value_to_numpy, _has_cuda, _round_bf16
from test_gguf_packed_ops import _cuda_compute_capability

import onnxruntime

_TOP_K = 8
_FP4_VALUES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_BF16 = TensorProto.BFLOAT16
# The shared expert inputs, and the prepacked MatMulNBits they are compared with, run on the fpA_intB kernels.
_needs_shared_expert = unittest.skipUnless(
    "fpa-intb-gemm=" in onnxruntime.get_build_info(), "the build has no fpA_intB kernels for the shared expert"
)


def _bf16_tensor(name, value):
    bits = (_round_bf16(value).view(np.uint32) >> 16).astype(np.uint16)
    return helper.make_tensor(name, _BF16, value.shape, bits.tobytes(), raw=True)


@contextlib.contextmanager
def _qmoe_debug_output():
    """Sessions created in this context report the kernels they run. Yields a list that gets the printed lines at the end."""
    lines = []
    sys.stdout.flush()
    stdout = os.dup(1)
    debug = unittest.mock.patch.dict(os.environ, {"ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO": "1"})
    with debug, tempfile.TemporaryFile() as file:
        os.dup2(file.fileno(), 1)
        try:
            yield lines
        finally:
            sys.stdout.flush()
            os.dup2(stdout, 1)
            os.close(stdout)
        file.seek(0)
        lines += file.read().decode(errors="replace").splitlines()


def _shared_expert_routes(lines):
    """How the reported runs computed the shared expert: "fused" with the routed experts, or "separate"."""
    return [line.partition("=")[2] for line in lines if line.startswith("QMoE SharedExpert=")]


def _expected_routes(lines, row_counts):
    """The routes that the device and the build must take. The fused kernel needs SM 9.0 and a build with code for it, and
    takes up to 8 rows. It follows a decode kernel for FC2, which only SM 9.0 uses for a single row by default."""
    images = {line.split()[2] for line in lines if line.startswith("QMoE NVFP4 DecodeImageAvailable=")}
    assert len(images) == 1, lines
    capability = _cuda_compute_capability()
    available = images == {"DecodeImageAvailable=1"} and capability >= (9, 0)
    fewest = 1 if capability == (9, 0) else 2
    return ["fused" if available and fewest <= rows <= 8 else "separate" for rows in row_counts]


def _reproducible_row_counts():
    """Row counts for which two sessions give the same bits, because the routed experts run the decode kernels. Others,
    which need not round the same way, take over from 11 rows before SM 8.9 and from 64 rows on SM 12.x."""
    return [1, 5, 8, 20, 40] if _cuda_compute_capability() >= (8, 9) else [1, 5, 8, 10]


def _run_bf16(session, feeds, output_offset):
    """The bits of the BF16 output of a run that writes it `output_offset` bytes behind an aligned address."""
    shape = feeds["x_f32"].shape
    padded = np.zeros(feeds["x_f32"].size + output_offset // 2, np.uint16)
    buffer = _cuda_value(padded)
    binding = session.io_binding()
    for name, value in feeds.items():
        binding.bind_cpu_input(name, value)
    binding.bind_output("y", "cuda", 0, _BF16, shape, buffer.data_ptr() + output_offset)
    session.run_with_iobinding(binding)
    return _cuda_value_to_numpy(buffer, padded)[output_offset // 2 :].reshape(shape)


class _Projection:
    """Random NVFP4 weights [E, N, K] with power-of-two block scales, which E4M3 holds exactly. The global scales are small,
    as in checkpoints: SM 8.9 and 9.0 have a decode kernel that needs this and lets the next kernel overlap it."""

    def __init__(self, rng, experts, n, k):
        codes = rng.integers(0, 16, (experts, n, k), dtype=np.uint8)
        exponents = rng.integers(11, 14, (experts, n, k // 16), dtype=np.uint8)
        columns = codes.transpose(0, 2, 1)
        self.packed = (columns[..., 1::2] << 4) | columns[..., 0::2]
        self.prepacked = ((codes[..., 1::2] << 4) | codes[..., 0::2]).reshape(self.packed.shape)
        self.block_scales = exponents << 3
        self.global_scale = rng.uniform(0.5, 2.0, experts).astype(np.float32) / np.float32(256 * np.sqrt(k))
        self.codes = codes
        self.scales = np.exp2(exponents.astype(np.float32) - 7) * self.global_scale[:, None, None]

    @functools.cached_property
    def dense(self):
        return _FP4_VALUES[self.codes] * np.repeat(self.scales, 16, axis=-1)


class _Model:
    def __init__(self, hidden, inter, experts):
        rng = np.random.default_rng(0)
        self.hidden, self.inter, self.experts = hidden, inter, experts
        self.fc1 = _Projection(rng, experts, 2 * inter, hidden)
        self.fc2 = _Projection(rng, experts, hidden, inter)
        self.shared_weight = rng.integers(0, 256, (hidden, inter // 32, 32), dtype=np.uint8)
        self.shared_scales = (rng.uniform(0.5, 1.5, (hidden, inter // 32)) * 2e-4).astype(np.float32)
        self.gate_weight = (rng.standard_normal((hidden, 1)) * 0.02).astype(np.float32)

    def session(
        self,
        shared=None,
        bf16_output=False,
        leading=("rows",),
        flat_scales=False,
        empty_slots=False,
        prepacking=True,
        cuda_graph=False,
        supplied_weight=None,
    ):
        """shared: None, "fused" (the QMoE inputs) or "separate" (the nodes they replace). leading: the dimensions of x in
        front of the hidden size. empty_slots: name the inputs of the shared expert, but leave them out. supplied_weight: an
        OrtValue that replaces the weight of the shared expert, which is 0 in the model then.

        The models with a shared expert have prepacked weights, which the decode kernel that adds it needs."""
        inputs = ["x", "router", "fc1", "fc1_scales", "", "fc2", "fc2_scales", *[""] * 8, "fc1_global", "fc2_global"]
        attributes = {"weights_prepacked": 1} if shared is not None else {}
        if shared == "fused":
            inputs += ["", "", "", "", "shared", "shared_weight", "shared_scales", "gate_weight"]
            attributes |= {
                "shared_expert_weight_bits": 8,
                "shared_expert_block_size": 32,
                "shared_expert_weight_prepacked": 1,
            }
        elif empty_slots:
            inputs += [""] * 8
        nodes = [
            helper.make_node("Cast", ["x_f32"], ["x"], to=_BF16),
            helper.make_node("Cast", ["router_f32"], ["router"], to=_BF16),
            helper.make_node(
                "QMoE",
                inputs,
                ["routed" if shared == "separate" else "y"],
                domain="com.microsoft",
                k=_TOP_K,
                normalize_routing_weights=1,
                activation_type="swiglu",
                swiglu_fusion=1,
                activation_alpha=1.0,
                activation_beta=0.0,
                expert_weight_bits=4,
                quant_type="nvfp4",
                block_size=16,
                **attributes,
            ),
            helper.make_node("Cast", ["y"], ["y_f32"], to=TensorProto.FLOAT),
        ]
        initializers = [
            helper.make_tensor("fc1_global", TensorProto.FLOAT, [self.experts], self.fc1.global_scale),
            helper.make_tensor("fc2_global", TensorProto.FLOAT, [self.experts], self.fc2.global_scale),
        ]
        for name, projection in (("fc1", self.fc1), ("fc2", self.fc2)):
            for suffix, value, dtype in (
                ("", projection.packed if shared is None else projection.prepacked, TensorProto.UINT8),
                ("_scales", projection.block_scales, TensorProto.FLOAT8E4M3FN),
            ):
                raw = np.ascontiguousarray(value).tobytes()
                initializers.append(helper.make_tensor(name + suffix, dtype, value.shape, raw, raw=True))
        graph_inputs = [
            helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [*leading, self.hidden]),
            helper.make_tensor_value_info("router_f32", TensorProto.FLOAT, ["rows", self.experts]),
        ]
        if shared is not None:
            shared_leading = [f"shared_{name}" for name in leading]
            graph_inputs.append(
                helper.make_tensor_value_info("shared_f32", TensorProto.FLOAT, [*shared_leading, self.inter])
            )
            nodes.insert(0, helper.make_node("Cast", ["shared_f32"], ["shared"], to=_BF16))
            weight = self.shared_weight if supplied_weight is None else np.zeros_like(self.shared_weight)
            initializers += [
                helper.make_tensor("shared_weight", TensorProto.UINT8, weight.shape, weight.tobytes(), raw=True),
                _bf16_tensor("shared_scales", self.shared_scales.reshape(-1) if flat_scales else self.shared_scales),
                _bf16_tensor("gate_weight", self.gate_weight),
            ]
        if shared == "separate":
            nodes[-1:-1] = [
                helper.make_node(
                    "MatMulNBits",
                    ["shared", "shared_weight", "shared_scales"],
                    ["shared_output"],
                    domain="com.microsoft",
                    K=self.inter,
                    N=self.hidden,
                    bits=8,
                    block_size=32,
                    weight_prepacked=1,
                ),
                helper.make_node(
                    "GatedAdd", ["routed", "shared_output", "x", "gate_weight"], ["y"], domain="com.microsoft"
                ),
            ]
        if bf16_output:
            nodes.pop()
        name, elem_type = ("y", _BF16) if bf16_output else ("y_f32", TensorProto.FLOAT)
        graph = helper.make_graph(
            nodes,
            "qmoe_nvfp4",
            graph_inputs,
            [helper.make_tensor_value_info(name, elem_type, [*leading, self.hidden])],
            initializers,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        options = onnxruntime.SessionOptions()
        options.add_session_config_entry("session.disable_prepacking", "0" if prepacking else "1")
        if supplied_weight is not None:
            options.add_initializer("shared_weight", supplied_weight)
        provider = ("CUDAExecutionProvider", {"enable_cuda_graph": "1" if cuda_graph else "0"})
        return onnxruntime.InferenceSession(model.SerializeToString(), options, providers=[provider])

    def unaligned_weight(self, session, offset):
        """The weight of the shared expert, `offset` bytes behind an aligned CUDA address, and the buffer that owns it."""
        buffer = _cuda_value(np.concatenate([np.zeros(offset, np.uint8), self.shared_weight.reshape(-1)]))
        binding = session.io_binding()  # only to wrap the pointer in an OrtValue
        binding.bind_output("y", "cuda", 0, TensorProto.UINT8, self.shared_weight.shape, buffer.data_ptr() + offset)
        return binding.get_outputs()[0], buffer

    def feeds(self, rows, shared=False):
        rng = np.random.default_rng(rows)
        feeds = {
            "x_f32": _round_bf16(rng.standard_normal((rows, self.hidden)).astype(np.float32)),
            "router_f32": _round_bf16((rng.standard_normal((rows, self.experts)) * 2).astype(np.float32)),
        }
        if shared:
            feeds["shared_f32"] = _round_bf16(rng.standard_normal((rows, self.inter)).astype(np.float32))
        return feeds

    def reference(self, x, router):
        output = np.zeros_like(x)
        for row in range(x.shape[0]):
            chosen = np.argsort(-router[row], kind="stable")[:_TOP_K]
            weights = np.exp(router[row] - router[row].max())
            weights = weights[chosen] / weights[chosen].sum()
            for expert, weight in zip(chosen, weights, strict=True):
                h = self.fc1.dense[expert] @ x[row]
                gate, value = h[0::2], h[1::2]
                output[row] += weight * (self.fc2.dense[expert] @ (gate / (1 + np.exp(-gate)) * value))
        return output


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
@unittest.skipUnless("fp4-qmoe=" in onnxruntime.get_build_info(), "the build has no FP4 kernels for QMoE")
class TestQMoENvfp4Prefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # As GenAI runs these models: no timing of candidate GEMMs, whose choice would also change the rounding.
        cls.environment = unittest.mock.patch.dict(os.environ, {"ORT_FORCE_DETERMINISTIC_MOE": "1"})
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        # The decode kernel that adds the shared expert follows a routing kernel for 256 experts.
        cls.shared_model = _Model(hidden=512, inter=512, experts=256)

    def test_rows_match_reference(self):
        # 5 rows run the decode kernels, 64 rows and more the grouped products with NVFP4 activations, whose rounding error
        # reaches a fifth of a row for these random weights. A row that goes to the wrong expert or gets the scaling factors
        # of another row is off by about its own norm.
        model = _Model(hidden=2048, inter=512, experts=16)
        session = model.session()
        for rows in (5, 64, 301):
            with self.subTest(rows=rows):
                feeds = model.feeds(rows)
                got = session.run(None, feeds)[0]
                want = model.reference(feeds["x_f32"], feeds["router_f32"])
                error = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
                self.assertLess(error.max(), 0.03 if rows < 64 else 0.3)

    @_needs_shared_expert
    def test_shared_expert_matches_separate_nodes(self):
        prompts = {rows: self.shared_model.feeds(rows, shared=True) for rows in (1, 5, 8, 20, 100)}

        def outputs(shared):
            # One session at a time: each can take more than 1 GB for dequantized weights.
            session = self.shared_model.session(shared)
            names = [value.name for value in session.get_inputs()]
            return {rows: session.run(None, {k: feeds[k] for k in names})[0] for rows, feeds in prompts.items()}

        with _qmoe_debug_output() as lines:
            fused = outputs("fused")
        self.assertEqual(_shared_expert_routes(lines), _expected_routes(lines, prompts), lines)
        separate, experts_only = outputs("separate"), outputs(None)
        for rows, want in separate.items():
            with self.subTest(rows=rows):
                self.assertGreater(np.linalg.norm(want - experts_only[rows]), 0.05 * np.linalg.norm(want))
                # Below SM 9.0 the decode kernel of MatMulNBits sums in 16 bits, which the shared expert inputs do not.
                np.testing.assert_allclose(fused[rows], want, rtol=0, atol=2.0**-6 * np.abs(want).max())

    @_needs_shared_expert
    def test_shared_expert_with_unaligned_output(self):
        # The decode kernel stores 16 bytes at a time; for another address the shared expert is added by other kernels,
        # which read the INT8 weights for up to 32 rows and multiply dequantized weights for more rows.
        prompts = {rows: self.shared_model.feeds(rows, shared=True) for rows in (1, 5, 20, 100)}
        separate = self.shared_model.session("separate")
        wants = {rows: separate.run(None, feeds)[0] for rows, feeds in prompts.items()}
        del separate
        with _qmoe_debug_output() as lines:
            session = self.shared_model.session("fused", bf16_output=True)
            for rows, feeds in prompts.items():
                with self.subTest(rows=rows):
                    want = wants[rows]
                    got = (_run_bf16(session, feeds, 8).astype(np.uint32) << 16).view(np.float32)
                    np.testing.assert_allclose(got, want, rtol=0, atol=2.0**-7 * np.abs(want).max())
        self.assertEqual(_shared_expert_routes(lines), ["separate"] * len(prompts), lines)

    @_needs_shared_expert
    def test_shared_expert_with_unaligned_weight(self):
        # The caller can supply the weight as a CUDA buffer, which starts at any byte. It must run the same kernels and give
        # the same bits as an aligned one, also if the output is not aligned either.
        prompts = {rows: self.shared_model.feeds(rows, shared=True) for rows in _reproducible_row_counts()}
        aligned = self.shared_model.session("fused", bf16_output=True)
        wants = {offset: {rows: _run_bf16(aligned, prompts[rows], offset) for rows in prompts} for offset in (0, 8)}
        for weight_offset in (1, 8):
            weight, _buffer = self.shared_model.unaligned_weight(aligned, weight_offset)
            for output_offset, want in wants.items():
                with self.subTest(weight_offset=weight_offset, output_offset=output_offset):
                    with _qmoe_debug_output() as lines:
                        session = self.shared_model.session("fused", bf16_output=True, supplied_weight=weight)
                        got = {rows: _run_bf16(session, prompts[rows], output_offset) for rows in prompts}
                    for rows in prompts:
                        np.testing.assert_array_equal(got[rows], want[rows], err_msg=f"{rows} rows")
                    routes = _expected_routes(lines, prompts) if output_offset == 0 else ["separate"] * len(prompts)
                    self.assertEqual(_shared_expert_routes(lines), routes, lines)

    @_needs_shared_expert
    def test_shared_expert_without_prepacking(self):
        prompts = {rows: self.shared_model.feeds(rows, shared=True) for rows in _reproducible_row_counts()}
        session = self.shared_model.session("fused")
        wants = {rows: session.run(None, feeds)[0] for rows, feeds in prompts.items()}
        del session
        with _qmoe_debug_output():
            session = self.shared_model.session("fused", prepacking=False)
            # No run may depend on something that another one, which can still be in progress, prepares.
            with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
                runs = [(rows, pool.submit(session.run, None, prompts[rows])) for rows in [*prompts] * 8]
        for rows, run in runs:
            np.testing.assert_array_equal(run.result()[0], wants[rows], err_msg=f"{rows} rows")
        with _qmoe_debug_output() as lines:
            for feeds in prompts.values():
                session.run(None, feeds)
        self.assertEqual(_shared_expert_routes(lines), _expected_routes(lines, prompts), lines)

    @_needs_shared_expert
    def test_shared_expert_in_cuda_graph(self):
        # On SM 9.0 the fused kernel overlaps the FC2 kernel for one row, but not the one for more rows.
        eager = self.shared_model.session("fused")
        for rows, prepacking in ((1, True), (5, False)):
            with self.subTest(rows=rows, prepacking=prepacking):
                feeds = self.shared_model.feeds(rows, shared=True)
                want = eager.run(None, feeds)[0]
                inputs = {name: _cuda_value(np.zeros_like(value)) for name, value in feeds.items()}
                output = _cuda_value(np.zeros_like(want))
                with _qmoe_debug_output() as lines:
                    session = self.shared_model.session("fused", prepacking=prepacking, cuda_graph=True)
                    binding = session.io_binding()
                    for name, value in inputs.items():
                        binding.bind_ortvalue_input(name, value)
                    binding.bind_ortvalue_output("y_f32", output)
                    session.run_with_iobinding(binding)
                self.assertEqual(set(_shared_expert_routes(lines)), set(_expected_routes(lines, [rows])), lines)
                for name, value in feeds.items():
                    _copy_to_cuda_value(inputs[name], value)
                with _qmoe_debug_output() as lines:
                    session.run_with_iobinding(binding)
                self.assertEqual(lines, [], "the second run did not replay the graph")
                np.testing.assert_array_equal(_cuda_value_to_numpy(output, want), want)

    @_needs_shared_expert
    def test_shared_expert_with_flat_scales(self):
        feeds = self.shared_model.feeds(5, shared=True)
        got = self.shared_model.session("fused", flat_scales=True).run(None, feeds)[0]
        np.testing.assert_array_equal(got, self.shared_model.session("fused").run(None, feeds)[0])

    def test_empty_slots_are_no_shared_expert(self):
        feeds = self.shared_model.feeds(5)
        got = self.shared_model.session(empty_slots=True).run(None, feeds)[0]
        np.testing.assert_array_equal(got, self.shared_model.session().run(None, feeds)[0])

    @_needs_shared_expert
    def test_shared_expert_rejects_other_activation_shapes(self):
        feeds = self.shared_model.feeds(6, shared=True)
        fewer_rows = {**feeds, "shared_f32": feeds["shared_f32"][:4]}
        with self.assertRaisesRegex(Exception, "shared_expert_activation"):
            self.shared_model.session("fused").run(None, fewer_rows)
        # The same number of rows in another shape would mix up the tokens.
        session = self.shared_model.session("fused", leading=("batch", "tokens"))
        hidden, inter = self.shared_model.hidden, self.shared_model.inter
        batched = {**feeds, "x_f32": feeds["x_f32"].reshape(2, 3, hidden)}
        want = self.shared_model.session("fused").run(None, feeds)[0]
        got = session.run(None, {**batched, "shared_f32": feeds["shared_f32"].reshape(2, 3, inter)})[0]
        np.testing.assert_array_equal(got.reshape(want.shape), want)
        with self.assertRaisesRegex(Exception, "shared_expert_activation"):
            session.run(None, {**batched, "shared_f32": feeds["shared_f32"].reshape(3, 2, inter)})


class _Int4Model:
    """Random INT4 block-wise (group 32) QMoE with shared expert inputs."""

    def __init__(self, hidden, inter, experts):
        rng = np.random.default_rng(1)
        self.hidden, self.inter, self.experts = hidden, inter, experts
        self.fc1_weight = rng.integers(0, 256, (experts, 2 * inter, hidden // 2), dtype=np.uint8)
        self.fc1_scales = (rng.uniform(0.5, 1.5, (experts, 2 * inter, hidden // 32)) * 1e-2).astype(np.float32)
        self.fc2_weight = rng.integers(0, 256, (experts, hidden, inter // 2), dtype=np.uint8)
        self.fc2_scales = (rng.uniform(0.5, 1.5, (experts, hidden, inter // 32)) * 1e-2).astype(np.float32)
        self.shared_weight = rng.integers(0, 256, (hidden, inter // 32, 32), dtype=np.uint8)
        self.shared_scales = (rng.uniform(0.5, 1.5, (hidden, inter // 32)) * 5e-4).astype(np.float32)
        self.gate_weight = (rng.standard_normal((hidden, 1)) * 0.02).astype(np.float32)

    def session(self, shared=None, bf16_output=False, cuda_graph=False):
        inputs = ["x", "router", "fc1", "fc1_scales", "", "fc2", "fc2_scales"]
        attributes = {
            "k": _TOP_K,
            "normalize_routing_weights": 1,
            "activation_type": "swiglu",
            "swiglu_fusion": 1,
            "activation_alpha": 1.0,
            "activation_beta": 0.0,
            "expert_weight_bits": 4,
            "quant_type": "int",
            "block_size": 32,
            "weights_prepacked": 0,
        }
        if shared == "fused":
            inputs += [""] * 14 + ["shared", "shared_weight", "shared_scales", "gate_weight"]
            attributes |= {
                "shared_expert_weight_bits": 8,
                "shared_expert_block_size": 32,
                "shared_expert_weight_prepacked": 1,
            }
        nodes = [
            helper.make_node("Cast", ["x_f32"], ["x"], to=_BF16),
            helper.make_node("Cast", ["router_f32"], ["router"], to=_BF16),
            helper.make_node(
                "QMoE",
                inputs,
                ["routed" if shared == "separate" else "y"],
                domain="com.microsoft",
                **attributes,
            ),
            helper.make_node("Cast", ["y"], ["y_f32"], to=TensorProto.FLOAT),
        ]
        initializers = [
            helper.make_tensor("fc1", TensorProto.UINT8, self.fc1_weight.shape, self.fc1_weight.tobytes(), raw=True),
            _bf16_tensor("fc1_scales", self.fc1_scales),
            helper.make_tensor("fc2", TensorProto.UINT8, self.fc2_weight.shape, self.fc2_weight.tobytes(), raw=True),
            _bf16_tensor("fc2_scales", self.fc2_scales),
        ]
        graph_inputs = [
            helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, ["rows", self.hidden]),
            helper.make_tensor_value_info("router_f32", TensorProto.FLOAT, ["rows", self.experts]),
        ]
        if shared is not None:
            graph_inputs.append(helper.make_tensor_value_info("shared_f32", TensorProto.FLOAT, ["rows", self.inter]))
            nodes.insert(0, helper.make_node("Cast", ["shared_f32"], ["shared"], to=_BF16))
            initializers += [
                helper.make_tensor(
                    "shared_weight", TensorProto.UINT8, self.shared_weight.shape, self.shared_weight.tobytes(), raw=True
                ),
                _bf16_tensor("shared_scales", self.shared_scales),
                _bf16_tensor("gate_weight", self.gate_weight),
            ]
        if shared == "separate":
            nodes[-1:-1] = [
                helper.make_node(
                    "MatMulNBits",
                    ["shared", "shared_weight", "shared_scales"],
                    ["shared_output"],
                    domain="com.microsoft",
                    K=self.inter,
                    N=self.hidden,
                    bits=8,
                    block_size=32,
                    weight_prepacked=1,
                ),
                helper.make_node(
                    "GatedAdd", ["routed", "shared_output", "x", "gate_weight"], ["y"], domain="com.microsoft"
                ),
            ]
        if bf16_output:
            nodes.pop()
        name, elem_type = ("y", _BF16) if bf16_output else ("y_f32", TensorProto.FLOAT)
        graph = helper.make_graph(
            nodes,
            "qmoe_int4_shared",
            graph_inputs,
            [helper.make_tensor_value_info(name, elem_type, ["rows", self.hidden])],
            initializers,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        provider = ("CUDAExecutionProvider", {"enable_cuda_graph": "1" if cuda_graph else "0"})
        return onnxruntime.InferenceSession(model.SerializeToString(), providers=[provider])

    def feeds(self, rows, shared=False):
        rng = np.random.default_rng(100 + rows)
        feeds = {
            "x_f32": _round_bf16(rng.standard_normal((rows, self.hidden)).astype(np.float32)),
            "router_f32": _round_bf16((rng.standard_normal((rows, self.experts)) * 2).astype(np.float32)),
        }
        if shared:
            feeds["shared_f32"] = _round_bf16(rng.standard_normal((rows, self.inter)).astype(np.float32))
        return feeds


def _qmoe_routes(lines):
    """The Route=... values reported by PrintQMoEKernelDebugInfo."""
    routes = []
    for line in lines:
        for token in line.split():
            if token.startswith("Route="):
                routes.append(token.partition("=")[2])
    return routes


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
@_needs_shared_expert
class TestQMoEInt4SharedExpert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = unittest.mock.patch.dict(os.environ, {"ORT_FORCE_DETERMINISTIC_MOE": "1"})
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        # 256 experts exercises LaunchFusedRouteMaps as well as MoeGemvTcInt4Kernel overlap and SharedExpertTailKernel.
        cls.model = _Int4Model(hidden=512, inter=512, experts=256)

    def test_decode_matches_separate_and_disabled(self):
        row_counts = [1, 2, 4, 5, 8]
        prompts = {rows: self.model.feeds(rows, shared=True) for rows in row_counts}

        def outputs(shared, env=None):
            with unittest.mock.patch.dict(os.environ, env or {}), _qmoe_debug_output() as lines:
                session = self.model.session(shared)
                names = [value.name for value in session.get_inputs()]
                result = {rows: session.run(None, {k: feeds[k] for k in names})[0] for rows, feeds in prompts.items()}
            return result, lines

        separate, _ = outputs("separate")
        experts_only, _ = outputs(None)
        disabled, disabled_lines = outputs("fused", {"ORT_QMOE_INT4_FUSED_DECODE": "0"})
        self.assertEqual(_shared_expert_routes(disabled_lines), ["separate"] * len(row_counts), disabled_lines)
        self.assertNotIn("packed_int_gemv", _qmoe_routes(disabled_lines), disabled_lines)

        fused_default, default_lines = outputs("fused", {"ORT_QMOE_INT4_FUSED_DECODE": "1"})
        fused_all, all_lines = outputs("fused", {"ORT_QMOE_INT4_FUSED_DECODE": "1", "ORT_MOE_GEMV_TC_MIN_ROWS": "8"})
        if _cuda_compute_capability() >= (9, 0):
            # Default moe_tc_min_rows=33 activates packed_int_gemv for rows * 8 >= 33 (rows 5 and 8).
            default_routes = _qmoe_routes(default_lines)
            self.assertEqual(
                [r == "packed_int_gemv" for r in default_routes],
                [rows * _TOP_K >= 33 for rows in row_counts],
                default_lines,
            )
            # With moe_tc_min_rows=8, all decode rows 1..8 enter packed_int_gemv.
            self.assertEqual(_qmoe_routes(all_lines), ["packed_int_gemv"] * len(row_counts), all_lines)
        else:
            self.assertEqual(_shared_expert_routes(default_lines), ["separate"] * len(row_counts), default_lines)
            self.assertEqual(_shared_expert_routes(all_lines), ["separate"] * len(row_counts), all_lines)

        for rows, want in separate.items():
            with self.subTest(rows=rows):
                self.assertGreater(np.linalg.norm(want - experts_only[rows]), 0.05 * np.linalg.norm(want))
                atol = 2.0**-6 * np.abs(want).max()
                np.testing.assert_allclose(disabled[rows], want, rtol=0, atol=atol)
                np.testing.assert_allclose(fused_default[rows], want, rtol=0, atol=atol)
                np.testing.assert_allclose(fused_all[rows], want, rtol=0, atol=atol)
                np.testing.assert_allclose(fused_default[rows], disabled[rows], rtol=0, atol=atol)
                np.testing.assert_allclose(fused_all[rows], disabled[rows], rtol=0, atol=atol)

    def test_unaligned_output_falls_back_to_separate(self):
        row_counts = [1, 5, 8]
        prompts = {rows: self.model.feeds(rows, shared=True) for rows in row_counts}
        separate = self.model.session("separate")
        wants = {rows: separate.run(None, feeds)[0] for rows, feeds in prompts.items()}
        del separate
        with _qmoe_debug_output() as lines:
            session = self.model.session("fused", bf16_output=True)
            for rows, feeds in prompts.items():
                with self.subTest(rows=rows):
                    want = wants[rows]
                    got = (_run_bf16(session, feeds, 8).astype(np.uint32) << 16).view(np.float32)
                    np.testing.assert_allclose(got, want, rtol=0, atol=2.0**-6 * np.abs(want).max())
        self.assertEqual(_shared_expert_routes(lines), ["separate"] * len(row_counts), lines)

    def test_cuda_graph_decode(self):
        feeds = self.model.feeds(5, shared=True)
        want = self.model.session("fused").run(None, feeds)[0]
        inputs = {name: _cuda_value(np.zeros_like(value)) for name, value in feeds.items()}
        output = _cuda_value(np.zeros_like(want))
        with _qmoe_debug_output() as lines:
            session = self.model.session("fused", cuda_graph=True)
            binding = session.io_binding()
            for name, value in inputs.items():
                binding.bind_ortvalue_input(name, value)
            binding.bind_ortvalue_output("y_f32", output)
            session.run_with_iobinding(binding)
        if _cuda_compute_capability() >= (9, 0):
            self.assertIn("packed_int_gemv", _qmoe_routes(lines), lines)
        for name, value in feeds.items():
            _copy_to_cuda_value(inputs[name], value)
        with _qmoe_debug_output() as lines:
            session.run_with_iobinding(binding)
        self.assertEqual(lines, [], "the second run did not replay the graph")
        np.testing.assert_array_equal(_cuda_value_to_numpy(output, want), want)


if __name__ == "__main__":
    unittest.main()
