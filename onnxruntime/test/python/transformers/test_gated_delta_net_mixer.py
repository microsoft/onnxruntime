# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""GatedDeltaNetMixer on CUDA against the CausalConvWithState + GatedDeltaNet + GatedRMSNorm composition it fuses.

The shapes the fused decode kernel does not serve run the composition's kernels, so they are bit-identical. The fused
kernel (at most 8 tokens, head sizes 128, 16-bit types) runs the recurrence of GatedDeltaNet's staged decode kernel,
which the composition runs for the Qwen3.8 geometry at batch 1, so that is bit-identical too. Other geometries run
GatedDeltaNet's warp kernel, which sums the rows of a state column in another order: there the recurrence results
match within rounding errors and everything else is bit-identical. A float64 NumPy reference checks the composition.
"""

import unittest

import numpy as np
from onnx import TensorProto, helper

import onnxruntime

_CUDA = "CUDAExecutionProvider"


def _has_cuda() -> bool:
    return _CUDA in onnxruntime.get_available_providers()


def _round_bf16(x: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


def _round(x: np.ndarray, elem_type: int) -> np.ndarray:
    if elem_type == TensorProto.BFLOAT16:
        return _round_bf16(x)
    if elem_type == TensorProto.FLOAT16:
        return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)
    return np.asarray(x, dtype=np.float32)


class _Geometry:
    def __init__(self, num_heads_qk, num_heads_v, head_size=128, kernel_size=4, state_length=4):
        self.hk = num_heads_qk
        self.hv = num_heads_v
        self.dk = head_size
        self.dv = head_size
        self.kernel_size = kernel_size
        self.state_length = state_length
        self.key_width = num_heads_qk * head_size
        self.value_width = num_heads_v * head_size
        self.conv_channels = 2 * self.key_width + self.value_width
        self.projected_width = self.conv_channels + self.value_width


# Float tensors of type T enter and leave the models as float32 through Cast nodes, so both models see the same
# values; the recurrent state and the gate parameters are float.
_T_INPUTS = (
    "projected",
    "gates",
    "qkv",
    "z",
    "decay",
    "beta",
    "conv_weight",
    "conv_bias",
    "past_conv_state",
    "norm_weight",
)
_T_OUTPUTS = ("output", "present_conv_state", "conv_state_update")
_GATE_INPUTS = ("gates", "decay", "beta")


def _is_t_input(name, float_gates):
    return name in _T_INPUTS and not (float_gates and name in _GATE_INPUTS)


def _bit_identical(geo, batch, seq_len, elem_type):
    """Whether the fused op and the composition run the same arithmetic (see the module docstring)."""
    fused = seq_len <= 8 and geo.dk == 128 and elem_type != TensorProto.FLOAT
    staged = geo.hk == 16 and geo.hv == 48 and batch == 1
    return not fused or staged


# Tolerances where the recurrence sums in another order: float results move by rounding errors, which can flip the
# rounding of an output to T.
_STATE_TOLERANCE = 1e-5
_OUTPUT_TOLERANCE = {TensorProto.BFLOAT16: 2e-2, TensorProto.FLOAT16: 4e-3}


def _io(geo, batch, seq_len, capacity, with_bias, combined):
    if combined:
        # z follows the query, key and value projections, and the beta logits follow the decay.
        inputs = {
            "projected": [batch, seq_len, geo.projected_width],
            "gates": [batch, seq_len, 2 * geo.hv],
        }
    else:
        inputs = {
            "qkv": [batch, seq_len, geo.conv_channels],
            "z": [batch, seq_len, geo.value_width],
            "decay": [batch, seq_len, geo.hv],
            "beta": [batch, seq_len, geo.hv],
        }
    inputs.update(
        {
            "conv_weight": [geo.conv_channels, 1, geo.kernel_size],
            "past_conv_state": [batch, geo.conv_channels, geo.state_length],
            "past_recurrent_state": [batch, geo.hv, geo.dv, geo.dk],
            "a_log": [geo.hv],
            "dt_bias": [geo.hv],
            "norm_weight": [geo.dv],
        }
    )
    if with_bias:
        inputs["conv_bias"] = [geo.conv_channels]
    if capacity > 0:
        inputs["capture_count"] = [batch]
    outputs = {
        "output": [batch, seq_len, geo.value_width],
        "present_conv_state": [batch, geo.conv_channels, geo.state_length],
        "present_recurrent_state": [batch, geo.hv, geo.dv, geo.dk],
    }
    if capacity > 0:
        outputs["conv_state_update"] = [batch, capacity, geo.conv_channels]
        outputs["recurrent_state_update"] = [batch, capacity * (geo.hv + geo.key_width + geo.value_width)]
    return inputs, outputs


def _build_model(
    geo,
    batch,
    seq_len,
    elem_type,
    capacity,
    transpose,
    activation,
    with_bias,
    combined,
    float_gates,
    fused,
    t_conv_state=False,
):
    """t_conv_state makes past_conv_state and present_conv_state a graph input and output of type T."""
    inputs, outputs = _io(geo, batch, seq_len, capacity, with_bias, combined)
    nodes = []
    graph_inputs = []
    for name, shape in inputs.items():
        if name == "capture_count":
            graph_inputs.append(helper.make_tensor_value_info(name, TensorProto.INT32, shape))
        elif t_conv_state and name == "past_conv_state":
            graph_inputs.append(helper.make_tensor_value_info(name, elem_type, shape))
        elif _is_t_input(name, float_gates):
            graph_inputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, shape))
            nodes.append(helper.make_node("Cast", [name + "_f32"], [name], to=elem_type))
        else:
            graph_inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    graph_outputs = []
    for name, shape in outputs.items():
        if t_conv_state and name == "present_conv_state":
            graph_outputs.append(helper.make_tensor_value_info(name, elem_type, shape))
        elif name in _T_OUTPUTS:
            graph_outputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, shape))
            nodes.append(helper.make_node("Cast", [name], [name + "_f32"], to=TensorProto.FLOAT))
        else:
            graph_outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    bias = "conv_bias" if with_bias else ""
    capture = "capture_count" if capacity > 0 else ""
    conv_update = ["conv_state_update"] if capacity > 0 else []
    capsule = ["recurrent_state_update"] if capacity > 0 else []
    initializers = []

    if fused:
        nodes.append(
            helper.make_node(
                "GatedDeltaNetMixer",
                [
                    *(["projected", "", "gates", ""] if combined else ["qkv", "z", "decay", "beta"]),
                    "conv_weight",
                    bias,
                    "past_conv_state",
                    "past_recurrent_state",
                    "a_log",
                    "dt_bias",
                    "norm_weight",
                    capture,
                ],
                ["output", "present_conv_state", "present_recurrent_state", *conv_update, *capsule],
                domain="com.microsoft",
                state_length=geo.state_length,
                state_update_capacity=capacity,
                epsilon=1e-6,
                norm_activation=activation,
                transpose_value_heads=int(transpose),
            )
        )
    else:
        initializers.append(helper.make_tensor("core_shape", TensorProto.INT64, [3], [batch, seq_len, geo.value_width]))
        if combined:
            initializers += [
                helper.make_tensor("split_projected", TensorProto.INT64, [2], [geo.conv_channels, geo.value_width]),
                helper.make_tensor("split_gates", TensorProto.INT64, [2], [geo.hv, geo.hv]),
            ]
            nodes += [
                helper.make_node("Split", ["projected", "split_projected"], ["qkv", "z"], axis=-1),
                helper.make_node("Split", ["gates", "split_gates"], ["decay", "beta"], axis=-1),
            ]
        nodes += [
            helper.make_node(
                "CausalConvWithState",
                ["qkv", "conv_weight", bias, "past_conv_state"],
                ["conv_out", "present_conv_state", *conv_update],
                domain="com.microsoft",
                activation="silu",
                channels_last=1,
                state_channels_last=0,
                state_length=geo.state_length,
                state_update_capacity=capacity,
                input_channels=geo.conv_channels,
                input_channel_offset=0,
            ),
            helper.make_node(
                "GatedDeltaNet",
                [
                    "conv_out",
                    "",
                    "",
                    "",
                    "decay",
                    "beta",
                    "past_recurrent_state",
                    "a_log",
                    "dt_bias",
                    capture,
                ],
                ["core", "present_recurrent_state", *capsule],
                domain="com.microsoft",
                update_rule="gated_delta",
                gate_activation="softplus",
                beta_activation="sigmoid",
                qk_l2_norm=1,
                state_update_capacity=capacity,
            ),
        ]
        if transpose:
            group = geo.hv // geo.hk
            initializers.append(
                helper.make_tensor("grid_shape", TensorProto.INT64, [5], [batch, seq_len, geo.hk, group, geo.dv])
            )
            nodes += [
                helper.make_node("Reshape", ["core", "grid_shape"], ["core_grid"]),
                helper.make_node("Transpose", ["core_grid"], ["core_grid_t"], perm=[0, 1, 3, 2, 4]),
                helper.make_node("Reshape", ["core_grid_t", "core_shape"], ["heads"]),
            ]
        else:
            nodes.append(helper.make_node("Reshape", ["core", "core_shape"], ["heads"]))
        nodes.append(
            helper.make_node(
                "GatedRMSNorm",
                ["heads", "norm_weight", "z"],
                ["output"],
                domain="com.microsoft",
                epsilon=1e-6,
                activation=activation,
            )
        )

    graph = helper.make_graph(nodes, "gated_delta_net_mixer", graph_inputs, graph_outputs, initializers)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    return model.SerializeToString()


def _make_feeds(geo, batch, seq_len, elem_type, capacity, with_bias, combined, float_gates, rng, capture_counts=None):
    inputs, _ = _io(geo, batch, seq_len, capacity, with_bias, combined)
    feeds = {}
    for name, shape in inputs.items():
        if name == "capture_count":
            counts = capture_counts if capture_counts is not None else [capacity] * batch
            feeds[name] = np.asarray(counts, dtype=np.int32)
            continue
        if name == "conv_weight":
            value = rng.standard_normal(shape).astype(np.float32) * 0.4
        elif name == "past_recurrent_state":
            value = rng.standard_normal(shape).astype(np.float32) * 0.05
        elif name == "a_log":
            value = rng.uniform(-1.0, 1.0, shape).astype(np.float32)
        elif name == "dt_bias":
            value = rng.uniform(-0.5, 0.5, shape).astype(np.float32)
        elif name == "norm_weight":
            value = rng.uniform(0.5, 1.5, shape).astype(np.float32)
        else:
            value = rng.standard_normal(shape).astype(np.float32) * 0.5
        if _is_t_input(name, float_gates):
            feeds[name + "_f32"] = _round(value, elem_type)
        else:
            feeds[name] = value
    return feeds


def _cuda_value(array):
    """A CUDA OrtValue holding array, through the CUDA plugin EP's device when it is registered."""
    devices = [d for d in onnxruntime.get_ep_devices() if d.ep_name == _CUDA]
    if not devices:
        return onnxruntime.OrtValue.ortvalue_from_numpy(array, "cuda", 0)
    memory_info = devices[0].memory_info(onnxruntime.OrtDeviceMemoryType.DEFAULT)
    value = onnxruntime.OrtValue.ortvalue_from_shape_and_type(array.shape, array.dtype.type, memory_info=memory_info)
    onnxruntime.copy_tensors([onnxruntime.OrtValue.ortvalue_from_numpy(array)], [value], None)
    return value


def _cuda_value_to_numpy(value, like):
    if not any(d.ep_name == _CUDA for d in onnxruntime.get_ep_devices()):
        return value.numpy()
    # The host OrtValue wraps this array without owning it, so return the array itself.
    host = np.zeros_like(like)
    onnxruntime.copy_tensors([value], [onnxruntime.OrtValue.ortvalue_from_numpy(host)], None)
    return host


def _numpy_reference(geo, feeds, elem_type, transpose, activation, scale=None):
    """The composition in float64, rounding to T where the ops do."""
    f64 = {k: np.asarray(v, dtype=np.float64) for k, v in feeds.items()}
    if "projected_f32" in f64:
        projected = f64["projected_f32"]
        gates = f64["gates_f32"]
    else:
        projected = np.concatenate([f64["qkv_f32"], f64["z_f32"]], axis=-1)
        gates = np.concatenate([f64["decay_f32"], f64["beta_f32"]], axis=-1)
    weight = f64["conv_weight_f32"][:, 0, :]
    bias = f64.get("conv_bias_f32", 0.0)
    past_conv = f64["past_conv_state_f32"]
    state = f64["past_recurrent_state"].copy()
    a_log, dt_bias, norm_w = f64["a_log"], f64["dt_bias"], f64["norm_weight_f32"]
    batch, seq_len, _ = projected.shape
    k_taps = geo.kernel_size
    x = projected[..., : geo.conv_channels]
    z = projected[..., geo.conv_channels :]
    history = np.concatenate([np.transpose(past_conv, (0, 2, 1)), x], axis=1)
    conv = np.zeros_like(x)
    for t in range(seq_len):
        window = history[:, geo.state_length + t - (k_taps - 1) : geo.state_length + t + 1, :]
        conv[:, t, :] = np.einsum("bkc,ck->bc", window, weight) + bias
    conv = conv / (1.0 + np.exp(-conv))
    conv = _round(conv.astype(np.float32), elem_type).astype(np.float64)
    q = conv[..., : geo.key_width].reshape(batch, seq_len, geo.hk, geo.dk)
    k = conv[..., geo.key_width : 2 * geo.key_width].reshape(batch, seq_len, geo.hk, geo.dk)
    v = conv[..., 2 * geo.key_width :].reshape(batch, seq_len, geo.hv, geo.dv)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-12)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-12)
    softplus = np.log1p(np.exp(gates[..., : geo.hv] + dt_bias))
    decay = np.exp(-np.exp(a_log) * softplus)
    beta = 1.0 / (1.0 + np.exp(-gates[..., geo.hv :]))
    scale = scale if scale is not None else 1.0 / np.sqrt(geo.dk)
    group = geo.hv // geo.hk
    core = np.zeros((batch, seq_len, geo.hv, geo.dv))
    for b in range(batch):
        for t in range(seq_len):
            for h in range(geo.hv):
                kh = h // group
                s = state[b, h] * decay[b, t, h]  # [dv, dk]
                delta = beta[b, t, h] * (v[b, t, h] - s @ k[b, t, kh])
                s = s + np.outer(delta, k[b, t, kh])
                state[b, h] = s
                core[b, t, h] = scale * (s @ q[b, t, kh])
    core = _round(core.astype(np.float32), elem_type).astype(np.float64)
    if transpose:
        core = core.reshape(batch, seq_len, geo.hk, group, geo.dv).transpose(0, 1, 3, 2, 4)
    core = core.reshape(batch, seq_len, geo.hv, geo.dv)
    zz = z.reshape(batch, seq_len, geo.hv, geo.dv)
    gate = 1.0 / (1.0 + np.exp(-zz))
    if activation in ("silu", "swish"):
        gate = zz * gate
    normed = core / np.sqrt(np.mean(core * core, axis=-1, keepdims=True) + 1e-6) * norm_w * gate
    return normed.reshape(batch, seq_len, geo.value_width), state


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
class TestGatedDeltaNetMixer(unittest.TestCase):
    def _sessions(self, *args):
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        fused = onnxruntime.InferenceSession(_build_model(*args, fused=True), options, providers=[_CUDA])
        unfused = onnxruntime.InferenceSession(_build_model(*args, fused=False), options, providers=[_CUDA])
        return fused, unfused

    def _compare(
        self,
        geo,
        batch,
        seq_len,
        elem_type,
        capacity,
        transpose,
        activation,
        with_bias,
        combined=True,
        float_gates=False,
        capture_counts=None,
    ):
        fused, unfused = self._sessions(
            geo, batch, seq_len, elem_type, capacity, transpose, activation, with_bias, combined, float_gates
        )
        rng = np.random.default_rng(1000 * seq_len + 10 * batch + capacity)
        feeds = _make_feeds(
            geo, batch, seq_len, elem_type, capacity, with_bias, combined, float_gates, rng, capture_counts
        )
        names = [o.name for o in fused.get_outputs()]
        got = dict(zip(names, fused.run(names, feeds), strict=True))
        want = dict(zip(names, unfused.run(names, feeds), strict=True))
        exact = _bit_identical(geo, batch, seq_len, elem_type)
        for name in names:
            if name == "recurrent_state_update":
                continue
            if exact or name in ("present_conv_state_f32", "conv_state_update_f32"):
                np.testing.assert_array_equal(got[name], want[name], err_msg=name)
            else:
                tolerance = _OUTPUT_TOLERANCE[elem_type] if name == "output_f32" else _STATE_TOLERANCE
                np.testing.assert_allclose(got[name], want[name], rtol=tolerance, atol=tolerance, err_msg=name)
        if capacity > 0:
            # Only the captured prefix of the transitions is specified. The decays and keys do not depend on the
            # summation order of the recurrence, the deltas do.
            decay_w, key_w, delta_w = geo.hv, geo.key_width, geo.value_width
            counts = feeds["capture_count"]
            for b in range(batch):
                n = max(0, min(int(counts[b]), capacity, seq_len))
                g = got["recurrent_state_update"][b]
                w = want["recurrent_state_update"][b]
                sections = (
                    (0, decay_w, True),
                    (capacity * decay_w, key_w, True),
                    (capacity * (decay_w + key_w), delta_w, exact),
                )
                for offset, width, section_exact in sections:
                    g_section = g[offset : offset + n * width]
                    w_section = w[offset : offset + n * width]
                    if section_exact:
                        np.testing.assert_array_equal(g_section, w_section, err_msg="recurrent_state_update")
                    else:
                        np.testing.assert_allclose(
                            g_section,
                            w_section,
                            rtol=_STATE_TOLERANCE,
                            atol=_STATE_TOLERANCE,
                            err_msg="recurrent_state_update",
                        )
        return feeds, got

    def test_decode_window_matches_composition(self):
        geo = _Geometry(num_heads_qk=2, num_heads_v=6)
        for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            for seq_len in (1, 2, 5, 8):
                for transpose in (False, True):
                    with self.subTest(elem_type=elem_type, seq_len=seq_len, transpose=transpose):
                        self._compare(geo, 1, seq_len, elem_type, 7, transpose, "sigmoid", with_bias=False)

    def test_decode_batch_bias_silu_and_partial_capture(self):
        geo = _Geometry(num_heads_qk=2, num_heads_v=4)
        with self.subTest(case="batch 3"):
            self._compare(geo, 3, 4, TensorProto.BFLOAT16, 7, True, "silu", True, capture_counts=[0, 2, 9])
        with self.subTest(case="no capture"):
            self._compare(geo, 2, 6, TensorProto.FLOAT16, 0, False, "silu", True)
        with self.subTest(case="separate z and beta"):
            self._compare(geo, 1, 7, TensorProto.BFLOAT16, 7, True, "sigmoid", False, combined=False)
        with self.subTest(case="float gates"):
            self._compare(geo, 1, 8, TensorProto.BFLOAT16, 7, True, "sigmoid", False, combined=False, float_gates=True)
        with self.subTest(case="float combined gates"):
            self._compare(geo, 2, 3, TensorProto.FLOAT16, 7, False, "silu", True, float_gates=True)

    def test_qwen38_geometry(self):
        geo = _Geometry(num_heads_qk=16, num_heads_v=48)
        for elem_type, seq_len, transpose, activation, capture in (
            (TensorProto.BFLOAT16, 8, True, "sigmoid", 7),
            (TensorProto.BFLOAT16, 1, True, "sigmoid", 1),
            (TensorProto.FLOAT16, 5, False, "silu", 3),
            (TensorProto.BFLOAT16, 3, True, "sigmoid", 0),
        ):
            with self.subTest(elem_type=elem_type, seq_len=seq_len, transpose=transpose):
                self._compare(
                    geo, 1, seq_len, elem_type, 7, transpose, activation, with_bias=False, capture_counts=[capture]
                )

    def test_other_shapes_match_composition(self):
        with self.subTest(case="prefill"):
            self._compare(_Geometry(2, 6), 1, 37, TensorProto.BFLOAT16, 7, True, "sigmoid", with_bias=False)
        with self.subTest(case="prefill, separate z and float beta"):
            self._compare(
                _Geometry(2, 6), 2, 40, TensorProto.FLOAT16, 7, False, "silu", True, combined=False, float_gates=True
            )
        with self.subTest(case="head size 64"):
            self._compare(_Geometry(2, 4, head_size=64), 2, 5, TensorProto.FLOAT16, 7, True, "silu", True)
        with self.subTest(case="float"):
            self._compare(_Geometry(2, 4), 1, 6, TensorProto.FLOAT, 7, False, "sigmoid", with_bias=False)
        with self.subTest(case="state length 3"):
            self._compare(_Geometry(2, 4, state_length=3), 1, 2, TensorProto.BFLOAT16, 7, True, "sigmoid", False)

    def test_conv_state_bound_to_one_buffer(self):
        # A caller may bind one buffer to past_conv_state and present_conv_state, as GenAI does for its states.
        geo = _Geometry(num_heads_qk=16, num_heads_v=48)
        seq_len, elem_type, capacity = 8, TensorProto.FLOAT16, 7
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        model = _build_model(
            geo, 1, seq_len, elem_type, capacity, True, "sigmoid", False, True, False, fused=True, t_conv_state=True
        )
        session = onnxruntime.InferenceSession(model, options, providers=[_CUDA])
        feeds = _make_feeds(geo, 1, seq_len, elem_type, capacity, False, True, False, np.random.default_rng(5))
        past = feeds.pop("past_conv_state_f32").astype(np.float16)
        names = [o.name for o in session.get_outputs()]
        want = dict(zip(names, session.run(names, {**feeds, "past_conv_state": past}), strict=True))

        state = _cuda_value(past)
        binding = session.io_binding()
        for name, value in feeds.items():
            binding.bind_cpu_input(name, value)
        binding.bind_ortvalue_input("past_conv_state", state)
        for name in names:
            if name == "present_conv_state":
                binding.bind_ortvalue_output(name, state)
            else:
                binding.bind_output(name, "cpu")
        session.run_with_iobinding(binding)
        for name, value in zip(names, binding.get_outputs(), strict=True):
            got = _cuda_value_to_numpy(state, past) if name == "present_conv_state" else value.numpy()
            if name == "recurrent_state_update":
                width = capacity * (geo.hv + geo.key_width + geo.value_width)
                np.testing.assert_array_equal(got[:, :width], want[name][:, :width], err_msg=name)
            else:
                np.testing.assert_array_equal(got, want[name], err_msg=name)

    def test_matches_numpy_reference(self):
        for geo, seq_len in ((_Geometry(2, 6), 3), (_Geometry(2, 6), 12), (_Geometry(16, 48), 8)):
            with self.subTest(heads=(geo.hk, geo.hv), seq_len=seq_len):
                feeds, got = self._compare(geo, 1, seq_len, TensorProto.FLOAT16, 0, True, "sigmoid", True)
                output, state = _numpy_reference(geo, feeds, TensorProto.FLOAT16, True, "sigmoid")
                np.testing.assert_allclose(got["output_f32"], output, rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-3, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
