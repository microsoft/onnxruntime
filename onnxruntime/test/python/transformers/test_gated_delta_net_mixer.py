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

Prompt chunks of bfloat16 have a kernel of their own when the session asks for bf16 operands. It rounds other intermediate
results than the composition does, so the NumPy reference checks it.
"""

import ctypes
import itertools
import os
import re
import threading
import unittest
from contextlib import contextmanager, nullcontext
from unittest import mock

import numpy as np
from onnx import ModelProto, TensorProto, helper

import onnxruntime

_CUDA = "CUDAExecutionProvider"


def _has_cuda() -> bool:
    return _CUDA in onnxruntime.get_available_providers()


def _cuda_sm() -> int:
    """Ten times the compute capability of device 0, for example 120, from the driver."""
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    except OSError:
        return 0
    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if driver.cuInit(0) != 0 or driver.cuDeviceGet(ctypes.byref(device), 0) != 0:
        return 0
    for value, attribute in ((major, 75), (minor, 76)):  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, _MINOR
        if driver.cuDeviceGetAttribute(ctypes.byref(value), attribute, device) != 0:
            return 0
    return 10 * major.value + minor.value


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
    "pending_conv",
)
_T_OUTPUTS = ("output", "present_conv_state", "conv_state_update")
_GATE_INPUTS = ("gates", "decay", "beta")
_WEIGHTS = ("conv_weight", "conv_bias", "a_log", "dt_bias", "norm_weight")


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


def _t_tensor(name, value, elem_type):
    value = np.ascontiguousarray(value, dtype=np.float32)
    if elem_type == TensorProto.BFLOAT16:
        raw = (_round_bf16(value).view(np.uint32) >> 16).astype(np.uint16)
    else:
        raw = value.astype(np.float16) if elem_type == TensorProto.FLOAT16 else value
    return helper.make_tensor(name, elem_type, value.shape, raw.tobytes(), raw=True)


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
    pending=False,
    constant_weights=None,
    update_outputs=True,
    t_io=False,
):
    """t_conv_state makes past_conv_state and present_conv_state a graph input and output of type T, and t_io all inputs
    and outputs of type T, so that the model has no Cast nodes. With pending, the fused model gets the deferred state
    updates. The weights in the feeds constant_weights become initializers."""
    inputs, outputs = _io(geo, batch, seq_len, capacity, with_bias, combined)
    initializers = []
    if pending:
        inputs["pending_conv"] = outputs["conv_state_update"]
        inputs["pending_recurrent"] = outputs["recurrent_state_update"]
        inputs["pending_count"] = [batch]
        if not update_outputs:
            del outputs["conv_state_update"], outputs["recurrent_state_update"]
    for name in _WEIGHTS if constant_weights is not None else ():
        if name in inputs:
            del inputs[name]
            if name in _T_INPUTS:
                initializers.append(_t_tensor(name, constant_weights[name + "_f32"], elem_type))
            else:
                initializers.append(_t_tensor(name, constant_weights[name], TensorProto.FLOAT))
    nodes = []
    graph_inputs = []
    for name, shape in inputs.items():
        if name in ("capture_count", "pending_count"):
            graph_inputs.append(helper.make_tensor_value_info(name, TensorProto.INT32, shape))
        elif _is_t_input(name, float_gates) and (t_io or (t_conv_state and name == "past_conv_state")):
            graph_inputs.append(helper.make_tensor_value_info(name, elem_type, shape))
        elif _is_t_input(name, float_gates):
            graph_inputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, shape))
            nodes.append(helper.make_node("Cast", [name + "_f32"], [name], to=elem_type))
        else:
            graph_inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    graph_outputs = []
    for name, shape in outputs.items():
        if name in _T_OUTPUTS and (t_io or (t_conv_state and name == "present_conv_state")):
            graph_outputs.append(helper.make_tensor_value_info(name, elem_type, shape))
        elif name in _T_OUTPUTS:
            graph_outputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, shape))
            nodes.append(helper.make_node("Cast", [name], [name + "_f32"], to=TensorProto.FLOAT))
        else:
            graph_outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    bias = "conv_bias" if with_bias else ""
    capture = "capture_count" if capacity > 0 else ""
    conv_update = ["conv_state_update"] if "conv_state_update" in outputs else []
    capsule = ["recurrent_state_update"] if "recurrent_state_update" in outputs else []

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
                    *(["pending_conv", "pending_recurrent", "pending_count"] if pending else []),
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


def _mixer_chain_model(geo, seq_len, count):
    """`count` fused mixers with float16 inputs and outputs, each reading the present states of the one before."""
    f16, f32 = TensorProto.FLOAT16, TensorProto.FLOAT
    graph_inputs = []
    for i in range(count):
        graph_inputs += [
            helper.make_tensor_value_info(f"projected_{i}", f16, [1, seq_len, geo.projected_width]),
            helper.make_tensor_value_info(f"gates_{i}", f16, [1, seq_len, 2 * geo.hv]),
        ]
    graph_inputs += [
        helper.make_tensor_value_info("conv_weight", f16, [geo.conv_channels, 1, geo.kernel_size]),
        helper.make_tensor_value_info("past_conv_state", f16, [1, geo.conv_channels, geo.state_length]),
        helper.make_tensor_value_info("past_recurrent_state", f32, [1, geo.hv, geo.dv, geo.dk]),
        helper.make_tensor_value_info("a_log", f32, [geo.hv]),
        helper.make_tensor_value_info("dt_bias", f32, [geo.hv]),
        helper.make_tensor_value_info("norm_weight", f16, [geo.dv]),
    ]
    nodes = []
    conv, state = "past_conv_state", "past_recurrent_state"
    for i in range(count):
        outputs = [f"output_{i}", f"present_conv_state_{i}", f"present_recurrent_state_{i}"]
        nodes.append(
            helper.make_node(
                "GatedDeltaNetMixer",
                [
                    f"projected_{i}",
                    "",
                    f"gates_{i}",
                    "",
                    "conv_weight",
                    "",
                    conv,
                    state,
                    "a_log",
                    "dt_bias",
                    "norm_weight",
                ],
                outputs,
                domain="com.microsoft",
                state_length=geo.state_length,
                state_update_capacity=0,
                epsilon=1e-6,
                norm_activation="sigmoid",
                transpose_value_heads=1,
            )
        )
        conv, state = outputs[1], outputs[2]
    last = count - 1
    graph_outputs = [
        helper.make_tensor_value_info(f"output_{last}", f16, [1, seq_len, geo.value_width]),
        helper.make_tensor_value_info(conv, f16, [1, geo.conv_channels, geo.state_length]),
        helper.make_tensor_value_info(state, f32, [1, geo.hv, geo.dv, geo.dk]),
    ]
    graph = helper.make_graph(nodes, "gated_delta_net_mixer_chain", graph_inputs, graph_outputs)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    return model.SerializeToString()


def _mixer_chain_feeds(geo, seq_len, count, rng):
    def normal(shape, scale):
        return rng.standard_normal(shape).astype(np.float32) * np.float32(scale)

    feeds = {}
    for i in range(count):
        feeds[f"projected_{i}"] = normal((1, seq_len, geo.projected_width), 0.5).astype(np.float16)
        feeds[f"gates_{i}"] = normal((1, seq_len, 2 * geo.hv), 0.5).astype(np.float16)
    feeds["conv_weight"] = normal((geo.conv_channels, 1, geo.kernel_size), 0.4).astype(np.float16)
    feeds["past_conv_state"] = normal((1, geo.conv_channels, geo.state_length), 0.5).astype(np.float16)
    feeds["past_recurrent_state"] = normal((1, geo.hv, geo.dv, geo.dk), 0.05)
    feeds["a_log"] = rng.uniform(-1.0, 1.0, geo.hv).astype(np.float32)
    feeds["dt_bias"] = rng.uniform(-0.5, 0.5, geo.hv).astype(np.float32)
    feeds["norm_weight"] = rng.uniform(0.5, 1.5, geo.dv).astype(np.float16)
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


def _copy_to_cuda_value(dst, array):
    if not any(d.ep_name == _CUDA for d in onnxruntime.get_ep_devices()):
        dst.update_inplace(array)
        return
    onnxruntime.copy_tensors([onnxruntime.OrtValue.ortvalue_from_numpy(array)], [dst], None)


def _cuda_value_to_numpy(value, like):
    if not any(d.ep_name == _CUDA for d in onnxruntime.get_ep_devices()):
        return value.numpy()
    # The host OrtValue wraps this array without owning it, so return the array itself.
    host = np.zeros_like(like)
    onnxruntime.copy_tensors([value], [onnxruntime.OrtValue.ortvalue_from_numpy(host)], None)
    return host


class _HeldStream:
    """A CUDA stream of the first device that hold() stops until release(), so that the host can queue work on it that
    then runs back to back. The constructor raises OSError or RuntimeError where the driver cannot hold a stream."""

    def __init__(self):
        self._cuda = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self._check(self._cuda.cuInit(0))
        self._device, self._context = ctypes.c_int(), ctypes.c_void_p()
        self._check(self._cuda.cuDeviceGet(ctypes.byref(self._device), 0))
        self._check(self._cuda.cuDevicePrimaryCtxRetain(ctypes.byref(self._context), self._device))
        self._check(self._cuda.cuCtxSetCurrent(self._context))
        self.handle, self._flag, self._address = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint64()
        self._check(self._cuda.cuStreamCreate(ctypes.byref(self.handle), 1))  # CU_STREAM_NON_BLOCKING
        self._check(self._cuda.cuMemHostAlloc(ctypes.byref(self._flag), ctypes.c_size_t(4), 2))  # DEVICEMAP
        self._check(self._cuda.cuMemHostGetDevicePointer_v2(ctypes.byref(self._address), self._flag, 0))
        self._watchdog = None
        self.hold()
        self.release()
        self._check(self._cuda.cuStreamSynchronize(self.handle))

    @staticmethod
    def _check(result):
        if result != 0:
            raise RuntimeError(f"CUDA driver error {result}")

    def hold(self, timeout=60.0):
        """A watchdog releases the stream after timeout seconds, so that a wait for it fails pending() rather than hangs."""
        ctypes.c_uint32.from_address(self._flag.value).value = 0
        # The stream waits until the flag is at least 1 (CU_STREAM_WAIT_VALUE_GEQ).
        self._check(self._cuda.cuStreamWaitValue32_v2(self.handle, self._address, ctypes.c_uint32(1), 0))
        self._watchdog = threading.Timer(timeout, self._set_flag)
        self._watchdog.start()

    def pending(self):
        return self._cuda.cuStreamQuery(self.handle) == 600  # CUDA_ERROR_NOT_READY

    def _set_flag(self):
        ctypes.c_uint32.from_address(self._flag.value).value = 1

    def release(self):
        if self._watchdog is not None:
            self._watchdog.cancel()
        self._set_flag()

    def close(self):
        self.release()
        self._check(self._cuda.cuStreamSynchronize(self.handle))
        self._check(self._cuda.cuStreamDestroy_v2(self.handle))
        self._check(self._cuda.cuMemFreeHost(self._flag))
        self._check(self._cuda.cuDevicePrimaryCtxRelease_v2(self._device))


def _check_transitions(geo, capacity, count, got, want, delta_tolerance):
    """Compares the first `count` transitions that a request captured; the others are unspecified. Only the deltas depend
    on the order in which the recurrence sums."""
    offset = 0
    for width, tolerance in ((geo.hv, 0), (geo.key_width, 0), (geo.value_width, delta_tolerance)):
        section = slice(offset, offset + count * width)
        np.testing.assert_allclose(got[section], want[section], rtol=tolerance, atol=tolerance)
        offset += capacity * width


def _sigmoid(x):
    e = np.exp(-np.abs(x))  # does not overflow for large negative x
    return np.where(x > 0, 1.0, e) / (1.0 + e)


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
    conv = conv * _sigmoid(conv)
    conv = _round(conv.astype(np.float32), elem_type).astype(np.float64)
    q = conv[..., : geo.key_width].reshape(batch, seq_len, geo.hk, geo.dk)
    k = conv[..., geo.key_width : 2 * geo.key_width].reshape(batch, seq_len, geo.hk, geo.dk)
    v = conv[..., 2 * geo.key_width :].reshape(batch, seq_len, geo.hv, geo.dv)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-12)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-12)
    softplus = np.logaddexp(0.0, gates[..., : geo.hv] + dt_bias)
    decay = np.exp(-np.exp(a_log) * softplus)
    beta = _sigmoid(gates[..., geo.hv :])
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
    gate = _sigmoid(zz)
    if activation in ("silu", "swish"):
        gate = zz * gate
    normed = core / np.sqrt(np.mean(core * core, axis=-1, keepdims=True) + 1e-6) * norm_w * gate
    return normed.reshape(batch, seq_len, geo.value_width), state


@contextmanager
def _logged_routes():
    """Yields a list that receives the recurrence engine of each GatedDeltaNetMixer run in the context and whether that
    engine read the "packed" convolution output or an "unpacked" copy. This is taken from the verbose log, because the
    results of all routes match."""
    if any(d.ep_name == _CUDA for d in onnxruntime.get_ep_devices()):
        raise unittest.SkipTest("the CUDA plugin EP keeps the log severity from its registration")
    routes = []

    def record(_severity, _category, _logid, _location, message):
        routes.extend(re.findall(r"GatedDeltaNetMixer: using the (\w+) engine on (\w+) query, key and value", message))
        routes.extend(re.findall(r"GatedDeltaNetMixer: using the (fused prompt kernel)", message))

    onnxruntime.set_default_logger_callback(record, severity=0)
    try:
        yield routes
    finally:
        onnxruntime.set_default_logger_severity(2)
        onnxruntime.set_default_logger_callback(None)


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

    def test_split_engine_reads_packed_convolution_output(self):
        # Automatic selection takes the split engine only on some devices, so ask for it. A copy of the packed convolution
        # output would give the same results, so the log has to show what the engine read.
        if _cuda_sm() < 80:
            self.skipTest("the split engine needs an SM 8.0 device")
        geo = _Geometry(2, 6)
        for elem_type, bf16_precision in (
            (TensorProto.BFLOAT16, "bf16"),
            (TensorProto.BFLOAT16, "fp32"),
            (TensorProto.FLOAT16, "fp32"),
        ):
            with self.subTest(elem_type=elem_type, bf16_precision=bf16_precision):
                env = {"ORT_GDN_PLAN": "chunked_split", "ORT_GDN_BF16_PRECISION": bf16_precision}
                with mock.patch.dict(os.environ, env), _logged_routes() as routes:
                    feeds, got = self._compare(geo, 1, 1088, elem_type, 0, True, "sigmoid", with_bias=False)
                self.assertEqual(routes, [("chunked_split", "packed")])
                output, state = _numpy_reference(geo, feeds, elem_type, True, "sigmoid")
                np.testing.assert_allclose(got["output_f32"], output, rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-2, atol=2e-3)

    def test_other_shapes_match_composition(self):
        with self.subTest(case="prefill"):
            self._compare(_Geometry(2, 6), 1, 37, TensorProto.BFLOAT16, 7, True, "sigmoid", with_bias=False)
        with self.subTest(case="prefill, separate z and float beta"):
            self._compare(
                _Geometry(2, 6), 2, 40, TensorProto.FLOAT16, 7, False, "silu", True, combined=False, float_gates=True
            )
        with self.subTest(case="prefill without capture"):
            # Every request runs the chunked recurrence.
            self._compare(_Geometry(2, 6), 2, 40, TensorProto.BFLOAT16, 0, True, "sigmoid", with_bias=False)
        with self.subTest(case="prefill with zero and nonzero capture counts"):
            # The requests that capture transitions run the recurrent tail, the other one the chunked recurrence.
            geo = _Geometry(2, 6)
            feeds, got = self._compare(
                geo, 3, 33, TensorProto.FLOAT16, 7, False, "silu", True, capture_counts=[4, 0, 9]
            )
            output, state = _numpy_reference(geo, feeds, TensorProto.FLOAT16, False, "silu")
            np.testing.assert_allclose(got["output_f32"], output, rtol=2e-2, atol=2e-2)
            np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-3, atol=1e-4)
        with self.subTest(case="head size 64"):
            self._compare(_Geometry(2, 4, head_size=64), 2, 5, TensorProto.FLOAT16, 7, True, "silu", True)
        with self.subTest(case="float"):
            self._compare(_Geometry(2, 4), 1, 6, TensorProto.FLOAT, 7, False, "sigmoid", with_bias=False)
        with self.subTest(case="state length 3"):
            self._compare(_Geometry(2, 4, state_length=3), 1, 2, TensorProto.BFLOAT16, 7, True, "sigmoid", False)

    def _bf16_session(self, model):
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.add_session_config_entry("ep.cuda.gated_delta_net_bf16_precision", "bf16")
        return onnxruntime.InferenceSession(model, options, providers=[_CUDA])

    def _run(self, session, feeds):
        """feeds may hold more than the inputs of the session, and holds those of type T as float32 under name_f32."""
        elem_types = {
            f"tensor({name})": elem_type
            for name, elem_type in (
                ("float", TensorProto.FLOAT),
                ("float16", TensorProto.FLOAT16),
                ("bfloat16", TensorProto.BFLOAT16),
            )
        }
        values = {}
        for node in session.get_inputs():
            if node.name in feeds:
                values[node.name] = onnxruntime.OrtValue.ortvalue_from_numpy(feeds[node.name])
            else:
                tensor = _t_tensor(node.name, feeds[node.name + "_f32"], elem_types[node.type])
                array = np.frombuffer(tensor.raw_data, np.float32 if node.type == "tensor(float)" else np.uint16)
                values[node.name] = onnxruntime.OrtValue.ortvalue_from_numpy_with_onnx_type(
                    array.reshape(tensor.dims).copy(), tensor.data_type
                )
        names = [o.name for o in session.get_outputs()]
        outputs = session.run_with_ort_values(names, values)
        return {name: value.numpy() for name, value in zip(names, outputs, strict=True)}

    @contextmanager
    def _prompt_route(self, fused=True):
        """Checks from the log that the prompt chunk run in this context takes the fused prompt kernel, or with fused=False
        the kernels of the composition. All devices from SM 8.0 on have the shared memory that the fused kernel needs, and
        default builds have its code, so a fallback there is an error."""
        if any(d.ep_name == _CUDA for d in onnxruntime.get_ep_devices()):
            yield  # there is no log to check, see _logged_routes
            return
        with _logged_routes() as routes:
            yield
        self.assertEqual(len(routes), 1, routes)
        self.assertEqual(routes[0] == "fused prompt kernel", fused and _cuda_sm() >= 80, routes)

    def test_bf16_prompt_matches_numpy_reference(self):
        bf16 = TensorProto.BFLOAT16
        for geo, batch, seq_len, transpose, activation, with_bias, combined, counts in (
            (_Geometry(2, 4), 1, 32, True, "sigmoid", False, True, [0]),
            (_Geometry(2, 6), 2, 37, False, "silu", True, False, [5, 0]),
            (_Geometry(3, 3, state_length=3), 1, 130, True, "sigmoid", True, True, [9]),
        ):
            with self.subTest(heads=(geo.hk, geo.hv), batch=batch, seq_len=seq_len):
                capacity = 8
                args = (geo, batch, seq_len, bf16, capacity, transpose, activation, with_bias, combined, False)
                feeds = _make_feeds(
                    geo,
                    batch,
                    seq_len,
                    bf16,
                    capacity,
                    with_bias,
                    combined,
                    False,
                    np.random.default_rng(seq_len),
                    counts,
                )
                with self._prompt_route():
                    got = self._run(self._bf16_session(_build_model(*args, fused=True)), feeds)
                output, state = _numpy_reference(geo, feeds, bf16, transpose, activation)
                np.testing.assert_allclose(got["output_f32"], output, rtol=3e-2, atol=3e-2)
                np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-2, atol=5e-3)
                # The convolution states are copies, and the transitions are those of the composition.
                want = self._run(self._bf16_session(_build_model(*args, fused=False)), feeds)
                for name in ("present_conv_state_f32", "conv_state_update_f32"):
                    np.testing.assert_array_equal(got[name], want[name], err_msg=name)
                for b in range(batch):
                    n = min(counts[b], capacity)
                    offset = 0
                    for width in (geo.hv, geo.key_width, geo.value_width):
                        section = slice(offset, offset + n * width)
                        np.testing.assert_allclose(
                            got["recurrent_state_update"][b][section],
                            want["recurrent_state_update"][b][section],
                            rtol=1e-2,
                            atol=1e-2,
                        )
                        offset += capacity * width

    def test_bf16_prompt_with_strong_decay_and_large_state(self):
        # The products of a chunk underflow or start from large states; neither may show in the normalized output.
        geo, seq_len, bf16 = _Geometry(2, 4), 70, TensorProto.BFLOAT16
        session = self._bf16_session(
            _build_model(geo, 1, seq_len, bf16, 0, True, "sigmoid", False, True, False, fused=True)
        )
        for a_log, state_scale in ((4.0, 1.0), (-6.0, 1e4), (4.0, 1e20)):
            with self.subTest(a_log=a_log, state_scale=state_scale):
                feeds = _make_feeds(geo, 1, seq_len, bf16, 0, False, True, False, np.random.default_rng(3))
                feeds["a_log"][:] = a_log
                feeds["past_recurrent_state"] *= state_scale
                with self._prompt_route():
                    got = self._run(session, feeds)
                output, _ = _numpy_reference(geo, feeds, bf16, True, "sigmoid")
                np.testing.assert_allclose(got["output_f32"], output, rtol=5e-2, atol=5e-2)

    def test_bf16_prompt_with_weak_decays_after_a_reset(self):
        # A log decay of -1e8 clears the state. In a running sum it also rounds away the log decays of the tokens behind it,
        # so differences of such sums would leave the later tokens of its chunk without any decay.
        geo, seq_len, bf16 = _Geometry(2, 4), 70, TensorProto.BFLOAT16
        rng = np.random.default_rng(5)
        feeds = _make_feeds(geo, 1, seq_len, bf16, 0, False, True, False, rng)
        feeds["a_log"][:] = 0
        feeds["dt_bias"][:] = 0
        decay = feeds["gates_f32"][0, :, : geo.hv]
        decay[:] = rng.uniform(-3, -1, decay.shape)  # log decays from -0.31 to -0.05
        for head, resets in enumerate(([5], [16], [31, 40], [64])):  # chunks have 16 tokens, and the last one 6
            decay[resets, head] = 1e8
        decay[:] = _round_bf16(decay)
        args = (geo, 1, seq_len, bf16, 0, True, "sigmoid", False, True, False)
        with self._prompt_route():
            got = self._run(self._bf16_session(_build_model(*args, fused=True)), feeds)
        output, state = _numpy_reference(geo, feeds, bf16, True, "sigmoid")
        np.testing.assert_allclose(got["output_f32"], output, rtol=3e-2, atol=3e-2)
        np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-2, atol=5e-3)

    def test_bf16_prompt_with_vanishing_queries_and_keys(self):
        # SiLU(-32) is about -4e-13, far below the epsilon of the L2 normalization, and SiLU(-3e38) is 0, so the tokens
        # neither read nor write the state. A sigmoid that stops at 2^-30, or for -3e38 at 2^-150, would turn these queries
        # and keys into ones of ordinary size.
        geo, seq_len, capacity, bf16 = _Geometry(2, 4), 40, 8, TensorProto.BFLOAT16
        args = (geo, 1, seq_len, bf16, capacity, True, "sigmoid", True, True, False)
        session = self._bf16_session(_build_model(*args, fused=True))
        feeds = _make_feeds(geo, 1, seq_len, bf16, capacity, True, True, False, np.random.default_rng(9))
        feeds["conv_weight_f32"][: 2 * geo.key_width] = 0
        for bias, key in ((-32, -32 * np.exp(-32.0) * 1e6), (-3e38, 0)):
            with self.subTest(bias=bias):
                feeds["conv_bias_f32"][: 2 * geo.key_width] = bias
                with self._prompt_route():
                    got = self._run(session, feeds)
                output, state = _numpy_reference(geo, feeds, bf16, True, "sigmoid")
                np.testing.assert_allclose(got["output_f32"], output, rtol=0, atol=1e-3)
                np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-2, atol=1e-5)
                keys = got["recurrent_state_update"][0][capacity * geo.hv :][: capacity * geo.key_width]
                np.testing.assert_allclose(keys, key, rtol=1e-2)

    def test_bf16_prompt_with_extreme_gates(self):
        # A closed gate undoes products that overflow without it. A NaN gives a NaN, and a NaN gate only one in its own
        # channel, although the kernel divides four channels at a time.
        geo, seq_len, bf16 = _Geometry(2, 4), 40, TensorProto.BFLOAT16
        for activation, closed in (("sigmoid", -89), ("silu", -93)):
            with self.subTest(activation=activation):
                feeds = _make_feeds(geo, 1, seq_len, bf16, 0, False, True, False, np.random.default_rng(13))
                projected = feeds["projected_f32"][0]
                z = projected[:, geo.conv_channels :]
                z[:, 1::8] = -3e38
                z[::3, 2::8] = np.nan
                # The activated gate times this weight is about 0.7 or -1.1.
                z[:, 3::8] = closed
                feeds["norm_weight_f32"][3::8] = 3e38
                # A channel of the first key head, at the start of a chunk: its value heads are NaN from this token on.
                projected[16, geo.key_width + 5] = np.nan
                args = (geo, 1, seq_len, bf16, 0, True, activation, False, True, False)
                with self._prompt_route():
                    got = self._run(self._bf16_session(_build_model(*args, fused=True)), feeds)
                output, state = _numpy_reference(geo, feeds, bf16, True, activation)
                np.testing.assert_allclose(got["output_f32"], output, rtol=3e-2, atol=3e-2)
                np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-2, atol=5e-3)

    def test_bf16_prompt_keeps_the_tokens_before_a_nan(self):
        # A caller may commit only the finite transitions of a chunk. They and the outputs of these tokens must be the same,
        # bit for bit, as with finite tokens behind them, although the kernel computes 16 tokens at a time.
        if _cuda_sm() < 80:
            self.skipTest("the fused prompt kernel needs an SM 8.0 device")
        geo, seq_len, capacity, bf16 = _Geometry(2, 4), 40, 8, TensorProto.BFLOAT16
        args = (geo, 1, seq_len, bf16, capacity, True, "sigmoid", False, True, False)
        session = self._bf16_session(_build_model(*args, fused=True))
        channels = {
            "query": ("projected_f32", 5),
            "key": ("projected_f32", geo.key_width + 5),
            "value": ("projected_f32", 2 * geo.key_width + 5),
            "decay": ("gates_f32", 0),
            "beta": ("gates_f32", geo.hv),
        }

        def before(got, token):
            count = min(token, capacity)
            results = {"output": got["output_f32"][0, :token], "inputs": got["conv_state_update_f32"][0, :count]}
            offset = 0
            for name, width in (("decays", geo.hv), ("keys", geo.key_width), ("deltas", geo.value_width)):
                results[name] = got["recurrent_state_update"][0, offset : offset + count * width]
                offset += capacity * width
            return results

        for case in ("ordinary values", "products that underflow", "products that need float64"):
            feeds = _make_feeds(geo, 1, seq_len, bf16, capacity, False, True, False, np.random.default_rng(21))
            if case == "products that underflow":
                # Fast decays; next to values of ordinary size the kernel stays in float32.
                feeds["a_log"][:] = 0
                feeds["dt_bias"][:] = 0
                feeds["gates_f32"][0, :, : geo.hv] = np.random.default_rng(4).integers(5, 20, (seq_len, geo.hv))
                feeds["past_recurrent_state"] *= 1024
            elif case == "products that need float64":
                # The keys are zero in the first channel, so nothing changes the tiny elements of the state there.
                feeds["conv_weight_f32"][geo.key_width : 2 * geo.key_width : geo.dk] = 0
                feeds["past_recurrent_state"][..., 0] = 1e-37
            with self._prompt_route():
                want = self._run(session, feeds)
            for (name, (feed, channel)), bad, token in itertools.product(
                channels.items(), (np.nan, np.inf, -np.inf), (5, 11, 21)
            ):
                with self.subTest(case=case, input=name, bad=bad, token=token):
                    changed = {**feeds, feed: feeds[feed].copy()}
                    changed[feed][0, token, channel] = bad
                    with self._prompt_route():
                        got = self._run(session, changed)
                    expected = before(want, token)
                    for result, value in before(got, token).items():
                        np.testing.assert_array_equal(value, expected[result], err_msg=result)
                    if np.isnan(bad):
                        output, state = _numpy_reference(geo, changed, bf16, True, "sigmoid")
                        np.testing.assert_allclose(got["output_f32"], output, rtol=5e-2, atol=5e-2)
                        np.testing.assert_allclose(got["present_recurrent_state"], state, rtol=1e-2, atol=5e-3)

    def test_bf16_prompt_with_unaligned_state_updates(self):
        # The prompt kernel stores captured keys 16 bytes at a time; for another address the composition takes over.
        geo, seq_len, capacity, bf16 = _Geometry(2, 4), 32, 8, TensorProto.BFLOAT16
        args = (geo, 1, seq_len, bf16, capacity, True, "sigmoid", False, True, False)
        feeds = _make_feeds(geo, 1, seq_len, bf16, capacity, False, True, False, np.random.default_rng(7))
        want = self._run(self._bf16_session(_build_model(*args, fused=False)), feeds)
        session = self._bf16_session(_build_model(*args, fused=True))
        update = want["recurrent_state_update"]
        padded = np.zeros(update.size + 2, np.float32)
        buffer = _cuda_value(padded)
        binding = session.io_binding()
        for name, value in feeds.items():
            binding.bind_cpu_input(name, value)
        names = [o.name for o in session.get_outputs()]
        for name in names:
            if name == "recurrent_state_update":
                binding.bind_output(name, "cuda", 0, np.float32, update.shape, buffer.data_ptr() + 8)
            else:
                binding.bind_output(name, "cpu")
        with self._prompt_route(fused=False):
            session.run_with_iobinding(binding)
        for name, value in zip(names, binding.get_outputs(), strict=True):
            if name == "recurrent_state_update":
                got = _cuda_value_to_numpy(buffer, padded)[2:].reshape(update.shape)
            else:
                got = value.numpy()
            np.testing.assert_array_equal(got, want[name], err_msg=name)

    def test_deferred_state_updates(self):
        # Applying the first n captured transitions at the start of the next call equals running that call from the
        # states after n tokens. Request 1 has nothing pending and must behave as without the inputs. Float runs the
        # composition, and so does a capacity that leaves the pending keys unaligned.
        windows = ((3, 3), (5, 8), (8, 7), (40, 0))
        for elem_type, capacity in ((TensorProto.BFLOAT16, 8), (TensorProto.BFLOAT16, 7), (TensorProto.FLOAT, 8)):
            with self.subTest(elem_type=elem_type, capacity=capacity):
                self._check_deferred_state_updates(_Geometry(2, 6), elem_type, capacity, (0, 1, 5, capacity), windows)
        with self.subTest(case="more value heads than half of the SMs of any device"):
            # A single thread block then computes a head, instead of a cluster of two.
            self._check_deferred_state_updates(_Geometry(64, 128), TensorProto.BFLOAT16, 8, (5,), ((5, 8), (8, 7)))

    def _check_deferred_state_updates(self, geo, elem_type, capacity, applied_counts, windows):
        batch = 2
        capsule = capacity * (geo.hv + geo.key_width + geo.value_width)

        def build(seq_len, **pending):
            args = (geo, batch, seq_len, elem_type, capacity, True, "sigmoid", False, True, False)
            return self._bf16_session(_build_model(*args, fused=True, **pending))

        first = _make_feeds(geo, batch, capacity, elem_type, capacity, False, True, False, np.random.default_rng(1))
        captured = self._run(build(capacity), first)
        for applied in applied_counts:
            states = {name: first[name].copy() for name in ("past_conv_state_f32", "past_recurrent_state")}
            if applied > 0:
                prefix = {**first, "projected_f32": first["projected_f32"][:, :applied]}
                prefix["gates_f32"] = first["gates_f32"][:, :applied]
                after = self._run(build(applied), prefix)
                states["past_conv_state_f32"][0] = after["present_conv_state_f32"][0]
                states["past_recurrent_state"][0] = after["present_recurrent_state"][0]
            for seq_len, capture in windows:
                feeds = _make_feeds(
                    geo,
                    batch,
                    seq_len,
                    elem_type,
                    capacity,
                    False,
                    True,
                    False,
                    np.random.default_rng(seq_len),
                    [capture] * 2,
                )
                for name in ("conv_weight_f32", "a_log", "dt_bias", "norm_weight_f32"):
                    feeds[name] = first[name]
                want = self._run(build(seq_len), {**feeds, **states})
                deferred = {
                    **feeds,
                    "past_conv_state_f32": first["past_conv_state_f32"],
                    "past_recurrent_state": first["past_recurrent_state"],
                    "pending_conv_f32": captured["conv_state_update_f32"],
                    "pending_recurrent": captured["recurrent_state_update"][:, :capsule],
                    "pending_count": np.array([applied, -1], np.int32),
                }
                for update_outputs in (True, False):
                    with self.subTest(applied=applied, seq_len=seq_len, capture=capture, update_outputs=update_outputs):
                        session = build(seq_len, pending=True, constant_weights=first, update_outputs=update_outputs)
                        route = nullcontext()
                        if seq_len > capacity:
                            route = self._prompt_route(fused=elem_type == TensorProto.BFLOAT16 and capacity == 8)
                        with route:
                            got = self._run(session, deferred)
                        np.testing.assert_allclose(got["output_f32"], want["output_f32"], rtol=2e-2, atol=2e-2)
                        want_conv = want["present_conv_state_f32"].copy()
                        want_state = want["present_recurrent_state"].copy()
                        if update_outputs and min(capture, capacity) >= seq_len:
                            # The request defers the updates of this call too, so it keeps the states before its tokens.
                            want_conv[0] = states["past_conv_state_f32"][0]
                            want_state[0] = states["past_recurrent_state"][0]
                        np.testing.assert_array_equal(got["present_conv_state_f32"], want_conv)
                        tolerance = 5e-3 if seq_len > capacity else _STATE_TOLERANCE
                        np.testing.assert_allclose(
                            got["present_recurrent_state"], want_state, rtol=tolerance, atol=tolerance
                        )
                        if update_outputs:
                            np.testing.assert_array_equal(got["conv_state_update_f32"], want["conv_state_update_f32"])
                            for b in range(batch):
                                _check_transitions(
                                    geo,
                                    capacity,
                                    min(capture, capacity, seq_len),
                                    got["recurrent_state_update"][b],
                                    want["recurrent_state_update"][b],
                                    _STATE_TOLERANCE,
                                )

    def test_cuda_graph_replay_defers_the_active_rows(self):
        # With three active rows of eight, seven captured transitions cover the call: it keeps the states before its
        # tokens although the window is longer. The next call applies them once, and is not covered itself. Before SM 9.0 the
        # separate kernels run, which support an active row count in a CUDA graph only for 16 key and 32 or 48 value heads.
        geo, seq_len, capacity, elem_type = _Geometry(16, 32), 8, 7, TensorProto.FLOAT16
        args = (elem_type, capacity, True, "sigmoid", False, True, False)
        windows = []
        for seed in range(3):
            rng = np.random.default_rng(100 + seed)
            windows.append(_make_feeds(geo, 1, seq_len, elem_type, capacity, False, True, False, rng))
            for name in ("conv_weight_f32", "a_log", "dt_bias", "norm_weight_f32"):
                windows[seed][name] = windows[0][name]

        def advance(feeds, tokens, states):
            """The outputs of an ordinary call with the first `tokens` tokens, and the states after them."""
            feeds = {**feeds, "projected_f32": feeds["projected_f32"][:, :tokens], **states}
            feeds["gates_f32"] = feeds["gates_f32"][:, :tokens]
            got = self._run(self._bf16_session(_build_model(geo, 1, tokens, *args, fused=True)), feeds)
            return got, {
                "past_conv_state_f32": got["present_conv_state_f32"],
                "past_recurrent_state": got["present_recurrent_state"],
            }

        start = {name: windows[0][name] for name in ("past_conv_state_f32", "past_recurrent_state")}
        captured, _ = advance(windows[0], seq_len, start)
        _, committed = advance(windows[0], 2, start)
        want_second, after_second = advance(windows[1], 3, committed)
        want_third, after_third = advance(windows[2], seq_len, after_second)

        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        model = _build_model(geo, 1, seq_len, *args, fused=True, pending=True)
        graph = onnxruntime.InferenceSession(model, options, providers=[(_CUDA, {"enable_cuda_graph": "1"})])
        word = _cuda_value(np.zeros(1, dtype=np.int64))
        run_options = onnxruntime.RunOptions()
        run_options.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(word.data_ptr()))
        binding = graph.io_binding()
        outputs = {o.name: np.zeros(o.shape, dtype=np.float32) for o in graph.get_outputs()}
        device_outputs = {name: _cuda_value(value) for name, value in outputs.items()}
        for name, value in device_outputs.items():
            binding.bind_ortvalue_output(name, value)
        device_inputs = {}

        def replay(feeds, active):
            for node in graph.get_inputs():
                value = feeds[node.name] if node.name in feeds else feeds[node.name + "_f32"]
                value = value.astype(np.float16) if node.type == "tensor(float16)" else value
                if node.name in device_inputs:
                    _copy_to_cuda_value(device_inputs[node.name], value)
                else:
                    device_inputs[node.name] = _cuda_value(value)
                    binding.bind_ortvalue_input(node.name, device_inputs[node.name])
            _copy_to_cuda_value(word, np.array([active], dtype=np.int64))
            graph.run_with_iobinding(binding, run_options)
            return {name: _cuda_value_to_numpy(value, outputs[name]) for name, value in device_outputs.items()}

        def pending(feeds, updates, count):
            return {
                **feeds,
                "pending_conv_f32": updates["conv_state_update_f32"],
                "pending_recurrent": updates["recurrent_state_update"],
                "pending_count": np.array([count], np.int32),
            }

        def check(got, want, tokens, states):
            tolerance = _OUTPUT_TOLERANCE[elem_type]
            np.testing.assert_allclose(
                got["output_f32"][:, :tokens], want["output_f32"], rtol=tolerance, atol=tolerance
            )
            np.testing.assert_array_equal(got["present_conv_state_f32"], states["past_conv_state_f32"])
            np.testing.assert_allclose(
                got["present_recurrent_state"],
                states["past_recurrent_state"],
                rtol=_STATE_TOLERANCE,
                atol=_STATE_TOLERANCE,
            )

        # The first run captures the CUDA graph, the others replay it.
        for step in range(3):
            with self.subTest(step=step):
                second = replay(pending({**windows[1], **start}, captured, 2), 3)
                check(second, want_second, 3, committed)
                states = {
                    "past_conv_state_f32": second["present_conv_state_f32"],
                    "past_recurrent_state": second["present_recurrent_state"],
                }
                third = replay(pending({**windows[2], **states}, second, 3), 0)
                check(third, want_third, seq_len, after_third)

    def test_deferred_state_updates_across_unsynchronized_runs(self):
        # Without the synchronization at the end of a run, the mixer kernels of consecutive runs of a model without Cast
        # nodes follow each other on the stream, and one may start while the one before still runs. It must not read the
        # past states and pending updates, which that kernel writes, before it has waited for it. All inputs are on the
        # device before the stream is held, so nothing but this wait orders the kernels. The stream is held until all runs
        # are queued, so that they run back to back, and they must give the bits of synchronized ones.
        geo, batch, seq_len, capacity, f16 = _Geometry(2, 6), 2, 4, 8, TensorProto.FLOAT16
        counts = ([0, 0], [4, 1], [2, 3], [0, 4], [3, 2], [1, 0])
        rng = np.random.default_rng(29)
        feeds = [_make_feeds(geo, batch, seq_len, f16, capacity, False, True, False, rng) for _ in counts]
        steps = [
            {name.removesuffix("_f32"): v.astype(np.float16) if name.endswith("_f32") else v for name, v in f.items()}
            for f in feeds
        ]
        try:
            stream = _HeldStream()
        except (OSError, RuntimeError) as error:
            self.skipTest(f"cannot hold a CUDA stream: {error}")
        self.addCleanup(stream.close)
        for constant_weights in (True, False):
            with self.subTest(constant_weights=constant_weights):
                model = _build_model(
                    geo,
                    batch,
                    seq_len,
                    f16,
                    capacity,
                    True,
                    "sigmoid",
                    False,
                    True,
                    False,
                    fused=True,
                    pending=True,
                    constant_weights=feeds[0] if constant_weights else None,
                    t_io=True,
                )
                self.assertEqual([n.op_type for n in ModelProto.FromString(model).graph.node], ["GatedDeltaNetMixer"])
                self._check_unsynchronized_runs(geo, batch, seq_len, capacity, model, stream, steps, counts)

    def _check_unsynchronized_runs(self, geo, batch, seq_len, capacity, model, stream, steps, counts):
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = onnxruntime.InferenceSession(
            model, options, providers=[(_CUDA, {"user_compute_stream": str(stream.handle.value)})]
        )
        names = [o.name for o in session.get_outputs()]
        input_names = [i.name for i in session.get_inputs()]
        fixed = {name: steps[0][name] for name in (*_WEIGHTS, "capture_count") if name in input_names}
        # Run i reads the states and updates that run i - 1 wrote.
        carried = {
            "past_conv_state": ("present_conv_state", steps[0]["past_conv_state"]),
            "past_recurrent_state": ("present_recurrent_state", steps[0]["past_recurrent_state"]),
            "pending_conv": ("conv_state_update", np.zeros((batch, capacity, geo.conv_channels), np.float16)),
            "pending_recurrent": (
                "recurrent_state_update",
                np.zeros((batch, capacity * (geo.hv + geo.key_width + geo.value_width)), np.float32),
            ),
        }
        windows = [
            {"projected": step["projected"], "gates": step["gates"], "pending_count": np.array(count, np.int32)}
            for step, count in zip(steps, counts, strict=True)
        ]

        want = []
        feeds = {**fixed, **{name: value for name, (_, value) in carried.items()}}
        for window in windows:
            want.append(dict(zip(names, session.run(names, {**feeds, **window}), strict=True)))
            feeds.update({name: want[-1][output] for name, (output, _) in carried.items()})

        run_options = onnxruntime.RunOptions()
        run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")
        binding = session.io_binding()
        device = {name: _cuda_value(value) for name, value in fixed.items()}
        for name, value in device.items():
            binding.bind_ortvalue_input(name, value)
        windows = [{name: _cuda_value(value) for name, value in window.items()} for window in windows]
        buffers = {
            name: [_cuda_value(value), _cuda_value(np.zeros_like(value))] for name, (_, value) in carried.items()
        }
        outputs = [_cuda_value(np.zeros_like(w["output"])) for w in want]
        stream.hold()
        for i, window in enumerate(windows):
            for name, value in window.items():
                binding.bind_ortvalue_input(name, value)
            for name, (output, _) in carried.items():
                binding.bind_ortvalue_input(name, buffers[name][i % 2])
                binding.bind_ortvalue_output(output, buffers[name][(i + 1) % 2])
            binding.bind_ortvalue_output("output", outputs[i])
            session.run_with_iobinding(binding, run_options)
        self.assertTrue(stream.pending(), "a run waited for the held stream")
        stream.release()
        binding.synchronize_outputs()

        for i, (value, w) in enumerate(zip(outputs, want, strict=True)):
            np.testing.assert_array_equal(_cuda_value_to_numpy(value, w["output"]), w["output"], err_msg=f"run {i}")
        for name, (output, _) in carried.items():
            got = _cuda_value_to_numpy(buffers[name][len(counts) % 2], want[-1][output])
            if output == "conv_state_update":
                np.testing.assert_array_equal(got[:, :seq_len], want[-1][output][:, :seq_len], err_msg=output)
            elif output == "recurrent_state_update":
                for b in range(batch):
                    _check_transitions(geo, capacity, seq_len, got[b], want[-1][output][b], 0)
            else:
                np.testing.assert_array_equal(got, want[-1][output], err_msg=output)

    def test_rejects_inputs_that_share_memory_with_outputs(self):
        # Thread blocks write the present states and the state updates while others still read the inputs. Only the
        # recurrent state may be updated in place, from the same address.
        if any(d.ep_name == _CUDA for d in onnxruntime.get_ep_devices()):
            self.skipTest("an address bound without a vendor id does not match the device of the CUDA plugin EP")
        geo, capacity, f16 = _Geometry(2, 6), 8, TensorProto.FLOAT16
        schema_names = {
            "pending_conv": "pending_conv_state_update",
            "pending_recurrent": "pending_recurrent_state_update",
        }
        for seq_len in (4, 40):  # one kernel, and the composition's kernels
            model = _build_model(
                geo, 1, seq_len, f16, capacity, True, "sigmoid", False, True, False, fused=True, pending=True, t_io=True
            )
            session = onnxruntime.InferenceSession(model, providers=[_CUDA])
            nodes = {node.name: node for node in (*session.get_inputs(), *session.get_outputs())}
            types = {"tensor(float16)": np.float16, "tensor(float)": np.float32, "tensor(int32)": np.int32}
            values = {name: _cuda_value(np.zeros(node.shape, types[node.type])) for name, node in nodes.items()}
            for source, target, offset in (
                ("pending_conv", "present_conv_state", 0),
                ("pending_conv", "conv_state_update", 0),
                ("pending_recurrent", "present_recurrent_state", 0),
                ("pending_recurrent", "recurrent_state_update", 0),
                ("pending_count", "present_conv_state", 0),
                ("past_recurrent_state", "present_recurrent_state", geo.dv * geo.dk * 4),
                ("past_recurrent_state", "present_recurrent_state", 0),
            ):
                with self.subTest(seq_len=seq_len, source=source, target=target, offset=offset):
                    shared = _cuda_value(
                        np.zeros(sum(int(np.prod(nodes[n].shape)) for n in (source, target)), np.float32)
                    )
                    binding = session.io_binding()
                    for node in session.get_inputs():
                        address = values[node.name].data_ptr()
                        if node.name == source:
                            address = shared.data_ptr() + offset
                        binding.bind_input(node.name, "cuda", 0, types[node.type], node.shape, address)
                    for node in session.get_outputs():
                        address = shared.data_ptr() if node.name == target else values[node.name].data_ptr()
                        binding.bind_output(node.name, "cuda", 0, types[node.type], node.shape, address)
                    if source == "past_recurrent_state" and offset == 0:
                        session.run_with_iobinding(binding)
                        continue
                    message = f"{schema_names.get(source, source)} must not share memory with {target}"
                    with self.assertRaisesRegex(Exception, message):
                        session.run_with_iobinding(binding)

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

    def test_chained_mixers_read_the_states_of_the_previous_one(self):
        # In a CUDA graph the second fused kernel depends programmatically on the first one, whose present states it
        # reads, so it starts while the first one runs and must not load them before the first kernel completes. The
        # graph holds only the two mixers (float16 inputs and outputs), so nothing runs between their kernels.
        geo = _Geometry(num_heads_qk=16, num_heads_v=48)
        seq_len = 8
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        chained = onnxruntime.InferenceSession(
            _mixer_chain_model(geo, seq_len, 2), options, providers=[(_CUDA, {"enable_cuda_graph": "1"})]
        )
        single = onnxruntime.InferenceSession(_mixer_chain_model(geo, seq_len, 1), options, providers=[_CUDA])
        single_inputs = [i.name for i in single.get_inputs()]
        rng = np.random.default_rng(11)
        feeds = _mixer_chain_feeds(geo, seq_len, 2, rng)
        inputs = {name: _cuda_value(value) for name, value in feeds.items()}
        binding = chained.io_binding()
        for name, value in inputs.items():
            binding.bind_ortvalue_input(name, value)
        names = ("output", "present_conv_state", "present_recurrent_state")
        likes = [
            np.zeros(o.shape, dtype=np.float16 if o.type == "tensor(float16)" else np.float32)
            for o in chained.get_outputs()
        ]
        outputs = [_cuda_value(like) for like in likes]
        for output, value in zip(chained.get_outputs(), outputs, strict=True):
            binding.bind_ortvalue_output(output.name, value)
        # The first Run captures the graph; the others replay it. New states for every run, so a stale read of the
        # previous run's buffers would not match either.
        for step in range(4):
            with self.subTest(step=step):
                feeds = _mixer_chain_feeds(geo, seq_len, 2, rng)
                for name, value in feeds.items():
                    _copy_to_cuda_value(inputs[name], value)
                chained.run_with_iobinding(binding)
                first = single.run(None, {name: feeds[name] for name in single_inputs})
                second = {name: feeds[name] for name in single_inputs}
                second.update(
                    projected_0=feeds["projected_1"],
                    gates_0=feeds["gates_1"],
                    past_conv_state=first[1],
                    past_recurrent_state=first[2],
                )
                want = single.run(None, second)
                for name, value, like, w in zip(names, outputs, likes, want, strict=True):
                    np.testing.assert_array_equal(_cuda_value_to_numpy(value, like), w, err_msg=name)

    def test_cuda_graph_replay_reads_active_rows(self):
        # The Run that captures a verify window passes the device address of its active row count in the run config
        # entry ep.cuda.decode_active_rows_ptr. Each replay then runs the recurrence and writes the outputs of the
        # active rows only, while the convolution covers the whole window.
        geo = _Geometry(num_heads_qk=16, num_heads_v=48)
        seq_len, elem_type, capacity = 8, TensorProto.FLOAT16, 7
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL

        def model(tokens):
            return _build_model(geo, 1, tokens, elem_type, capacity, True, "sigmoid", False, True, False, fused=True)

        feeds = _make_feeds(geo, 1, seq_len, elem_type, capacity, False, True, False, np.random.default_rng(23))
        references = {}
        for tokens in range(1, seq_len + 1):
            session = onnxruntime.InferenceSession(model(tokens), options, providers=[_CUDA])
            window = {k: v[:, :tokens] if k in ("projected_f32", "gates_f32") else v for k, v in feeds.items()}
            names = [o.name for o in session.get_outputs()]
            references[tokens] = dict(zip(names, session.run(names, window), strict=True))
        full = references[seq_len]

        graph = onnxruntime.InferenceSession(model(seq_len), options, providers=[(_CUDA, {"enable_cuda_graph": "1"})])
        word = _cuda_value(np.zeros(1, dtype=np.int64))
        run_options = onnxruntime.RunOptions()
        run_options.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(word.data_ptr()))
        binding = graph.io_binding()
        device_inputs = {name: _cuda_value(value) for name, value in feeds.items()}
        for name, value in device_inputs.items():
            binding.bind_ortvalue_input(name, value)
        device_outputs = {name: _cuda_value(np.zeros_like(value)) for name, value in full.items()}
        for name, value in device_outputs.items():
            binding.bind_ortvalue_output(name, value)

        decay_w, key_w, delta_w = geo.hv, geo.key_width, geo.value_width
        # 0, the window and values outside [1, window) keep every row; the first Run captures the graph.
        for value in (0, 3, seq_len, 1, 7, -1, 5):
            active = value if 0 < value < seq_len else seq_len
            with self.subTest(word=value):
                _copy_to_cuda_value(word, np.array([value], dtype=np.int64))
                graph.run_with_iobinding(binding, run_options)
                got = {name: _cuda_value_to_numpy(v, full[name]) for name, v in device_outputs.items()}
                reference = references[active]
                np.testing.assert_array_equal(got["output_f32"][:, :active], reference["output_f32"])
                np.testing.assert_array_equal(got["output_f32"][:, active:], 0)
                np.testing.assert_array_equal(got["present_recurrent_state"], reference["present_recurrent_state"])
                np.testing.assert_array_equal(
                    got["present_conv_state_f32"], reference["present_conv_state_f32"], err_msg="present_conv_state_f32"
                )
                np.testing.assert_array_equal(
                    got["conv_state_update_f32"], full["conv_state_update_f32"], err_msg="conv_state_update_f32"
                )
                captured = min(capacity, active)
                for offset, width in (
                    (0, decay_w),
                    (capacity * decay_w, key_w),
                    (capacity * (decay_w + key_w), delta_w),
                ):
                    np.testing.assert_array_equal(
                        got["recurrent_state_update"][0, offset : offset + captured * width],
                        reference["recurrent_state_update"][0, offset : offset + captured * width],
                    )

        # Follow a capped replay (active=3 out of 8) with a 1-token decode step and verify the next token
        # matches an uncaptured 3-token run followed by the same 1-token decode step (no padding leakage).
        capped_active = 3
        _copy_to_cuda_value(word, np.array([capped_active], dtype=np.int64))
        graph.run_with_iobinding(binding, run_options)
        capped_got = {name: _cuda_value_to_numpy(v, full[name]) for name, v in device_outputs.items()}
        capped_ref = references[capped_active]

        step1_session = onnxruntime.InferenceSession(model(1), options, providers=[_CUDA])
        step1_names = [o.name for o in step1_session.get_outputs()]
        next_feeds = _make_feeds(geo, 1, 1, elem_type, capacity, False, True, False, np.random.default_rng(79))

        def run_step1(conv_state, rec_state):
            feed = dict(next_feeds)
            feed["past_conv_state_f32"] = conv_state
            feed["past_recurrent_state"] = rec_state
            return dict(zip(step1_names, step1_session.run(step1_names, feed), strict=True))

        after_capped = run_step1(capped_got["present_conv_state_f32"], capped_got["present_recurrent_state"])
        after_uncaptured = run_step1(capped_ref["present_conv_state_f32"], capped_ref["present_recurrent_state"])
        for out_name in ("output_f32", "present_conv_state_f32", "present_recurrent_state"):
            np.testing.assert_array_equal(after_capped[out_name], after_uncaptured[out_name], err_msg=out_name)

    def test_rejects_state_update_outputs_with_zero_capacity_and_allows_recurrent_only(self):
        geo = _Geometry(num_heads_qk=2, num_heads_v=4, head_size=128)
        f16, f32 = TensorProto.FLOAT16, TensorProto.FLOAT
        base_inputs = [
            helper.make_tensor_value_info("projected", f16, [1, 2, geo.projected_width]),
            helper.make_tensor_value_info("gates", f16, [1, 2, 2 * geo.hv]),
            helper.make_tensor_value_info("conv_weight", f16, [geo.conv_channels, 1, geo.kernel_size]),
            helper.make_tensor_value_info("past_conv_state", f16, [1, geo.conv_channels, geo.state_length]),
            helper.make_tensor_value_info("past_recurrent_state", f32, [1, geo.hv, geo.dv, geo.dk]),
            helper.make_tensor_value_info("a_log", f32, [geo.hv]),
            helper.make_tensor_value_info("dt_bias", f32, [geo.hv]),
            helper.make_tensor_value_info("norm_weight", f16, [geo.dv]),
        ]
        node_inputs = [
            "projected",
            "",
            "gates",
            "",
            "conv_weight",
            "",
            "past_conv_state",
            "past_recurrent_state",
            "a_log",
            "dt_bias",
            "norm_weight",
        ]
        base_outputs = [
            helper.make_tensor_value_info("output", f16, [1, 2, geo.value_width]),
            helper.make_tensor_value_info("present_conv", f16, [1, geo.conv_channels, geo.state_length]),
            helper.make_tensor_value_info("present_state", f32, [1, geo.hv, geo.dv, geo.dk]),
        ]

        # Each state-update output must be rejected when state_update_capacity == 0.
        for case, node_outs, extra_graph_out in (
            (
                "conv_update_only",
                ["output", "present_conv", "present_state", "conv_update"],
                helper.make_tensor_value_info("conv_update", f16, [1, 1, geo.conv_channels]),
            ),
            (
                "recurrent_update_only",
                ["output", "present_conv", "present_state", "", "rec_update"],
                helper.make_tensor_value_info("rec_update", f32, [1, geo.hv + geo.key_width + geo.value_width]),
            ),
        ):
            with self.subTest(case=case):
                node = helper.make_node(
                    "GatedDeltaNetMixer",
                    node_inputs,
                    node_outs,
                    domain="com.microsoft",
                    state_length=geo.state_length,
                    state_update_capacity=0,
                )
                graph = helper.make_graph([node], f"invalid_{case}", base_inputs, [*base_outputs, extra_graph_out])
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                )
                model.ir_version = 10
                with self.assertRaisesRegex(Exception, "state_update_capacity > 0"):
                    onnxruntime.InferenceSession(model.SerializeToString(), providers=[_CUDA])

        # Valid node with state_update_capacity > 0 requesting only recurrent_state_update (omitting conv_state_update).
        cap = 2
        cap_width = cap * (geo.hv + geo.key_width + geo.value_width)
        node = helper.make_node(
            "GatedDeltaNetMixer",
            [*node_inputs, "capture_count"],
            ["output", "present_conv", "present_state", "", "rec_update"],
            domain="com.microsoft",
            state_length=geo.state_length,
            state_update_capacity=cap,
        )
        graph = helper.make_graph(
            [node],
            "valid_recurrent_only",
            [*base_inputs, helper.make_tensor_value_info("capture_count", TensorProto.INT32, [1])],
            [*base_outputs, helper.make_tensor_value_info("rec_update", f32, [1, cap_width])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        sess = onnxruntime.InferenceSession(model.SerializeToString(), providers=[_CUDA])
        rng = np.random.default_rng(77)
        feeds = {
            "projected": rng.standard_normal((1, 2, geo.projected_width)).astype(np.float16) * 0.25,
            "gates": rng.standard_normal((1, 2, 2 * geo.hv)).astype(np.float16) * 0.25,
            "conv_weight": rng.standard_normal((geo.conv_channels, 1, geo.kernel_size)).astype(np.float16) * 0.25,
            "past_conv_state": rng.standard_normal((1, geo.conv_channels, geo.state_length)).astype(np.float16) * 0.25,
            "past_recurrent_state": rng.standard_normal((1, geo.hv, geo.dv, geo.dk)).astype(np.float32) * 0.05,
            "a_log": rng.uniform(-1.0, 1.0, (geo.hv,)).astype(np.float32),
            "dt_bias": rng.uniform(-0.5, 0.5, (geo.hv,)).astype(np.float32),
            "norm_weight": rng.uniform(0.5, 1.5, (geo.dv,)).astype(np.float16),
            "capture_count": np.array([2], dtype=np.int32),
        }
        outs = sess.run(None, feeds)
        self.assertEqual(outs[3].shape, (1, cap_width))
        self.assertTrue(np.all(np.isfinite(outs[3])))

    def test_cuda_graph_active_rows_rejects_unsupported_fallback_geometry(self):
        # Head size 64 takes the unfused non-warp-specialized fallback, which cannot cap recurrence to active_rows.
        geo = _Geometry(num_heads_qk=2, num_heads_v=4, head_size=64)
        seq_len, elem_type = 4, TensorProto.FLOAT16
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        model_bytes = _build_model(geo, 1, seq_len, elem_type, 0, True, "sigmoid", False, True, False, fused=True)
        feeds = _make_feeds(geo, 1, seq_len, elem_type, 0, False, True, False, np.random.default_rng(31))

        graph = onnxruntime.InferenceSession(model_bytes, options, providers=[(_CUDA, {"enable_cuda_graph": "1"})])
        word = _cuda_value(np.array([2], dtype=np.int64))
        run_options = onnxruntime.RunOptions()
        run_options.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(word.data_ptr()))
        binding = graph.io_binding()
        device_inputs = {name: _cuda_value(value) for name, value in feeds.items()}
        for name, value in device_inputs.items():
            binding.bind_ortvalue_input(name, value)
        for out in graph.get_outputs():
            binding.bind_output(out.name, "cuda")
        with self.assertRaisesRegex(Exception, "decode_active_rows_ptr"):
            for _ in range(3):
                graph.run_with_iobinding(binding, run_options)


if __name__ == "__main__":
    unittest.main()
