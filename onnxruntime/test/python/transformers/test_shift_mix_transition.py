# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""ShiftMixTransition on CUDA against a NumPy implementation of its schema."""

import contextlib
import ctypes
import functools
import os
import re
import sys
import unittest
from unittest import mock

import numpy as np
import torch
from onnx import TensorProto, helper
from test_gated_delta_net_mixer import _cuda_value, _cuda_value_to_numpy, _has_cuda, _round

import onnxruntime

_EPSILON = 1e-6


def _call_driver(name, *args):
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    if not hasattr(driver, name):
        raise unittest.SkipTest(f"The CUDA driver has no {name}")
    status = getattr(driver, name)(*args)
    if status == 801:  # CUDA_ERROR_NOT_SUPPORTED
        raise unittest.SkipTest(f"The CUDA driver does not support {name} here")
    if status != 0:
        raise RuntimeError(f"{name} failed with CUDA error {status}")


def _cuda_device():
    device = ctypes.c_int()
    _call_driver("cuInit", 0)
    _call_driver("cuDeviceGet", ctypes.byref(device), 0)
    return device


@functools.cache
def _has_cluster_kernel():
    """Whether the device can run the cluster kernel. The provider under test has to be built for this device."""
    major, minor = ctypes.c_int(), ctypes.c_int()
    _call_driver("cuDeviceComputeCapability", ctypes.byref(major), ctypes.byref(minor), _cuda_device())
    return major.value >= 9


def _fused_kernel(rows, hidden, groups):
    """Whether a constant mix_weight takes the fused kernel, which has one thread block per group."""
    if os.environ.get("ORT_SHIFT_MIX_FUSED", "1") == "0":
        return False
    if not (rows <= 16 and groups > 0 and hidden <= 2048 and hidden % groups == 0):
        return False
    width = hidden // groups
    if width > 64 or width % 8 != 0:
        return False
    sms = ctypes.c_int()
    _call_driver("cuDeviceGetAttribute", ctypes.byref(sms), 16, _cuda_device())  # MULTIPROCESSOR_COUNT
    return groups <= sms.value


def _cluster_kernel(rows, hidden, groups):
    """Whether a constant mix_weight takes the cluster kernel when the fused kernel is not used."""
    n = 4 * groups
    if not (1 <= rows <= 8 and 32 <= n <= 2048 and n % 32 == 0 and _has_cluster_kernel()):
        return False
    return any(hidden % (cluster * 16) == 0 and (hidden // cluster // 16 + 7) // 8 <= 6 for cluster in (8, 4))


@contextlib.contextmanager
def _stream_on_two_sms():
    """A stream that is limited to two SMs, on which a cluster of four or eight blocks cannot be launched."""
    device = _cuda_device()
    sms, two_sms = (ctypes.c_uint64 * 18)(), (ctypes.c_uint64 * 18)()  # CUdevResource: 144 opaque bytes
    groups, descriptor, context, stream = ctypes.c_uint(1), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    _call_driver("cuDeviceGetDevResource", device, sms, 1)  # CU_DEV_RESOURCE_TYPE_SM
    # CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING allows a partition too small for clusters.
    _call_driver("cuDevSmResourceSplitByCount", two_sms, ctypes.byref(groups), sms, None, 1, 2)
    _call_driver("cuDevResourceGenerateDesc", ctypes.byref(descriptor), two_sms, 1)
    _call_driver("cuGreenCtxCreate", ctypes.byref(context), descriptor, device, 1)  # CU_GREEN_CTX_DEFAULT_STREAM
    _call_driver("cuGreenCtxStreamCreate", ctypes.byref(stream), context, 1, 0)  # CU_STREAM_NON_BLOCKING
    try:
        yield str(stream.value)
    finally:
        _call_driver("cuStreamDestroy_v2", stream)
        _call_driver("cuGreenCtxDestroy", context)


def _shift(x, block):
    shifted = np.zeros_like(x)
    shifted[1:] = x[:-1]
    shifted[::block] = 0
    return shifted


def _reference(feeds, elem_type, block, epsilon=_EPSILON):
    def rounded(x):
        return _round(x.astype(np.float32), elem_type)

    def mix(x, c0, c1):
        return rounded(rounded(x * c0) + rounded(_shift(x, block) * c1))

    residual = feeds["residual"]
    rows, hidden = residual.shape
    if "block_output" in feeds:
        y = mix(feeds["block_output"], feeds["finish_mix"][:, 0], feeds["finish_mix"][:, 1])
        residual = rounded(residual + y)
    r64 = residual.astype(np.float64)
    exact = r64 / np.sqrt(np.mean(r64 * r64, axis=-1, keepdims=True) + epsilon) * feeds["norm_weight"]
    normed = rounded(exact)
    if "mix_weight" not in feeds:
        return normed, residual, None
    groups = feeds["mix_weight"].shape[1] // 4
    projection = rounded(normed.astype(np.float64) @ feeds["mix_weight"].astype(np.float64))
    c = rounded(projection.reshape(rows, 4, groups, 1) + feeds["base_mix"].reshape(1, 4, groups, hidden // groups))
    c = c.reshape(rows, 4, hidden)
    return mix(normed, c[:, 0], c[:, 1]), residual, c[:, 2:]


def _make_feeds(rng, elem_type, rows, hidden, groups, first=False, last=False):
    def value(*shape, scale=1.0):
        return _round((rng.standard_normal(shape) * scale).astype(np.float32), elem_type)

    feeds = {"residual": value(rows, hidden), "norm_weight": value(hidden)}
    if not first:
        feeds["block_output"] = value(rows, hidden)
        feeds["finish_mix"] = value(rows, 2, hidden)
    if not last:
        feeds["mix_weight"] = value(hidden, 4 * groups, scale=0.02)
        feeds["base_mix"] = value(1, 1, 4, groups, hidden // groups)
    return feeds


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
class TestShiftMixTransition(unittest.TestCase):
    def _session(
        self,
        feeds,
        elem_type,
        block,
        constant_weights,
        outputs=None,
        rows_per_block=None,
        epsilon=_EPSILON,
        **provider_options,
    ):
        """A session that casts the inputs and outputs of the operator from and to float32, and its feeds."""
        names = ["block_output", "finish_mix", "residual", "norm_weight", "mix_weight", "base_mix"]
        while names[-1] not in feeds:
            names.pop()
        if outputs is None:
            outputs = ["output", "residual_out"] + (["finish_mix_out"] if "mix_weight" in feeds else [])
        nodes, inputs, initializers, run_feeds = [], [], [], {}
        for name in names:
            if name not in feeds:
                continue
            value = feeds[name]
            if constant_weights and name in ("norm_weight", "mix_weight", "base_mix"):
                # Exact: the values are already rounded to the element type.
                if elem_type == TensorProto.BFLOAT16:
                    raw = (value.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
                else:
                    raw = value.astype(np.float16).tobytes()
                initializers.append(helper.make_tensor(name, elem_type, value.shape, raw, raw=True))
            else:
                inputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, value.shape))
                nodes.append(helper.make_node("Cast", [name + "_f32"], [name], to=elem_type))
                run_feeds[name + "_f32"] = value
        op_inputs = [name if name in feeds else "" for name in names]
        if rows_per_block is not None:
            op_inputs += [""] * (6 - len(op_inputs)) + ["rows_per_block"]
            inputs.append(helper.make_tensor_value_info("rows_per_block", TensorProto.INT64, [1]))
            run_feeds["rows_per_block"] = np.array([rows_per_block], dtype=np.int64)
        nodes.append(
            helper.make_node(
                "ShiftMixTransition",
                op_inputs,
                outputs,
                domain="com.microsoft",
                block_length=block,
                epsilon=epsilon,
            )
        )
        requested = [name for name in outputs if name]
        nodes += [helper.make_node("Cast", [name], [name + "_f32"], to=TensorProto.FLOAT) for name in requested]
        graph_outputs = [helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, None) for name in requested]
        graph = helper.make_graph(nodes, "shift_mix_transition", inputs, graph_outputs, initializers)
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        session = onnxruntime.InferenceSession(
            model.SerializeToString(), options, providers=[("CUDAExecutionProvider", provider_options)]
        )
        return session, run_feeds

    def _run(self, *args, **kwargs):
        session, run_feeds = self._session(*args, **kwargs)
        return session.run(None, run_feeds)

    @contextlib.contextmanager
    def _expect_projection(self, want):
        """Checks which projection the operator reports: fused, cluster, cuBLAS or None."""
        used = set()

        def record(_severity, _category, _logid, _location, message):
            if match := re.fullmatch(r"ShiftMixTransition: using the (\w+) projection", message):
                used.add(match[1])

        onnxruntime.set_default_logger_callback(record, severity=0)
        try:
            yield
        finally:
            onnxruntime.set_default_logger_severity(2)
            onnxruntime.set_default_logger_callback(None)
        # The CUDA plugin EP keeps the log severity of the time it was registered, so it reports nothing here.
        if not any(device.ep_name == "CUDAExecutionProvider" for device in onnxruntime.get_ep_devices()):
            self.assertEqual(used, {want} if want else set())

    def _check(self, got, want, elem_type):
        np.testing.assert_array_equal(got[1], want[1], err_msg="residual_out")
        # The products are rounded before they are added, so where they cancel a different rounding of the projection
        # shows as one unit in the last place of the products.
        ulp = 2.0**-7 if elem_type == TensorProto.BFLOAT16 else 2.0**-10
        for index, name in enumerate(("output", "residual_out", "finish_mix_out")[: len(got)]):
            atol = ulp * np.abs(want[index]).max()
            np.testing.assert_allclose(got[index], want[index], rtol=0, atol=atol, err_msg=name)

    def test_matches_reference(self):
        rng = np.random.default_rng(0)
        for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            for hidden, groups, rows, block, first, last, constant in (
                (2048, 32, 8, 8, True, False, True),
                (2048, 32, 8, 8, False, False, True),
                (2048, 32, 16, 8, False, False, True),  # two blocks: the shift restarts
                (2048, 32, 16, 16, False, True, True),
                (2048, 32, 8, 8, False, False, False),
                (4096, 32, 8, 8, False, False, True),
                (4096, 32, 16, 8, False, False, True),
                (6656, 416, 8, 8, False, False, True),  # wide (> 4096), falls back to 3-kernel path
                (6656, 416, 16, 16, False, False, True),  # more vectors than the kernels for up to 4096 channels hold
                (8192, 512, 8, 8, False, False, True),  # max width 8192, constant weights
                (8192, 512, 16, 8, False, False, False),  # max width 8192, two blocks, variable weights
                (8192, 32, 8, 8, False, True, True),  # max width 8192, last transition without mix_weight
            ):
                with self.subTest(
                    elem_type=elem_type,
                    hidden=hidden,
                    groups=groups,
                    rows=rows,
                    block=block,
                    first=first,
                    last=last,
                    constant=constant,
                ):
                    feeds = _make_feeds(rng, elem_type, rows, hidden, groups, first, last)
                    fused = constant and _fused_kernel(rows, hidden, groups)
                    cluster = constant and _cluster_kernel(rows, hidden, groups)
                    used = "fused" if fused else "cluster" if cluster else "cuBLAS"
                    with self._expect_projection(None if last else used):
                        got = self._run(feeds, elem_type, block, constant)
                    self._check(got, _reference(feeds, elem_type, block), elem_type)

    def test_prepack_uses_provider_device(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("The prepack device check needs two CUDA devices")
        previous_device = torch.cuda.current_device()
        try:
            torch.cuda.set_device(0)
            feeds = _make_feeds(np.random.default_rng(7), TensorProto.BFLOAT16, 8, 64, 1)
            with self._expect_projection("fused"):
                session, run_feeds = self._session(
                    feeds, TensorProto.BFLOAT16, 8, True, device_id="1"
                )
                self.assertEqual(torch.cuda.current_device(), 0)
                got = session.run(None, run_feeds)
            self._check(got, _reference(feeds, TensorProto.BFLOAT16, 8), TensorProto.BFLOAT16)
        finally:
            torch.cuda.set_device(previous_device)

    def test_fused_toggle_narrow_and_wide(self):
        # Verify narrow (<= 4096) and wide (6656, 8192) channels with constant and variable weights.
        rng = np.random.default_rng(5)
        for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            for hidden, groups, rows, block in (
                (2048, 32, 8, 8),
                (4096, 32, 8, 8),
                (6656, 416, 16, 8),
                (8192, 512, 8, 8),
            ):
                feeds = _make_feeds(rng, elem_type, rows, hidden, groups)
                for constant in (True, False):
                    for fused_env in ("1", "0"):
                        with (
                            self.subTest(
                                elem_type=elem_type,
                                hidden=hidden,
                                groups=groups,
                                constant=constant,
                                fused_env=fused_env,
                            ),
                            mock.patch.dict(os.environ, {"ORT_SHIFT_MIX_FUSED": fused_env}),
                        ):
                            fused = constant and _fused_kernel(rows, hidden, groups)
                            if fused_env == "0" or hidden > 2048 or not constant:
                                self.assertFalse(fused)
                            cluster = constant and _cluster_kernel(rows, hidden, groups)
                            used = "fused" if fused else "cluster" if cluster else "cuBLAS"
                            with self._expect_projection(used):
                                got = self._run(feeds, elem_type, block, constant_weights=constant)
                            self._check(got, _reference(feeds, elem_type, block), elem_type)

    def test_narrow_groups_and_many_rows(self):
        # More than 16 rows, more groups than SMs and a mix_weight that is not constant take the separate kernels.
        rng = np.random.default_rng(3)
        elem_type = TensorProto.BFLOAT16
        for rows, block, hidden, groups in (
            (16, 16, 2048, 128),
            (16, 4, 1536, 96),
            (12, 6, 512, 64),
            (16, 16, 2048, 256),
            (20, 4, 2048, 128),
            (24, 24, 512, 64),
            (48, 6, 512, 64),
        ):
            feeds = _make_feeds(rng, elem_type, rows, hidden, groups)
            for constant in (True, False):
                with self.subTest(rows=rows, block=block, hidden=hidden, groups=groups, constant=constant):
                    fused = constant and _fused_kernel(rows, hidden, groups)
                    with self._expect_projection("fused" if fused else "cuBLAS"):
                        got = self._run(feeds, elem_type, block, constant)
                    self._check(got, _reference(feeds, elem_type, block), elem_type)

    def test_cublas_projection_when_the_cluster_cannot_be_launched(self):
        if not _has_cluster_kernel():
            self.skipTest("The cluster projection needs an SM 9.0 device")
        rng = np.random.default_rng(2)
        with _stream_on_two_sms() as stream:
            for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
                with self.subTest(elem_type=elem_type):
                    feeds = _make_feeds(rng, elem_type, 8, 4096, 32)
                    want = _reference(feeds, elem_type, 8)
                    session, run_feeds = self._session(
                        feeds, elem_type, 8, True, user_compute_stream=stream, enable_cuda_graph="1"
                    )
                    binding = session.io_binding()
                    inputs = {name: _cuda_value(value) for name, value in run_feeds.items()}
                    for name, value in inputs.items():
                        binding.bind_ortvalue_input(name, value)
                    outputs = [_cuda_value(np.zeros_like(value)) for value in want]
                    for output, value in zip(session.get_outputs(), outputs, strict=True):
                        binding.bind_ortvalue_output(output.name, value)
                    # This runs the model before it captures it. The launch fails in the first run; a captured launch
                    # would only fail when the graph is instantiated.
                    with self._expect_projection("cuBLAS"):
                        session.run_with_iobinding(binding)
                    got = [_cuda_value_to_numpy(value, like) for value, like in zip(outputs, want, strict=True)]
                    self._check(got, want, elem_type)
                    del binding, session

    def test_optional_outputs(self):
        rng = np.random.default_rng(3)
        rows, hidden, groups = 8, 512, 8
        shapes = {"output": [rows, hidden], "residual_out": [rows, hidden], "finish_mix_out": [rows, 2, hidden]}
        for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            for first, last in ((False, False), (True, False), (False, True)):
                feeds = _make_feeds(rng, elem_type, rows, hidden, groups, first, last)
                everything = dict(zip(shapes, self._run(feeds, elem_type, rows, True), strict=False))
                for outputs in (("output",), ("output", "", "finish_mix_out")):
                    with self.subTest(elem_type=elem_type, first=first, last=last, outputs=outputs):
                        session, run_feeds = self._session(feeds, elem_type, rows, True, outputs)
                        requested = [name for name in outputs if name]
                        self.assertEqual([o.shape for o in session.get_outputs()], [shapes[name] for name in requested])
                        if last and "finish_mix_out" in outputs:
                            with self.assertRaisesRegex(Exception, "finish_mix_out requires mix_weight"):
                                session.run(None, run_feeds)
                            continue
                        for name, value in zip(requested, session.run(None, run_feeds), strict=True):
                            np.testing.assert_array_equal(value, everything[name], err_msg=name)

    def test_rows_per_block_overrides_the_attribute(self):
        rng = np.random.default_rng(4)
        elem_type = TensorProto.BFLOAT16
        for last in (False, True):  # the last transition of a graph has no mix
            feeds = _make_feeds(rng, elem_type, 8, 512, 8, last=last)
            got = self._run(feeds, elem_type, 16, constant_weights=True, rows_per_block=4)
            want = self._run(feeds, elem_type, 4, constant_weights=True)
            for x, y in zip(got, want, strict=True):
                np.testing.assert_array_equal(x, y)

    def test_nonconstant_rows_per_block_is_rejected_during_cuda_graph_capture(self):
        feeds = _make_feeds(np.random.default_rng(6), TensorProto.BFLOAT16, 8, 64, 1)
        session, run_feeds = self._session(
            feeds, TensorProto.BFLOAT16, 8, True, rows_per_block=4, enable_cuda_graph="1"
        )
        binding = session.io_binding()
        keep = []
        for name, value in run_feeds.items():
            if name == "rows_per_block":
                binding.bind_cpu_input(name, value)
                continue
            ortvalue = onnxruntime.OrtValue.ortvalue_from_numpy(value, "cuda", 0)
            keep.append(ortvalue)
            binding.bind_ortvalue_input(name, ortvalue)
        output_shapes = {
            "output_f32": (8, 64),
            "residual_out_f32": (8, 64),
            "finish_mix_out_f32": (8, 2, 64),
        }
        for name, shape in output_shapes.items():
            ortvalue = onnxruntime.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda", 0)
            keep.append(ortvalue)
            binding.bind_ortvalue_output(name, ortvalue)

        for _ in range(3):
            try:
                session.run_with_iobinding(binding)
            except Exception as error:
                self.assertRegex(str(error), "cannot capture a nonconstant rows_per_block")
                return
        self.fail("CUDA graph capture did not reject the nonconstant rows_per_block input")

    def test_large_norm_weights(self):
        # The normalized row times these weights fits in bfloat16; the row times the weights would overflow float32.
        feeds = {
            "residual": np.full((8, 64), 1024, dtype=np.float32),
            "norm_weight": np.full(64, 2.0**120, dtype=np.float32),
        }
        got = self._run(feeds, TensorProto.BFLOAT16, 8, constant_weights=True)
        np.testing.assert_allclose(got[0], _reference(feeds, TensorProto.BFLOAT16, 8)[0], rtol=2.0**-7)

    def test_fused_projection_normalizes_before_accumulation(self):
        rows, hidden, groups = 8, 64, 1
        mix_weight = np.zeros((hidden, 4), dtype=np.float32)
        mix_weight[:, 2] = 1.0 / hidden
        base_mix = np.zeros((1, 1, 4, groups, hidden), dtype=np.float32)
        for signed in (False, True):
            with self.subTest(signed=signed):
                norm_weight = np.full(hidden, 2.0**120, dtype=np.float32)
                if signed:
                    norm_weight[1::2] *= -1
                feeds = {
                    "residual": np.full((rows, hidden), 1024.0, dtype=np.float32),
                    "norm_weight": norm_weight,
                    "mix_weight": mix_weight,
                    "base_mix": base_mix,
                }
                with (
                    mock.patch.dict(os.environ, {"ORT_SHIFT_MIX_FUSED": "1"}),
                    self._expect_projection("fused"),
                ):
                    got = self._run(feeds, TensorProto.BFLOAT16, rows, constant_weights=True)
                want = _reference(feeds, TensorProto.BFLOAT16, rows)
                self._check(got, want, TensorProto.BFLOAT16)
                if signed:
                    np.testing.assert_array_equal(got[2][:, 0], np.float32(0.0))
                else:
                    np.testing.assert_array_equal(got[2][:, 0], np.float32(2.0**120))

    def test_large_and_small_residuals(self):
        # The squares of these bfloat16 rows overflow or underflow float32. The normalized rows are ordinary.
        rng = np.random.default_rng(4)
        for elem_type, ulp, largest, large, small, smallest in (
            (TensorProto.BFLOAT16, 2.0**-7, 255 * 2.0**120, 2.0**100, 2.0**-100, 2.0**-133),
            (TensorProto.FLOAT16, 2.0**-10, 65504.0, 2.0**10, 2.0**-14, 2.0**-24),
        ):
            for hidden in (64, 2048, 8192):
                x, zero, one = rng.standard_normal(hidden), np.zeros(hidden), np.arange(hidden) == 5
                large_rows = [x, zero, zero + large, x * large, np.copysign(largest, x)]
                large_rows += [np.where(one, value, x) for value in (largest, np.inf, np.nan)]
                small_rows = [x, zero, zero + small, x * small, np.copysign(smallest, x), np.where(one, smallest, zero)]
                for epsilon, rows in ((_EPSILON, large_rows), (_EPSILON, small_rows), (0.0, small_rows)):
                    for first in (True, False):
                        with (
                            self.subTest(elem_type=elem_type, hidden=hidden, epsilon=epsilon, first=first),
                            np.errstate(over="ignore", invalid="ignore"),
                        ):
                            feeds = _make_feeds(rng, elem_type, len(rows), hidden, 0, first, last=True)
                            feeds["residual"] = _round(np.stack(rows).astype(np.float32), elem_type)
                            if not first:
                                feeds["block_output"] = feeds["residual"]
                            # Blocks of one row, so that no row reaches another one through the shift.
                            got = self._run(feeds, elem_type, 1, constant_weights=True, epsilon=epsilon)
                            want = _reference(feeds, elem_type, 1, epsilon=epsilon)
                            np.testing.assert_array_equal(got[1], want[1], err_msg="residual_out")
                            np.testing.assert_allclose(got[0], want[0], rtol=ulp, atol=smallest, err_msg="output")

        # Also check bf16 square overflow on the fused 2-kernel path (FinishKernel + NormMixKernel).
        hidden, groups, rows = 2048, 32, 8
        feeds = _make_feeds(rng, TensorProto.BFLOAT16, rows, hidden, groups, first=True, last=False)
        feeds["residual"] = _round(
            (rng.standard_normal((rows, hidden)) * 2.0**100).astype(np.float32), TensorProto.BFLOAT16
        )
        fused = _fused_kernel(rows, hidden, groups)
        got = self._run(feeds, TensorProto.BFLOAT16, 1, constant_weights=True)
        self._check(got, _reference(feeds, TensorProto.BFLOAT16, 1), TensorProto.BFLOAT16)

    def test_tensors_at_an_element_offset(self):
        # The kernels read and write 16 bytes at a time, which needs aligned tensors. Others must give the same bits. This
        # does not include mix_weight: cuBLAS selects its kernel by the alignment of the weights.
        rng = np.random.default_rng(1)
        rows, hidden, groups = 8, 512, 8
        names = ("block_output", "finish_mix", "residual", "norm_weight", "mix_weight", "base_mix")
        shapes = ((rows, hidden), (rows, 2, hidden), (rows, hidden), (hidden,), (hidden, 4 * groups), (4, hidden))
        feeds = {
            name: (rng.standard_normal(shape) * (0.02 if name == "mix_weight" else 1)).astype(np.float16)
            for name, shape in zip(names, shapes, strict=True)
        }
        outputs = {"output": (rows, hidden), "residual_out": (rows, hidden), "finish_mix_out": (rows, 2, hidden)}
        node = helper.make_node(
            "ShiftMixTransition", names, list(outputs), domain="com.microsoft", block_length=rows, epsilon=_EPSILON
        )
        graph = helper.make_graph(
            [node],
            "shift_mix_transition_at_an_offset",
            [helper.make_tensor_value_info(name, TensorProto.FLOAT16, value.shape) for name, value in feeds.items()],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape) for name, shape in outputs.items()],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])

        def run(offset):
            binding = session.io_binding()
            buffers = {}
            for name, value in feeds.items():
                start = 0 if name == "mix_weight" else offset
                buffers[name] = _cuda_value(np.concatenate([np.zeros(start, np.float16), value.ravel()]))
                binding.bind_input(name, "cuda", 0, np.float16, value.shape, buffers[name].data_ptr() + 2 * start)
            for name, shape in outputs.items():
                buffers[name] = _cuda_value(np.zeros(offset + int(np.prod(shape)), np.float16))
                binding.bind_output(name, "cuda", 0, np.float16, shape, buffers[name].data_ptr() + 2 * offset)
            session.run_with_iobinding(binding)
            return [
                _cuda_value_to_numpy(buffers[name], np.zeros(offset + int(np.prod(shape)), np.float16))[offset:]
                for name, shape in outputs.items()
            ]

        for name, got, want in zip(outputs, run(1), run(0), strict=True):
            self.assertGreater(np.abs(want).max(), 0)
            np.testing.assert_array_equal(got, want, err_msg=name)

    def test_unaligned_tensors_with_constant_weights_use_fused_projection(self):
        rng = np.random.default_rng(2)
        rows, hidden, groups = 8, 64, 1
        feeds = _make_feeds(rng, TensorProto.FLOAT16, rows, hidden, groups)
        weight_names = ("norm_weight", "mix_weight", "base_mix")
        input_names = ("block_output", "finish_mix", "residual")
        output_shapes = {
            "output": (rows, hidden),
            "residual_out": (rows, hidden),
            "finish_mix_out": (rows, 2, hidden),
        }
        node = helper.make_node(
            "ShiftMixTransition",
            ("block_output", "finish_mix", "residual", *weight_names),
            list(output_shapes),
            domain="com.microsoft",
            block_length=rows,
            epsilon=_EPSILON,
        )
        initializers = [
            helper.make_tensor(name, TensorProto.FLOAT16, feeds[name].shape, feeds[name].ravel().tolist())
            for name in weight_names
        ]
        graph = helper.make_graph(
            [node],
            "shift_mix_transition_unaligned_constant_weights",
            [
                helper.make_tensor_value_info(name, TensorProto.FLOAT16, feeds[name].shape)
                for name in input_names
            ],
            [
                helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)
                for name, shape in output_shapes.items()
            ],
            initializer=initializers,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])

        binding = session.io_binding()
        buffers = {}
        offset = 1
        for name in input_names:
            value = feeds[name]
            buffers[name] = _cuda_value(np.concatenate([np.zeros(offset, np.float16), value.ravel()]))
            pointer = buffers[name].data_ptr() + 2 * offset
            self.assertNotEqual(pointer % 16, 0)
            binding.bind_input(name, "cuda", 0, np.float16, value.shape, pointer)
        for name, shape in output_shapes.items():
            buffers[name] = _cuda_value(np.zeros(offset + int(np.prod(shape)), np.float16))
            binding.bind_output(name, "cuda", 0, np.float16, shape, buffers[name].data_ptr() + 2 * offset)

        with self._expect_projection("fused"):
            session.run_with_iobinding(binding)
        got = [
            _cuda_value_to_numpy(buffers[name], np.zeros(offset + int(np.prod(shape)), np.float16))[
                offset:
            ].reshape(shape)
            for name, shape in output_shapes.items()
        ]
        self._check(got, _reference(feeds, TensorProto.FLOAT16, rows), TensorProto.FLOAT16)


if __name__ == "__main__":
    unittest.main()
