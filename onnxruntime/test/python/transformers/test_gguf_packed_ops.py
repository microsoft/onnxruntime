# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import contextlib
import ctypes
import gc
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from onnx import TensorProto, helper, numpy_helper

import onnxruntime as ort

GGUF_TYPES_INFO = [
    (0, 1, 4),
    (1, 1, 2),
    (2, 32, 18),
    (6, 32, 22),
    (8, 32, 34),
    (11, 256, 110),
    (12, 256, 144),
    (13, 256, 176),
    (14, 256, 210),
    (16, 256, 66),
    (17, 256, 74),
    (18, 256, 98),
    (19, 256, 50),
    (20, 32, 18),
    (21, 256, 110),
    (22, 256, 82),
    (23, 256, 136),
    (30, 1, 2),
    (42, 64, 18),
]


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return (((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def _round_to_dtype(arr, dtype):
    if dtype == TensorProto.BFLOAT16:
        return _bf16_u16_to_f32(_f32_to_bf16_u16(arr))
    return arr.astype(np.float16).astype(np.float32)


def _run_cuda_mode_subprocesses(test_name, switches):
    results = {}
    with tempfile.TemporaryDirectory() as work_dir:
        for value in ("0", "1"):
            output_path = os.path.join(work_dir, f"{value}.npz")
            env = os.environ.copy()
            env.update(dict.fromkeys(switches, value))
            env["_ORT_PACKED_TEST_OUTPUT"] = output_path
            subprocess.run([sys.executable, __file__, test_name], env=env, check=True)
            with np.load(output_path) as outputs:
                results[value] = {key: outputs[key] for key in outputs.files}
    return results["0"], results["1"]


def _cuda_compute_capability():
    driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")

    def check(status):
        if status != 0:
            raise RuntimeError(f"Cannot query CUDA compute capability (CUDA driver error {status})")

    device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    check(driver.cuInit(0))
    check(driver.cuDeviceGet(ctypes.byref(device), 0))
    check(driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device))
    return major.value, minor.value


def _cuda_bf16_supported():
    return _cuda_compute_capability()[0] >= 8


def _cuda_provider_has_sm90_wgmma():
    if sys.platform == "win32":
        return False
    paths = set()
    try:
        with open("/proc/self/maps", encoding="utf-8") as maps_file:
            for line in maps_file:
                parts = line.split()
                if len(parts) >= 6 and parts[-1].endswith(".so") and "onnxruntime" in parts[-1]:
                    paths.add(parts[-1])
    except OSError:
        return False
    required_symbols = (
        b"MatMulPackedBf16Sm90WgmmaKernel",
        b"MoEPackedFc1SwiGLUSm90WgmmaKernel",
        b"MoEPackedFc2Sm90WgmmaKernel",
    )
    for path in paths:
        try:
            with open(path, "rb") as binary:
                data = binary.read()
        except OSError:
            continue
        if all(sym in data for sym in required_symbols):
            try:
                res = subprocess.run(
                    ["cuobjdump", "--list-elf", path],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                if res.returncode == 0:
                    return "sm_90a" in res.stdout
            except (OSError, subprocess.TimeoutExpired):
                # Fall back to symbol check when cuobjdump is absent or slow.
                return True
            return True
    return False


def _profile_cuda_kernels(model, feeds, allow_unrounded_gemv=None):
    with tempfile.TemporaryDirectory() as directory:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(directory) / "packed_prof")
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        if allow_unrounded_gemv is not None:
            options.add_session_config_entry("ep.cuda.matmul_packed_allow_unrounded_gemv", allow_unrounded_gemv)
        session = ort.InferenceSession(
            model.SerializeToString(), sess_options=options, providers=["CUDAExecutionProvider"]
        )
        session.disable_fallback()
        out = session.run(None, feeds)[0]
        events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))
        names = [event["name"] for event in events if "block_x" in event.get("args", {})]
        return out, names


class _CuMemLocation(ctypes.Structure):
    _fields_ = (("type", ctypes.c_int), ("id", ctypes.c_int))


class _CuMemAllocationProp(ctypes.Structure):
    _fields_ = (
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CuMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_ubyte * 64),
    )


def _cuda_vmm_supported(dev_id: int = 0) -> bool:
    try:
        driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        driver.cuInit.argtypes = [ctypes.c_uint]
        driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        driver.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        driver.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        driver.cuDevicePrimaryCtxRelease.argtypes = [ctypes.c_int]
        driver.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        driver.cuMemGetAllocationGranularity.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(_CuMemAllocationProp),
            ctypes.c_int,
        ]
        driver.cuMemCreate.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.POINTER(_CuMemAllocationProp),
            ctypes.c_ulonglong,
        ]
        driver.cuMemRelease.argtypes = [ctypes.c_uint64]
        if driver.cuInit(0) != 0:
            return False
        device, supported = ctypes.c_int(), ctypes.c_int()
        if driver.cuDeviceGet(ctypes.byref(device), dev_id) != 0:
            return False
        # CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
        if driver.cuDeviceGetAttribute(ctypes.byref(supported), 102, device) != 0 or supported.value == 0:
            return False
        ctx = ctypes.c_void_p()
        if driver.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), device) != 0:
            return False
        try:
            if driver.cuCtxSetCurrent(ctx) != 0:
                return False
            prop = _CuMemAllocationProp()
            prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
            prop.requestedHandleTypes = 0  # CU_MEM_HANDLE_TYPE_NONE
            prop.location.type = 1  # CU_MEM_LOCATION_TYPE_DEVICE
            prop.location.id = dev_id
            gran = ctypes.c_size_t()
            if driver.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0) != 0 or gran.value == 0:
                return False
            handle = ctypes.c_uint64()
            if driver.cuMemCreate(ctypes.byref(handle), gran.value, ctypes.byref(prop), 0) != 0:
                return False
            driver.cuMemRelease(handle)
            return True
        finally:
            driver.cuDevicePrimaryCtxRelease(device)
    except (OSError, AttributeError):
        return False


def _activation_storage(values, dtype):
    if dtype == TensorProto.BFLOAT16:
        return _f32_to_bf16_u16(values)
    return np.ascontiguousarray(values, dtype=np.float16)


class _CudaDriverBuffer:
    _driver = None

    @classmethod
    def _drv(cls):
        if cls._driver is None:
            cls._driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
            cls._driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            cls._driver.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
            cls._driver.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
            cls._driver.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
            cls._driver.cuMemFree_v2.argtypes = [ctypes.c_uint64]
            cls._driver.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
            cls._driver.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        return cls._driver

    @classmethod
    def set_device(cls, dev_id: int = 0):
        drv = cls._drv()
        dev = ctypes.c_int(0)
        ctx = ctypes.c_void_p(0)
        drv.cuDeviceGet(ctypes.byref(dev), int(dev_id))
        drv.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value)
        drv.cuCtxSetCurrent(ctx)

    def __init__(self, nbytes: int, dev_id: int = 0):
        self.set_device(dev_id)
        self.dev_id = int(dev_id)
        self.nbytes = max(1, int(nbytes))
        self.ptr = ctypes.c_uint64(0)
        status = self._drv().cuMemAlloc_v2(ctypes.byref(self.ptr), self.nbytes)
        if status != 0:
            raise RuntimeError(f"cuMemAlloc_v2 failed with error {status}")

    def copy_from_numpy(self, arr: np.ndarray):
        self.set_device(self.dev_id)
        contig = np.ascontiguousarray(arr)
        status = self._drv().cuMemcpyHtoD_v2(self.ptr, contig.ctypes.data, contig.nbytes)
        if status != 0:
            raise RuntimeError(f"cuMemcpyHtoD_v2 failed with error {status}")

    def to_numpy_u8(self) -> np.ndarray:
        self.set_device(self.dev_id)
        out = np.empty(self.nbytes, dtype=np.uint8)
        status = self._drv().cuMemcpyDtoH_v2(out.ctypes.data, self.ptr, self.nbytes)
        if status != 0:
            raise RuntimeError(f"cuMemcpyDtoH_v2 failed with error {status}")
        return out

    @classmethod
    def sync(cls):
        cls._drv().cuCtxSynchronize()

    def data_ptr(self) -> int:
        return int(self.ptr.value)

    def __del__(self):
        if getattr(self, "ptr", None) and self.ptr.value:
            self.set_device(getattr(self, "dev_id", 0))
            self._drv().cuMemFree_v2(self.ptr)
            self.ptr.value = 0


def _run_cuda_bound(session, inputs, output_shape, output_dtype, output_offset=2, *, output_name="Y"):
    binding = session.io_binding()
    owners = []
    item_size = 4 if output_dtype == TensorProto.FLOAT else 2
    output_nbytes = output_offset + int(np.prod(output_shape)) * item_size
    try:
        for name, (dtype, values, offset) in inputs.items():
            storage = np.concatenate(
                (np.zeros(offset, dtype=np.uint8), np.ascontiguousarray(values).view(np.uint8).ravel())
            )
            owner = ort.OrtValue.ortvalue_from_numpy(storage, "cuda", 0)
            owners.append(owner)
            binding.bind_input(name, "cuda", 0, dtype, values.shape, owner.data_ptr() + offset)
        output_storage = ort.OrtValue.ortvalue_from_numpy(np.zeros(output_nbytes, dtype=np.uint8), "cuda", 0)
        binding.bind_output(
            output_name, "cuda", 0, output_dtype, output_shape, output_storage.data_ptr() + output_offset
        )
        binding.synchronize_inputs()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        raw = output_storage.numpy()[output_offset:]
    except RuntimeError:
        mem_infos = session.get_input_memory_infos()
        dev_id = mem_infos[0].device_id if mem_infos else 0
        for name, (dtype, values, offset) in inputs.items():
            storage = np.concatenate(
                (np.zeros(offset, dtype=np.uint8), np.ascontiguousarray(values).view(np.uint8).ravel())
            )
            owner = _CudaDriverBuffer(storage.nbytes, dev_id)
            owner.copy_from_numpy(storage)
            owners.append(owner)
            binding.bind_input(name, "cuda", dev_id, dtype, values.shape, owner.data_ptr() + offset)
        output_storage = _CudaDriverBuffer(output_nbytes, dev_id)
        output_storage.copy_from_numpy(np.zeros(output_nbytes, dtype=np.uint8))
        binding.bind_output(
            output_name, "cuda", dev_id, output_dtype, output_shape, output_storage.data_ptr() + output_offset
        )
        _CudaDriverBuffer.sync()
        session.run_with_iobinding(binding)
        _CudaDriverBuffer.sync()
        raw = output_storage.to_numpy_u8()[output_offset:]
    if output_dtype == TensorProto.BFLOAT16:
        return _bf16_u16_to_f32(raw.view(np.uint16)).reshape(output_shape)
    return (
        raw.view(np.float32 if output_dtype == TensorProto.FLOAT else np.float16)
        .reshape(output_shape)
        .astype(np.float32)
    )


def _session(model, provider, allow_unrounded_gemv=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    if provider == "CUDAExecutionProvider":
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if allow_unrounded_gemv is not None:
        options.add_session_config_entry("ep.cuda.matmul_packed_allow_unrounded_gemv", allow_unrounded_gemv)
    session = ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=[provider])
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError(f"Required provider {provider} was not initialized")
    return session


def _model(nodes, inputs, outputs):
    return helper.make_model(
        helper.make_graph(nodes, "packed_ops", inputs, outputs),
        opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)],
    )


def _mamba2_verify_model(heads, groups, slots, include_readout=False):
    di = heads * 64
    channels = di + 2 * groups * 128
    stride = di + channels + heads
    return _model(
        [
            helper.make_node("Cast", ["proj_f"], ["proj"], to=int(TensorProto.BFLOAT16)),
            helper.make_node("Cast", ["conv_in_f"], ["conv_in"], to=int(TensorProto.BFLOAT16)),
            helper.make_node("Cast", ["cw_f"], ["cw"], to=int(TensorProto.BFLOAT16)),
            helper.make_node("Cast", ["cb_f"], ["cb"], to=int(TensorProto.BFLOAT16)),
            helper.make_node(
                "Mamba2Verify",
                ["proj", "conv_in", "ssm_in", "cw", "cb", "dt_bias", "A_neg", "D", "norm_w", "state_row"],
                ["Y_bf16", "conv_out_bf16", "ssm_out"] + (["", "readout"] if include_readout else []),
                domain="com.microsoft",
                heads=heads,
                n_groups=groups,
                time_step_min=0.001,
            ),
            helper.make_node("Cast", ["Y_bf16"], ["Y"], to=int(TensorProto.FLOAT)),
            helper.make_node("Cast", ["conv_out_bf16"], ["conv_out"], to=int(TensorProto.FLOAT)),
        ],
        [
            helper.make_tensor_value_info("proj_f", TensorProto.FLOAT, ["R", stride]),
            helper.make_tensor_value_info("conv_in_f", TensorProto.FLOAT, [slots, channels, 3]),
            helper.make_tensor_value_info("ssm_in", TensorProto.FLOAT, [slots, heads, 128, 64]),
            helper.make_tensor_value_info("cw_f", TensorProto.FLOAT, [channels, 4]),
            helper.make_tensor_value_info("cb_f", TensorProto.FLOAT, [channels]),
            helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [heads]),
            helper.make_tensor_value_info("A_neg", TensorProto.FLOAT, [heads]),
            helper.make_tensor_value_info("D", TensorProto.FLOAT, [heads]),
            helper.make_tensor_value_info("norm_w", TensorProto.FLOAT, [di]),
            helper.make_tensor_value_info("state_row", TensorProto.INT32, [1]),
        ],
        [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["R", di]),
            helper.make_tensor_value_info("conv_out", TensorProto.FLOAT, [slots, channels, 3]),
            helper.make_tensor_value_info("ssm_out", TensorProto.FLOAT, [slots, heads, 128, 64]),
        ]
        + ([helper.make_tensor_value_info("readout", TensorProto.FLOAT, ["R", di])] if include_readout else []),
    )


def _mamba2_verify_batched_model(heads, groups, slots):
    di = heads * 64
    channels = di + 2 * groups * 128
    stride = di + channels + heads
    return _model(
        [
            helper.make_node("Cast", ["proj_f"], ["proj"], to=int(TensorProto.BFLOAT16)),
            helper.make_node("Cast", ["conv_in_f"], ["conv_in"], to=int(TensorProto.BFLOAT16)),
            helper.make_node("Cast", ["cw_f"], ["cw"], to=int(TensorProto.BFLOAT16)),
            helper.make_node("Cast", ["cb_f"], ["cb"], to=int(TensorProto.BFLOAT16)),
            helper.make_node(
                "Mamba2Verify",
                [
                    "proj",
                    "conv_in",
                    "ssm_in",
                    "cw",
                    "cb",
                    "dt_bias",
                    "A_neg",
                    "D",
                    "norm_w",
                    "state_row",
                    "cu_seqlens",
                    "state_slots",
                ],
                ["Y_bf16", "conv_out_bf16", "ssm_out", "xbc_bf16", "readout"],
                domain="com.microsoft",
                heads=heads,
                n_groups=groups,
                time_step_min=0.001,
            ),
            helper.make_node("Cast", ["Y_bf16"], ["Y"], to=int(TensorProto.FLOAT)),
            helper.make_node("Cast", ["conv_out_bf16"], ["conv_out"], to=int(TensorProto.FLOAT)),
            helper.make_node("Cast", ["xbc_bf16"], ["xbc"], to=int(TensorProto.FLOAT)),
        ],
        [
            helper.make_tensor_value_info("proj_f", TensorProto.FLOAT, ["R", stride]),
            helper.make_tensor_value_info("conv_in_f", TensorProto.FLOAT, ["num_banks", slots, channels, 3]),
            helper.make_tensor_value_info("ssm_in", TensorProto.FLOAT, ["num_banks", slots, heads, 128, 64]),
            helper.make_tensor_value_info("cw_f", TensorProto.FLOAT, [channels, 4]),
            helper.make_tensor_value_info("cb_f", TensorProto.FLOAT, [channels]),
            helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [heads]),
            helper.make_tensor_value_info("A_neg", TensorProto.FLOAT, [heads]),
            helper.make_tensor_value_info("D", TensorProto.FLOAT, [heads]),
            helper.make_tensor_value_info("norm_w", TensorProto.FLOAT, [di]),
            helper.make_tensor_value_info("state_row", TensorProto.INT32, ["B"]),
            helper.make_tensor_value_info("cu_seqlens", TensorProto.INT32, ["B_plus_1"]),
            helper.make_tensor_value_info("state_slots", TensorProto.INT32, ["B"]),
        ],
        [
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["R", di]),
            helper.make_tensor_value_info("conv_out", TensorProto.FLOAT, ["num_banks", slots, channels, 3]),
            helper.make_tensor_value_info("ssm_out", TensorProto.FLOAT, ["num_banks", slots, heads, 128, 64]),
            helper.make_tensor_value_info("xbc", TensorProto.FLOAT, ["R", channels]),
            helper.make_tensor_value_info("readout", TensorProto.FLOAT, ["R", di]),
        ],
    )


def _gather_model(vocab, k, row_bytes, gtype, dtype=TensorProto.FLOAT, index_type=TensorProto.INT64):
    return _model(
        [
            helper.make_node(
                "GatherPacked",
                ["W", "I"],
                ["Y_typed"],
                domain="com.microsoft",
                K=k,
                packed_type=gtype,
                output_dtype=int(dtype),
            ),
            helper.make_node("Cast", ["Y_typed"], ["Y"], to=int(TensorProto.FLOAT)),
        ],
        [
            helper.make_tensor_value_info("W", TensorProto.UINT8, [vocab, row_bytes]),
            helper.make_tensor_value_info("I", index_type, ["rows"]),
        ],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["rows", k])],
    )


def _dequantize_weights(raw, k, gtype):
    rows = raw.reshape(-1, raw.shape[-1])
    session = _session(_gather_model(rows.shape[0], k, rows.shape[1], gtype), "CPUExecutionProvider")
    result = session.run(None, {"W": rows, "I": np.arange(rows.shape[0], dtype=np.int64)})[0]
    return result.reshape(*raw.shape[:-1], k)


def _matmul_model(k, n, row_bytes, gtype, dtype=TensorProto.BFLOAT16, *, activation="none"):
    return _model(
        [
            helper.make_node("Cast", ["A_f32"], ["A_typed"], to=int(dtype)),
            helper.make_node(
                "MatMulPacked",
                ["A_typed", "B"],
                ["Y_typed"],
                domain="com.microsoft",
                K=k,
                N=n,
                packed_type=gtype,
                activation_type=activation,
            ),
            helper.make_node("Cast", ["Y_typed"], ["Y_f32"], to=int(TensorProto.FLOAT)),
        ],
        [
            helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
            helper.make_tensor_value_info("B", TensorProto.UINT8, [n, row_bytes]),
        ],
        [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", n])],
    )


def _bound_matmul_model(k, n, row_bytes, gtype, dtype):
    return _model(
        [
            helper.make_node(
                "MatMulPacked",
                ["A", "B"],
                ["Y"],
                domain="com.microsoft",
                K=k,
                N=n,
                packed_type=gtype,
            )
        ],
        [
            helper.make_tensor_value_info("A", dtype, ["M", k]),
            helper.make_tensor_value_info("B", TensorProto.UINT8, [n, row_bytes]),
        ],
        [helper.make_tensor_value_info("Y", dtype, ["M", n])],
    )


def _nvfp4_reference(raw, k):
    # NVFP4 stores four UE4M3 scales followed by four groups of eight
    # low/high-nibble pairs per 64 values. Valid scales have bit 7 clear.
    blocks = raw.reshape(-1, k // 64, 36)
    scales = blocks[..., :4].astype(np.int32)
    exponent, fraction = scales >> 3, scales & 7
    decoded = np.where(
        exponent == 0,
        np.ldexp(fraction.astype(np.float32), -9),
        np.ldexp(1.0 + fraction.astype(np.float32) / 8.0, exponent - 7),
    )
    decoded = np.where(scales == 0x7F, 0.0, decoded)
    pairs = blocks[..., 4:].reshape(-1, k // 64, 4, 8)
    codes = np.concatenate((pairs & 15, pairs >> 4), axis=-1)
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    return (decoded[..., None] * values[codes]).reshape(-1, k).astype(np.float32)


def _nvfp4_quantize_reference(values):
    values = np.asarray(values, dtype=np.float32)
    amax = np.max(np.abs(values))
    if amax == 0:
        return values.copy()

    scale_codes = np.arange(127, dtype=np.int32)
    exponent, fraction = scale_codes >> 3, scale_codes & 7
    scale_values = np.where(
        exponent == 0,
        np.ldexp(fraction.astype(np.float32), -9),
        np.ldexp(1.0 + fraction.astype(np.float32) / 8.0, exponent - 7),
    ).astype(np.float32)
    fp4_values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)

    def nearest(x, table):
        hi = np.minimum(np.searchsorted(table, x), len(table) - 1)
        lo = np.maximum(hi - 1, 0)
        low_error, high_error = x - table[lo], table[hi] - x
        return np.where((low_error < high_error) | ((low_error == high_error) & ((lo & 1) == 0)), lo, hi)

    outer = amax * np.float32(1.0 / 1536.0)
    encode_scale = np.float32(1536.0 / amax)
    blocks = values.reshape(-1, 16)
    block_max = np.max(np.abs(blocks), axis=1)
    candidates = []
    # Four-over-six chooses the lower L1-error encoding for each 16-value group.
    for divisor in (6, 4):
        scale = scale_values[
            nearest(np.minimum(block_max * encode_scale * np.float32(1.0 / divisor), 448), scale_values)
        ]
        scale *= outer
        safe_scale = np.where(scale > 0, scale, 1)
        codes = nearest(np.abs(blocks) * (np.float32(1.0) / safe_scale[:, None]), fp4_values)
        decoded = np.copysign(fp4_values[codes] * scale[:, None], blocks)
        candidates.append((decoded, np.sum(np.abs(decoded - blocks), axis=1)))
    return np.where((candidates[1][1] < candidates[0][1])[:, None], candidates[1][0], candidates[0][0]).reshape(
        values.shape
    )


def _nvfp4_situ_reference(x, logits, bias, gate, up, down, gate_scales, down_scales, top_k, quantized):
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    experts = np.argsort(-(probabilities + bias), kind="stable")[:top_k]
    scales = probabilities[experts] / probabilities[experts].sum() * 8.0
    x = _nvfp4_quantize_reference(x) if quantized else x
    result = np.zeros_like(x)
    for expert, scale in zip(experts, scales, strict=True):
        g = _round_to_dtype(_nvfp4_reference(gate[expert], x.size) @ x * gate_scales[expert], TensorProto.BFLOAT16)
        u = _round_to_dtype(_nvfp4_reference(up[expert], x.size) @ x * gate_scales[expert], TensorProto.BFLOAT16)
        activation = _round_to_dtype(
            4.0 * np.tanh(g / 4.0) / (1.0 + np.exp(-g)) * 25.0 * np.tanh(u / 25.0), TensorProto.BFLOAT16
        )
        if quantized:
            activation = _nvfp4_quantize_reference(activation)
        expert_output = _round_to_dtype(
            _nvfp4_reference(down[expert], activation.size) @ activation * down_scales[expert], TensorProto.BFLOAT16
        )
        result += scale * expert_output
    return _round_to_dtype(result, TensorProto.BFLOAT16)


def _moe_model(num_experts, hidden_size, inter_size, top_k, dtype, types, row_bytes, normalize):
    return _model(
        [
            helper.make_node("Cast", ["X_f32"], ["X"], to=int(dtype)),
            helper.make_node("Cast", ["R_f32"], ["R"], to=int(dtype)),
            helper.make_node(
                "MoEPacked",
                ["X", "R", "G", "U", "D"],
                ["Y"],
                domain="com.microsoft",
                k=top_k,
                normalize_routing_weights=int(normalize),
                activation_type="swiglu",
                gate_type=types[0],
                up_type=types[1],
                down_type=types[2],
            ),
            helper.make_node("Cast", ["Y"], ["Y_f32"], to=int(TensorProto.FLOAT)),
        ],
        [
            helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden_size]),
            helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, ["M", num_experts]),
            helper.make_tensor_value_info("G", TensorProto.UINT8, [num_experts, inter_size, row_bytes[0]]),
            helper.make_tensor_value_info("U", TensorProto.UINT8, [num_experts, inter_size, row_bytes[1]]),
            helper.make_tensor_value_info("D", TensorProto.UINT8, [num_experts, hidden_size, row_bytes[2]]),
        ],
        [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", hidden_size])],
    )


def _moe_reference(x, logits, gate, up, down, top_k, dtype, normalize, round_weights=None):
    # BF16 CUDA kernels round dequantized weights to BF16 for the MMA; the CPU cold-expert kernels keep them in FP32.
    if round_weights is None:
        round_weights = dtype == TensorProto.BFLOAT16
    x = _round_to_dtype(x, dtype)
    logits = _round_to_dtype(logits, dtype)
    if round_weights:
        gate, up, down = (_round_to_dtype(w, dtype) for w in (gate, up, down))
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    # Equal logits route to the lower expert index.
    experts = np.argsort(-logits, axis=1, kind="stable")[:, :top_k]
    scales = np.take_along_axis(probabilities, experts, axis=1)
    if normalize:
        scales /= scales.sum(axis=1, keepdims=True)
    result = np.zeros_like(x)
    for row in range(x.shape[0]):
        for rank, expert in enumerate(experts[row]):
            g = _round_to_dtype(x[row] @ gate[expert].T, dtype)
            u = _round_to_dtype(x[row] @ up[expert].T, dtype)
            activation = _round_to_dtype(u * (g / (1.0 + np.exp(-g))), dtype)
            expert_output = _round_to_dtype(activation @ down[expert].T, dtype)
            result[row] += scales[row, rank] * expert_output
    return _round_to_dtype(result, dtype)


def _make_synthetic_gguf_rows(
    rng: np.random.Generator, rows: int, k: int, gtype: int, bel: int, bbytes: int, quant_scale: float = 2**-7
) -> np.ndarray:
    row_bytes = (k // bel) * bbytes
    if gtype == 0:
        return (rng.standard_normal((rows, k), dtype=np.float32) * 0.1).view(np.uint8).reshape(rows, row_bytes)
    if gtype == 1:
        return (rng.standard_normal((rows, k)) * 0.1).astype(np.float16).view(np.uint8).reshape(rows, row_bytes)
    if gtype == 30:
        return _f32_to_bf16_u16(rng.standard_normal((rows, k)) * 0.1).view(np.uint8).reshape(rows, row_bytes)

    raw = rng.integers(0, 256, size=(rows, row_bytes), dtype=np.uint8)
    scale_bytes = np.array([quant_scale], dtype="<f2").view(np.uint8)
    min_bytes = np.array([quant_scale * 0.5], dtype="<f2").view(np.uint8)
    for r in range(rows):
        for b in range(k // bel):
            scale_off = {11: 108, 14: 208, 143: 26}.get(gtype, 0)
            off = b * bbytes + scale_off
            raw[r, off : off + 2] = scale_bytes
            if gtype in (12, 13):
                raw[r, off + 2 : off + 4] = min_bytes
    return raw


class TestGatherPackedKnownAnswers(unittest.TestCase):
    def test_iq_high_codebook_indices_signs_and_scales(self):
        # Independent gguf-py answers from llama.cpp 970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc.
        cases = [
            (
                16,
                bytes.fromhex("0038") + bytes.fromhex("fffec08055d53f90") * 8,
                [
                    -9.5,
                    29.6875,
                    -9.5,
                    9.5,
                    -29.6875,
                    51.0625,
                    -51.0625,
                    51.0625,
                    9.5,
                    -9.5,
                    29.6875,
                    -29.6875,
                    9.5,
                    -51.0625,
                    51.0625,
                    -51.0625,
                    -29.6875,
                    -51.0625,
                    -29.6875,
                    -9.5,
                    -9.5,
                    -51.0625,
                    -29.6875,
                    -29.6875,
                    -9.5,
                    51.0625,
                    9.5,
                    9.5,
                    9.5,
                    51.0625,
                    51.0625,
                    -9.5,
                ],
            ),
            (
                17,
                bytes.fromhex("0038") + bytes.fromhex("ffabfe5580ff0003") * 8 + bytes([0xB6]) * 8,
                [
                    -34.9375,
                    34.9375,
                    -34.9375,
                    34.9375,
                    -34.9375,
                    34.9375,
                    -34.9375,
                    34.9375,
                    20.3125,
                    -6.5,
                    20.3125,
                    -34.9375,
                    34.9375,
                    -34.9375,
                    34.9375,
                    -34.9375,
                    -11.5,
                    -11.5,
                    -11.5,
                    -11.5,
                    -35.9375,
                    -11.5,
                    -61.8125,
                    -35.9375,
                    -61.8125,
                    35.9375,
                    11.5,
                    11.5,
                    11.5,
                    11.5,
                    11.5,
                    -35.9375,
                ],
            ),
            (
                22,
                bytes.fromhex("0038")
                + bytes.fromhex("fffe0000") * 8
                + bytes.fromhex("a55aff81") * 8
                + bytes([0xBF]) * 8
                + bytes([0xB6]) * 8,
                [
                    -34.9375,
                    34.9375,
                    -34.9375,
                    34.9375,
                    34.9375,
                    -34.9375,
                    34.9375,
                    -34.9375,
                    6.5,
                    -34.9375,
                    6.5,
                    -34.9375,
                    -34.9375,
                    34.9375,
                    -34.9375,
                    34.9375,
                    -11.5,
                    -61.8125,
                    -11.5,
                    -35.9375,
                    -11.5,
                    -11.5,
                    -61.8125,
                    -35.9375,
                    -35.9375,
                    35.9375,
                    61.8125,
                    11.5,
                    35.9375,
                    11.5,
                    11.5,
                    -35.9375,
                ],
            ),
            (
                18,
                bytes.fromhex("0038") + bytes.fromhex("fffec080fdbf817f") * 8 + bytes.fromhex("55d53fb0") * 8,
                [
                    -11.5,
                    80.5,
                    -149.5,
                    178.25,
                    -103.5,
                    57.5,
                    -126.5,
                    178.25,
                    80.5,
                    -103.5,
                    126.5,
                    -103.5,
                    11.5,
                    -178.25,
                    80.5,
                    -57.5,
                    -57.5,
                    -11.5,
                    -126.5,
                    -178.25,
                    -126.5,
                    -57.5,
                    -126.5,
                    -103.5,
                    -103.5,
                    178.25,
                    80.5,
                    57.5,
                    103.5,
                    34.5,
                    80.5,
                    -57.5,
                ],
            ),
        ]
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
        for gtype, block, values in cases:
            raw = np.frombuffer(block, dtype=np.uint8).reshape(1, -1)
            expected = np.tile(np.array(values, dtype=np.float32), 8).reshape(1, -1)
            for provider in providers:
                for dtype in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    with self.subTest(gtype=gtype, provider=provider, dtype=dtype):
                        model = _gather_model(1, expected.shape[1], len(block), gtype, dtype)
                        got = _session(model, provider).run(None, {"W": raw, "I": np.array([0], np.int64)})[0]
                        ref = expected if dtype == TensorProto.FLOAT else _round_to_dtype(expected, dtype)
                        np.testing.assert_array_equal(got, ref)

    def test_ggml_known_answer_blocks(self):
        # Verified with gguf-py from llama.cpp commit 970b51ce7c9b, independently of the ORT decoder.
        nibbles = bytes.fromhex("f0e1d2c3b4a5968778695a4b3c2d1e0f")
        iq4_values = [-63.5, -52, -41.5, -32.5, -24.5, -17.5, -11, -5, 0.5, 6.5, 12.5, 19, 26.5, 34.5, 44.5, 56.5]
        iq4_values += iq4_values[::-1]
        cases = [
            (
                13,
                bytes.fromhex("003800344182c3044586c70891a2b3c4") + bytes([255]) * 32 + bytes([240]) * 128,
                np.repeat([6.75, 29.5, 22.25, 60, 129.75, 516.5, 393.25, 59], 32),
            ),
            (
                14,
                bytes([240]) * 128
                + bytes([228]) * 64
                + np.arange(-8, 8, dtype=np.int8).tobytes()
                + bytes.fromhex("0038"),
                np.repeat([128, 112, 48, 40, -30, -22.5, -31, -15.5, 0, -16, -16, -24, 30, 37.5, 93, 108.5], 16),
            ),
            (20, bytes.fromhex("0038") + nibbles, iq4_values),
            (
                23,
                bytes.fromhex("0038e4e410325476") + nibbles * 8,
                np.concatenate([np.array(iq4_values) * scale for scale in (-32, -15, 2, 19, -28, -11, 6, 23)]),
            ),
            (42, bytes.fromhex("0038") + bytes([228]) * 16, [-0.5, 0, 0.5, 1] * 16),
        ]
        for gtype, block, expected_values in cases:
            raw = np.frombuffer(block, dtype=np.uint8).reshape(1, -1)
            expected = np.array([expected_values], dtype=np.float32)
            for dtype in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
                with self.subTest(gtype=gtype, dtype=dtype):
                    model = _gather_model(1, expected.shape[1], len(block), gtype, dtype)
                    got = _session(model, "CPUExecutionProvider").run(None, {"W": raw, "I": np.array([0], np.int64)})[0]
                    ref = expected if dtype == TensorProto.FLOAT else _round_to_dtype(expected, dtype)
                    np.testing.assert_array_equal(got, ref)

    def test_little_endian_blocks(self):
        values = [1.0, -2.0, 0.5, 0.0]
        iq2_values = [5.375] + [1.0] * 31
        cases = [
            (0, bytes.fromhex("0000803f000000c00000003f00000000"), values),
            (1, bytes.fromhex("003c00c000380000"), values),
            (30, bytes.fromhex("803f00c0003f0000"), values),
            (
                2,
                bytes.fromhex("0038f0e1d2c3b4a5968778695a4b3c2d1e0f"),
                [i * 0.5 for i in range(-8, 8)] + [i * 0.5 for i in range(7, -9, -1)],
            ),
            (6, bytes.fromhex("003801000080") + bytes(16), [0.0] + [-8.0] * 30 + [0.0]),
            (
                8,
                bytes.fromhex("0038f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff000102030405060708090a0b0c0d0e0f"),
                [i * 0.5 for i in range(-16, 16)],
            ),
            (16, bytes.fromhex("003c") + bytes.fromhex("0100000000000000") * 8, iq2_values * 8),
            (17, bytes.fromhex("003c") + bytes.fromhex("0100000000000000") * 8 + bytes(8), iq2_values * 8),
            (22, bytes.fromhex("003c") + bytes.fromhex("01000000") * 8 + bytes(48), iq2_values * 8),
            (
                18,
                bytes.fromhex("003c") + bytes.fromhex("0100000000000000") * 8 + bytes(32),
                ([5.0] + [1.0] * 31) * 8,
            ),
            (
                11,
                bytes([0xFF] * 32)
                + bytes([0x01] + [0x00] * 63)
                + bytes([0x21] + [0x20] * 7 + [0xAA] * 4)
                + bytes.fromhex("003c"),
                [1.0] + [0.0] * 255,
            ),
            (
                12,
                bytes.fromhex("003c0038") + bytes([2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]) + bytes([0x03] + [0x00] * 127),
                [5.5] + [-0.5] * 31 + [0.0] * 224,
            ),
            (
                19,
                bytes.fromhex("003c") + bytes([1] + [0] * 31) + bytes(16),
                [1.125] + [-0.875] * 255,
            ),
            (
                21,
                bytes.fromhex("003c") + bytes([1] + [0] * 63) + bytes(8) + bytes(32) + bytes(4),
                [3.0] + [1.0] * 255,
            ),
        ]
        for gtype, block, expected in cases:
            raw = np.frombuffer(block, dtype=np.uint8).reshape(1, -1)
            for dtype in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
                with self.subTest(gtype=gtype, dtype=dtype):
                    model = _gather_model(1, len(expected), len(block), gtype, dtype)
                    got = _session(model, "CPUExecutionProvider").run(None, {"W": raw, "I": np.array([0], np.int64)})[0]
                    np.testing.assert_array_equal(got, np.array([expected], dtype=np.float32))

    def test_invalid_indices_select_first_row(self):
        raw = np.frombuffer(bytes.fromhex("0000803f0000004000004040"), dtype=np.uint8).reshape(3, 4)
        for index_type, numpy_type in ((TensorProto.INT32, np.int32), (TensorProto.INT64, np.int64)):
            with self.subTest(index_type=index_type):
                model = _gather_model(3, 1, 4, 0, index_type=index_type)
                got = _session(model, "CPUExecutionProvider").run(
                    None, {"W": raw, "I": np.array([0, 2, -1, 3, -2], dtype=numpy_type)}
                )[0]
                np.testing.assert_array_equal(got[:, 0], np.array([1, 3, 1, 1, 1], dtype=np.float32))

    def test_cpu_low_precision_chunked_rows(self):
        rng = np.random.default_rng(45)
        indices = np.array([4, 2, 0, 1], dtype=np.int64)
        for gtype, bel, bbytes in GGUF_TYPES_INFO:
            for k in (257, 768, 1025) if bel == 1 else (768,):
                raw = _make_synthetic_gguf_rows(rng, 5, k, gtype, bel, bbytes, quant_scale=2**-11)
                expected = _dequantize_weights(raw, k, gtype)[indices]
                for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    with self.subTest(gtype=gtype, k=k, dtype=dtype):
                        session = _session(_gather_model(5, k, raw.shape[1], gtype, dtype), "CPUExecutionProvider")
                        got = session.run(None, {"W": raw, "I": indices})[0]
                        np.testing.assert_array_equal(got, _round_to_dtype(expected, dtype))


class TestGatherPackedValidation(unittest.TestCase):
    def test_reject_row_byte_overflow(self):
        for gtype in (0, 1, 30):
            for k in ((1 << 62) + 1, (1 << 63) - 1):
                with self.subTest(gtype=gtype, k=k), self.assertRaisesRegex(Exception, "invalid K"):
                    _session(_gather_model(1, k, 4, gtype), "CPUExecutionProvider")

    def test_reject_invalid_output_dtype_before_narrowing(self):
        for dtype in (-1, 0, (1 << 32) + 1, (1 << 32) + 10, (1 << 32) + 16, (1 << 63) - 1):
            model = _gather_model(1, 1, 4, 0)
            next(attr for attr in model.graph.node[0].attribute if attr.name == "output_dtype").i = dtype
            with self.subTest(dtype=dtype), self.assertRaisesRegex(Exception, "output_dtype must be"):
                _session(model, "CPUExecutionProvider")

    def test_reject_partial_quantization_blocks(self):
        for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
            if provider not in ort.get_available_providers():
                continue
            for gtype, k, row_bytes in ((2, 31, 18), (16, 255, 66), (42, 63, 18)):
                with self.subTest(provider=provider, gtype=gtype), self.assertRaisesRegex(Exception, "invalid K"):
                    _session(_gather_model(1, k, row_bytes, gtype), provider)

    @unittest.skipIf("CUDAExecutionProvider" not in ort.get_available_providers(), "CUDAExecutionProvider is required")
    def test_cuda_k_index_limit(self):
        max_k = 2147483391
        session = _session(_gather_model(0, max_k, max_k * 4, 0), "CUDAExecutionProvider")
        got = session.run(None, {"W": np.empty((0, max_k * 4), np.uint8), "I": np.empty(0, np.int64)})[0]
        self.assertEqual(got.shape, (0, max_k))
        for k in (max_k + 1, 1 << 31, (1 << 32) + 32):
            with self.subTest(k=k), self.assertRaisesRegex(Exception, "requires K <="):
                _session(_gather_model(0, k, k * 4, 0), "CUDAExecutionProvider")

    def test_empty_vocabulary(self):
        for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
            if provider not in ort.get_available_providers():
                continue
            with self.subTest(provider=provider):
                session = _session(_gather_model(0, 32, 128, 0), provider)
                weights = np.empty((0, 128), dtype=np.uint8)
                empty = session.run(None, {"W": weights, "I": np.array([], dtype=np.int64)})[0]
                self.assertEqual(empty.shape, (0, 32))
                with self.assertRaisesRegex(Exception, "nonempty vocabulary"):
                    session.run(None, {"W": weights, "I": np.array([0], dtype=np.int64)})

    def test_reject_unsupported_formats(self):
        unsupported = [
            (3, 20),
            (7, 24),
            (9, 36),
            (10, 84),
            (15, 292),
            (29, 56),
            (39, 17),
            (40, 36),
            (41, 18),
            (1 << 32, 4),
        ]
        for provider in ("CPUExecutionProvider", "CUDAExecutionProvider"):
            if provider not in ort.get_available_providers():
                continue
            for gtype, row_bytes in unsupported:
                with (
                    self.subTest(provider=provider, gtype=gtype),
                    self.assertRaisesRegex(Exception, "unsupported packed_type"),
                ):
                    _session(_gather_model(1, 256, row_bytes, gtype), provider)

    def test_matmul_packed_reject_cross_half_output_dtype(self):
        for a_dtype, bad_out_dtype in (
            (TensorProto.FLOAT16, TensorProto.BFLOAT16),
            (TensorProto.BFLOAT16, TensorProto.FLOAT16),
        ):
            model = _model(
                [
                    helper.make_node(
                        "MatMulPacked",
                        ["A", "B"],
                        ["Y"],
                        domain="com.microsoft",
                        K=32,
                        N=1,
                        packed_type=0,
                        output_dtype=int(bad_out_dtype),
                    )
                ],
                [
                    helper.make_tensor_value_info("A", a_dtype, ["M", 32]),
                    helper.make_tensor_value_info("B", TensorProto.UINT8, [1, 128]),
                ],
                [helper.make_tensor_value_info("Y", bad_out_dtype, ["M", 1])],
            )
            with (
                self.subTest(a_dtype=a_dtype, bad_out_dtype=bad_out_dtype),
                self.assertRaisesRegex(Exception, "output_dtype must be 0, FLOAT, or match A's element type"),
            ):
                _session(model, "CPUExecutionProvider")


@unittest.skipIf("CUDAExecutionProvider" not in ort.get_available_providers(), "CUDAExecutionProvider is required")
class TestGgufPackedOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.activation_dtypes = (
            (TensorProto.FLOAT16, TensorProto.BFLOAT16) if _cuda_bf16_supported() else (TensorProto.FLOAT16,)
        )

    def test_gather_packed_cpu_vs_cuda_all_types(self):
        rng = np.random.default_rng(42)
        k = 256
        vocab = 16
        indices = np.arange(vocab, dtype=np.int64)
        for gtype, bel, bbytes in GGUF_TYPES_INFO:
            row_bytes = (k // bel) * bbytes
            w_raw = _make_synthetic_gguf_rows(rng, vocab, k, gtype, bel, bbytes)
            node = helper.make_node(
                "GatherPacked",
                ["W", "I"],
                ["Y"],
                domain="com.microsoft",
                K=k,
                packed_type=gtype,
                output_dtype=int(TensorProto.FLOAT),
            )
            graph = helper.make_graph(
                [node],
                "gather_packed_test",
                [
                    helper.make_tensor_value_info("W", TensorProto.UINT8, [vocab, row_bytes]),
                    helper.make_tensor_value_info("I", TensorProto.INT64, [vocab]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [vocab, k])],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)]
            )
            sess_cpu = _session(model, "CPUExecutionProvider")
            sess_cuda = _session(model, "CUDAExecutionProvider")
            y_cpu = sess_cpu.run(None, {"W": w_raw, "I": indices})[0]
            y_cuda = sess_cuda.run(None, {"W": w_raw, "I": indices})[0]
            np.testing.assert_allclose(y_cpu, y_cuda, rtol=0.0, atol=0.0, err_msg=f"Mismatch for ggml_type={gtype}")

    def test_gather_packed_unquantized_short_rows(self):
        rng = np.random.default_rng(43)
        for gtype, bbytes in ((0, 4), (1, 2), (30, 2)):
            for k in (1, 8, 33):
                raw = _make_synthetic_gguf_rows(rng, 3, k, gtype, 1, bbytes)
                for dtype in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    for index_type, numpy_type in ((TensorProto.INT32, np.int32), (TensorProto.INT64, np.int64)):
                        with self.subTest(gtype=gtype, k=k, dtype=dtype, index_type=index_type):
                            model = _gather_model(3, k, k * bbytes, gtype, dtype, index_type)
                            inputs = {"W": raw, "I": np.array([2, 0, 1, -1, 3], dtype=numpy_type)}
                            cpu = _session(model, "CPUExecutionProvider").run(None, inputs)[0]
                            cuda = _session(model, "CUDAExecutionProvider").run(None, inputs)[0]
                            np.testing.assert_array_equal(cuda, cpu)

    def test_matmul_packed_cuda_all_types(self):
        rng = np.random.default_rng(123)
        k, n = 256, 32
        for gtype, bel, bbytes in GGUF_TYPES_INFO:
            raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes)
            weights = _dequantize_weights(raw, k, gtype)
            for dtype in self.activation_dtypes:
                session = _session(_matmul_model(k, n, raw.shape[1], gtype, dtype), "CUDAExecutionProvider")
                for m in (1, 3, 7, 8, 9, 16, 17, 31, 32):
                    with self.subTest(gtype=gtype, dtype=dtype, m=m):
                        a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, dtype)
                        got = session.run(None, {"A_f32": a, "B": raw})[0]
                        target = _round_to_dtype(weights, dtype)
                        ref = _round_to_dtype(a @ target.T, dtype)
                        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)

    def test_matmul_packed_sm90_wgmma(self):
        if sys.platform == "win32" or _cuda_compute_capability() != (9, 0):
            self.skipTest("Requires a CUDA build with Hopper SM90a kernels")
        rng = np.random.default_rng(20261116)
        dtype = TensorProto.BFLOAT16
        # Ensure CUDA provider is loaded before inspecting loaded binary for SM90a WGMMA kernels.
        probe_raw = _make_synthetic_gguf_rows(rng, 256, 256, 8, 32, 34, quant_scale=2**-8)
        _session(_matmul_model(256, 256, probe_raw.shape[1], 8, dtype), "CUDAExecutionProvider", "0")
        if not _cuda_provider_has_sm90_wgmma():
            self.skipTest("CUDA provider was built without Hopper SM90a WGMMA kernels")

        for gtype, block_elems, block_bytes, k, n, row_counts in (
            (14, 256, 210, 2560, 6144, (9, 17)),  # Q6_K split-K, 4-byte-aligned rows
            (14, 256, 210, 2304, 6144, (17,)),  # Q6_K split-K, 1890-byte rows
            (8, 32, 34, 4096, 2561, (9, 17, 33, 64)),  # Q8_0 split-K (M<=32 intentional fallback, M>32 WGMMA)
            (8, 32, 34, 256, 32768, (9, 17, 33, 64)),  # Q8_0 direct write
            (14, 256, 210, 256, 16640, (9, 17, 33)),  # Q6_K direct write across kMaxM=16,32,64
        ):
            raw = _make_synthetic_gguf_rows(rng, n, k, gtype, block_elems, block_bytes, quant_scale=2**-8)
            weights = _round_to_dtype(_dequantize_weights(raw, k, gtype), dtype)
            activations = ("none", "relu2", "silu") if gtype == 8 else ("none",)
            models = {act: _matmul_model(k, n, raw.shape[1], gtype, dtype, activation=act) for act in activations}
            sessions = {act: _session(model, "CUDAExecutionProvider", "0") for act, model in models.items()}
            for m in row_counts:
                a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, dtype)
                product = _round_to_dtype(a @ weights.T, dtype)
                for act, session in sessions.items():
                    with self.subTest(gtype=gtype, k=k, n=n, m=m, activation=act):
                        ref = product
                        if act == "relu2":
                            ref = np.maximum(product, 0) ** 2
                        elif act == "silu":
                            ref = product / (1.0 + np.exp(-product))
                        got = session.run(None, {"A_f32": a, "B": raw})[0]
                        # Squaring in relu2 doubles a 1-ULP BF16 matmul rounding difference (~0.78% -> ~1.6-2.0%),
                        # and silu's >1 slope can amplify a 1-ULP BF16 product difference slightly above 1%.
                        rtol = 2.5e-2 if act == "relu2" else (1.5e-2 if act == "silu" else 1e-2)
                        np.testing.assert_allclose(got, _round_to_dtype(ref, dtype), rtol=rtol, atol=2e-3)

        # Verify unaligned B storage (1-byte offset) exercises LoadQ8_0Half128Stage<false> on WGMMA paths.
        for k, n, m in ((256, 16640, 17), (4096, 2561, 33)):
            with self.subTest(unaligned_q8_0=True, k=k, n=n, m=m):
                raw = _make_synthetic_gguf_rows(rng, n, k, 8, 32, 34, quant_scale=2**-8)
                weights = _round_to_dtype(_dequantize_weights(raw, k, 8), dtype)
                model = _bound_matmul_model(k, n, raw.shape[1], 8, dtype)
                session = _session(model, "CUDAExecutionProvider", "0")
                a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, dtype)
                got = _run_cuda_bound(
                    session,
                    {"A": (dtype, _activation_storage(a, dtype), 0), "B": (TensorProto.UINT8, raw, 1)},
                    (m, n),
                    dtype,
                )
                ref = _round_to_dtype(a @ weights.T, dtype)
                np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-3)

    def test_matmul_packed_weight_rounding_across_dispatch(self):
        k = 32
        for dtype in self.activation_dtypes:
            for n in (1, 65535, 65536, 65537):
                weights = np.zeros((n, k), dtype=np.float32)
                weights[:, :2] = [1.00390625, -1.0]
                raw = weights.view(np.uint8).reshape(n, k * 4)
                for policy in (None, "0", "1"):
                    session = _session(_matmul_model(k, n, raw.shape[1], 0, dtype), "CUDAExecutionProvider", policy)
                    for m in (1, 8, 9):
                        with self.subTest(dtype=dtype, n=n, m=m, policy=policy):
                            got = session.run(None, {"A_f32": np.ones((m, k), dtype=np.float32), "B": raw})[0]
                            bf16_weights = dtype == TensorProto.BFLOAT16 and (policy != "1" or m > 8 or n >= 65536)
                            expected = 0.0 if bf16_weights else 0.00390625
                            np.testing.assert_array_equal(got, np.full((m, n), expected, dtype=np.float32))

    def test_matmul_packed_prefill_fp32_reduction(self):
        k, n = 4096, 32
        weights = np.ones((n, k), dtype=np.float32)
        weights[:, -1] = 1.125
        raw = weights.view(np.uint8).reshape(n, k * 4)
        for dtype in self.activation_dtypes:
            session = _session(_matmul_model(k, n, raw.shape[1], 0, dtype), "CUDAExecutionProvider")
            for m in (9, 32):
                with self.subTest(dtype=dtype, m=m):
                    a = np.ones((m, k), dtype=np.float32)
                    a[:, k // 2 :] = -1
                    got = session.run(None, {"A_f32": a, "B": raw})[0]
                    # Preserve the residual after cancellation of large partial sums.
                    np.testing.assert_array_equal(got, np.full((m, n), -0.125, dtype=np.float32))

    def test_matmul_packed_fp16_prefill_large_weights(self):
        q8_block = np.array([1024], dtype="<f2").tobytes() + bytes([127]) * 32
        q5_block = np.array([4096, 0], dtype="<f2").tobytes() + bytes([1]) * 12 + bytes([255]) * 32 + bytes([240]) * 128
        cases = [
            (0, 32, 4099, np.full(32, 100000, dtype="<f4").tobytes()),
            (30, 32, 3, _f32_to_bf16_u16(np.full(32, 100000, np.float32)).astype("<u2").tobytes()),
            (8, 32, 3, q8_block),
            (13, 256, 3, q5_block),
        ]
        for gtype, k, n, block in cases:
            raw = np.tile(np.frombuffer(block, np.uint8), (n, 1))
            weights = _dequantize_weights(raw, k, gtype)
            self.assertGreater(np.max(np.abs(weights)), np.finfo(np.float16).max)
            for policy in (None, "1"):
                session = _session(
                    _matmul_model(k, n, raw.shape[1], gtype, TensorProto.FLOAT16), "CUDAExecutionProvider", policy
                )
                for m in (1, 8, 9, 129):
                    with self.subTest(gtype=gtype, m=m, policy=policy):
                        a = _round_to_dtype(np.full((m, k), 1e-5, np.float32), TensorProto.FLOAT16)
                        got = session.run(None, {"A_f32": a, "B": raw})[0]
                        unrounded_gemv = policy == "1" and m <= 8
                        with np.errstate(over="ignore", invalid="ignore"):
                            target = weights if unrounded_gemv else _round_to_dtype(weights, TensorProto.FLOAT16)
                            ref = _round_to_dtype(a @ target.T, TensorProto.FLOAT16)
                        self.assertEqual(np.all(np.isfinite(got)), unrounded_gemv)
                        np.testing.assert_array_equal(got, ref)

    def test_matmul_packed_reject_partial_blocks_at_session_creation(self):
        for gtype, bel, bbytes in GGUF_TYPES_INFO:
            if bel <= 32:
                continue
            with self.subTest(gtype=gtype), self.assertRaisesRegex(Exception, "invalid K"):
                _session(_matmul_model(32, 1, bbytes, gtype, TensorProto.FLOAT16), "CUDAExecutionProvider")

    def test_matmul_packed_partial_tensor_core_tile(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("BF16 MatMulPacked requires compute capability 8.0 or higher")
        rng = np.random.default_rng(124)
        k, n = 32, 65537
        # F32 values must be rounded to BF16 before the Tensor Core multiplication.
        raw = _make_synthetic_gguf_rows(rng, n, k, 0, 1, 4)
        weights = _round_to_dtype(raw.view(np.float32).reshape(n, k), TensorProto.BFLOAT16)
        session = _session(_matmul_model(k, n, raw.shape[1], 0), "CUDAExecutionProvider")
        bound_model = _model(
            [helper.make_node("MatMulPacked", ["A", "B"], ["Y"], domain="com.microsoft", K=k, N=n, packed_type=0)],
            [
                helper.make_tensor_value_info("A", TensorProto.BFLOAT16, ["M", k]),
                helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, ["M", n])],
        )
        bound_session = _session(bound_model, "CUDAExecutionProvider")
        for m in (1, 7, 8, 9, 32):
            with self.subTest(m=m):
                a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32), TensorProto.BFLOAT16)
                got = session.run(None, {"A_f32": a, "B": raw})[0]
                ref = _round_to_dtype(a @ weights.T, TensorProto.BFLOAT16)
                np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)
                unaligned = _run_cuda_bound(
                    bound_session,
                    {
                        "A": (TensorProto.BFLOAT16, _activation_storage(a, TensorProto.BFLOAT16), 2),
                        "B": (TensorProto.UINT8, raw, 1),
                    },
                    (m, n),
                    TensorProto.BFLOAT16,
                )
                np.testing.assert_allclose(unaligned, ref, rtol=1e-2, atol=1e-2)

    def test_matmul_packed_tensor_core_multiblock_k_split(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("BF16 MatMulPacked requires compute capability 8.0 or higher")
        rng = np.random.default_rng(125)
        k, n = 512, 65537
        for gtype, bel, bbytes in GGUF_TYPES_INFO:
            if gtype not in (0, 8, 13, 14, 23):
                continue
            raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes, quant_scale=2**-10)
            weights = _round_to_dtype(_dequantize_weights(raw, k, gtype), TensorProto.BFLOAT16)
            session = _session(_matmul_model(k, n, raw.shape[1], gtype), "CUDAExecutionProvider")
            for m in (1, 7, 8):
                with self.subTest(gtype=gtype, m=m):
                    a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, TensorProto.BFLOAT16)
                    got = session.run(None, {"A_f32": a, "B": raw})[0]
                    ref = _round_to_dtype(a @ weights.T, TensorProto.BFLOAT16)
                    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)

    def test_matmul_packed_dimension_limits(self):
        max_dimension = 2147483616
        _session(_matmul_model(max_dimension, 1, max_dimension * 4, 0, TensorProto.FLOAT16), "CUDAExecutionProvider")
        _session(_matmul_model(32, max_dimension, 128, 0, TensorProto.FLOAT16), "CUDAExecutionProvider")
        for dimension in (max_dimension + 1, 1 << 31, (1 << 32) + 32):
            for k, n in ((dimension, 1), (32, dimension)):
                with self.subTest(k=k, n=n), self.assertRaisesRegex(Exception, "requires K and N <="):
                    _session(_matmul_model(k, n, k * 4, 0, TensorProto.FLOAT16), "CUDAExecutionProvider")
        with self.assertRaisesRegex(Exception, "K to be a multiple of 32"):
            _session(_matmul_model(31, 1, 124, 0, TensorProto.FLOAT16), "CUDAExecutionProvider")

    def test_moe_packed_dimension_limits(self):
        for dimension in (2147481600 + 32, 1 << 31, (1 << 32) + 32):
            for hidden_size, inter_size in ((dimension, 32), (32, dimension)):
                with self.subTest(hidden=hidden_size, inter=inter_size):
                    row_bytes = (hidden_size * 2, hidden_size * 2, inter_size * 2)
                    model = _moe_model(0, hidden_size, inter_size, 1, TensorProto.FLOAT16, (1, 1, 1), row_bytes, True)
                    session = _session(model, "CUDAExecutionProvider")
                    inputs = {
                        "X_f32": np.empty((0, hidden_size), np.float32),
                        "R_f32": np.empty((0, 0), np.float32),
                        "G": np.empty((0, inter_size, row_bytes[0]), np.uint8),
                        "U": np.empty((0, inter_size, row_bytes[1]), np.uint8),
                        "D": np.empty((0, hidden_size, row_bytes[2]), np.uint8),
                    }
                    with self.assertRaisesRegex(Exception, "hidden_size and inter_size in 1"):
                        session.run(None, inputs)

    def test_reject_unsupported_matmul_and_moe_formats(self):
        with self.assertRaisesRegex(Exception, "unsupported packed_type"):
            _session(_matmul_model(32, 8, 20, 3), "CUDAExecutionProvider")
        for index, name in enumerate(("gate", "up", "down")):
            with self.subTest(weight=name):
                types = [0, 0, 0]
                row_bytes = [128, 128, 128]
                types[index], row_bytes[index] = 3, 20
                model = _moe_model(2, 32, 32, 1, TensorProto.FLOAT16, types, row_bytes, True)
                with self.assertRaisesRegex(Exception, f"unsupported {name}_type"):
                    _session(model, "CUDAExecutionProvider")

    def test_moe_packed_reject_top_k_above_expert_count(self):
        model = _moe_model(2, 32, 32, 4, TensorProto.FLOAT16, (0, 0, 0), (128, 128, 128), True)
        session = _session(model, "CUDAExecutionProvider")
        inputs = {
            "X_f32": np.zeros((1, 32), dtype=np.float32),
            "R_f32": np.zeros((1, 2), dtype=np.float32),
            "G": np.zeros((2, 32, 128), dtype=np.uint8),
            "U": np.zeros((2, 32, 128), dtype=np.uint8),
            "D": np.zeros((2, 32, 128), dtype=np.uint8),
        }
        with self.assertRaisesRegex(Exception, "k <= num_experts"):
            session.run(None, inputs)

    def _check_moe(
        self,
        num_experts,
        hidden_size,
        inter_size,
        dtype,
        formats,
        row_counts,
        normalize,
        quant_scale=2**-7,
        top_k=4,
        *,
        weight_offset=0,
    ):
        rng = np.random.default_rng(999)
        top_k = min(top_k, num_experts)
        raw_weights = []
        weights = []
        for out_size, k, (gtype, bel, bbytes) in zip(
            (inter_size, inter_size, hidden_size), (hidden_size, hidden_size, inter_size), formats, strict=True
        ):
            raw = _make_synthetic_gguf_rows(rng, num_experts * out_size, k, gtype, bel, bbytes, quant_scale)
            raw = raw.reshape(num_experts, out_size, -1)
            raw_weights.append(raw)
            weights.append(_dequantize_weights(raw, k, gtype))
        model = _moe_model(
            num_experts,
            hidden_size,
            inter_size,
            top_k,
            dtype,
            [f[0] for f in formats],
            [w.shape[-1] for w in raw_weights],
            normalize,
        )
        session = _session(model, "CUDAExecutionProvider")
        for m in row_counts:
            with self.subTest(
                experts=num_experts, hidden=hidden_size, inter=inter_size, dtype=dtype, m=m, normalize=normalize
            ):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                # High expert IDs check compact tile indexing and fill BF16 prefill subtiles.
                logits[:, -8:] += 4.0
                logits[0] = 0.0  # Exercise tie-breaking in both routing kernels.
                inputs = {"X_f32": x, "R_f32": logits, "G": raw_weights[0], "U": raw_weights[1], "D": raw_weights[2]}
                if weight_offset:
                    bound_inputs = {
                        name: (TensorProto.UINT8, value, weight_offset)
                        if value.dtype == np.uint8
                        else (TensorProto.FLOAT, value, 0)
                        for name, value in inputs.items()
                    }
                    got = _run_cuda_bound(
                        session, bound_inputs, (m, hidden_size), TensorProto.FLOAT, output_offset=0, output_name="Y_f32"
                    )
                else:
                    got = session.run(None, inputs)[0]
                ref = _moe_reference(x, logits, *weights, top_k, dtype, normalize)
                self.assertEqual(got.shape, (m, hidden_size))
                self.assertTrue(np.all(np.isfinite(got)))
                self.assertGreater(np.max(np.abs(ref)), 1e-2)
                np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    def test_moe_packed_cuda_decode_and_prefill(self):
        formats = ((16, 256, 66), (16, 256, 66), (42, 64, 18))
        for dtype in self.activation_dtypes:
            for num_experts in (16, 512):
                for normalize in (False, True):
                    self._check_moe(num_experts, 256, 64, dtype, formats, (4, 48), normalize)

    def test_moe_packed_sparse_experts_at_prefill_boundary(self):
        for dtype in self.activation_dtypes:
            self._check_moe(512, 64, 64, dtype, ((1, 1, 2),) * 3, (16, 17, 48, 64, 127, 128), True, top_k=8)

    def test_moe_packed_fp16_large_activations(self):
        formats = ((1, 1, 2),) * 3
        for hidden_size, inter_size in ((4096, 64), (256, 4096)):
            self._check_moe(2, hidden_size, inter_size, TensorProto.FLOAT16, formats, (4, 48), True)

    def test_moe_packed_bf16_shared_chunk_reuse(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("BF16 MoEPacked requires compute capability 8.0 or higher")
        # Bound intermediate-rounding noise without relaxing the shared tolerances.
        self._check_moe(4, 768, 768, TensorProto.BFLOAT16, ((16, 256, 66),) * 3, (4, 48), True, quant_scale=2**-10)

    def test_moe_packed_workspace_reuse_across_chunks(self):
        for dtype in self.activation_dtypes:
            self._check_moe(2, 32, 32, dtype, ((1, 1, 2),) * 3, (2049,), True)

    def test_moe_packed_lookup_and_mixed_formats(self):
        # Bound intermediate-rounding noise in near-zero outputs without relaxing tolerances.
        cases = [
            (((17, 256, 74), (17, 256, 74), (8, 32, 34)), 2**-10),
            (((22, 256, 82), (22, 256, 82), (20, 32, 18)), 2**-10),
            (((18, 256, 98), (18, 256, 98), (14, 256, 210)), 2**-11),
            (((16, 256, 66), (17, 256, 74), (13, 256, 176)), 2**-10),
        ]
        for dtype in self.activation_dtypes:
            for formats, quant_scale in cases:
                with self.subTest(dtype=dtype, formats=formats):
                    self._check_moe(2, 256, 256, dtype, formats, (4, 48), True, quant_scale=quant_scale)

    def test_moe_packed_bf16_prefill_superblock_fast_decode(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("BF16 MoEPacked requires compute capability 8.0 or higher")
        # Gate/up types with dedicated 128/64-element decode stages in the BF16 Tensor-Core FC1 prefill kernel. 48 rows
        # (192 routes) take 32-route tiles with 512-element K chunks, and 520 rows (2080 routes) take 64-route tiles
        # with 256-element K chunks, so later chunks start past the first superblock. Every warp spans eight gate/up
        # rows: Q6_K rows are 4-byte aligned at hidden=512 but alternate at 768, as Q8_0 rows do at 800 but not at 768.
        # Scales keep the weight spread near 0.04-0.08 for every type. The Q4_K/Q5_K case also covers the Q5_K
        # down-projection decoder in 32- and 64-route FC2 tiles.
        q4_k, q5_k = (12, 256, 144), (13, 256, 176)
        cases = (
            (((14, 256, 210),) * 3, 2**-14, 512),
            (((14, 256, 210),) * 3, 2**-14, 768),
            (((8, 32, 34),) * 3, 2**-11, 768),
            (((8, 32, 34),) * 3, 2**-11, 800),
            ((q4_k,) * 3, 2**-13, 768),
            ((q4_k, q4_k, q5_k), 2**-13, 768),
            (((11, 256, 110),) * 3, 2**-10, 768),
            (((21, 256, 110),) * 3, 2**-11, 768),
        )
        for formats, quant_scale, hidden in cases:
            with self.subTest(formats=formats, hidden=hidden):
                self._check_moe(
                    16, hidden, 256, TensorProto.BFLOAT16, formats, (48, 520), True, quant_scale=quant_scale
                )

    def test_moe_packed_sm90_wgmma_prefill(self):
        if sys.platform == "win32" or _cuda_compute_capability() != (9, 0):
            self.skipTest("Requires a CUDA build with Hopper SM90a kernels")
        f16 = (1, 1, 2)
        q5_0 = (6, 32, 22)
        q3_k = (11, 256, 110)
        q4_k = (12, 256, 144)
        q5_k = (13, 256, 176)
        q6_k = (14, 256, 210)
        iq2_xxs = (16, 256, 66)
        iq2_xs = (17, 256, 74)
        iq3_xxs = (18, 256, 98)
        iq4_nl = (20, 32, 18)
        iq2_s = (22, 256, 82)
        iq4_xs = (23, 256, 136)
        q2_0 = (42, 64, 18)
        # Ensure CUDA provider is loaded before checking SM90a WGMMA build support.
        self._check_moe(8, 512, 256, TensorProto.BFLOAT16, (q4_k, q4_k, q5_k), (161,), True, quant_scale=2**-12)
        if not _cuda_provider_has_sm90_wgmma():
            self.skipTest("CUDA provider was built without Hopper SM90a WGMMA kernels")

        # 161 * 4 routes crosses both the >640 and >= num_experts*48 WGMMA thresholds; K=512 runs beyond
        # the first quantization block in both stages. A byte offset selects unaligned loads.
        for formats, inter_size, row_counts, offsets, quant_scale in (
            ((q4_k, q4_k, q5_k), 512, (161,), (0, 1), 2**-12),
            ((q5_k, q5_k, q6_k), 512, (161,), (0, 1), 2**-13),
            ((q2_0, q2_0, q5_0), 512, (161,), (0,), 2**-5),
            ((iq2_xxs, iq2_xxs, iq2_xxs), 512, (161,), (0, 1), 2**-10),
            ((iq2_xs, iq2_xs, f16), 512, (161,), (0,), 2**-10),  # IQ2_XS FC1 + runtime-type (-1) FC2 via F16
            ((iq2_xs, iq2_xs, q3_k), 512, (161,), (0,), 2**-10),  # Non-WGMMA Q3_K fallback parity
            ((iq3_xxs, iq3_xxs, iq4_nl), 256, (161, 257), (0, 1), 2**-10),
            ((iq2_s, iq2_s, iq3_xxs), 512, (161,), (0, 1), 2**-10),
            ((iq4_xs, iq4_xs, iq2_s), 512, (161,), (0, 1), 2**-12),
            ((iq2_s, iq4_xs, iq4_xs), 512, (161,), (1,), 2**-12),
        ):
            for offset in offsets:
                with self.subTest(formats=formats, weight_offset=offset):
                    self._check_moe(
                        8,
                        512,
                        inter_size,
                        TensorProto.BFLOAT16,
                        formats,
                        row_counts,
                        True,
                        quant_scale=quant_scale,
                        weight_offset=offset,
                    )

    def test_sm90_wgmma_kernel_selection(self):
        if sys.platform == "win32" or _cuda_compute_capability() != (9, 0):
            self.skipTest("Requires Hopper SM90 CUDA device")
        if os.environ.get("CUDA_FORCE_PTX_JIT") == "1":
            self.skipTest("SM90a WGMMA kernels are intentionally disabled under CUDA_FORCE_PTX_JIT=1")
        rng = np.random.default_rng(20261217)
        dtype = TensorProto.BFLOAT16
        probe_raw = _make_synthetic_gguf_rows(rng, 16640, 256, 14, 256, 210, quant_scale=2**-8)
        probe_a = _round_to_dtype(rng.standard_normal((33, 256), dtype=np.float32) * 0.2, dtype)
        _, probe_kernels = _profile_cuda_kernels(
            _matmul_model(256, 16640, probe_raw.shape[1], 14, dtype), {"A_f32": probe_a, "B": probe_raw}, "0"
        )
        if not _cuda_provider_has_sm90_wgmma():
            self.skipTest("CUDA provider was built without Hopper SM90a WGMMA kernels")
        if not probe_kernels:
            self.skipTest("CUDA kernel profiling events are unavailable in this build/environment")

        self.assertTrue(
            any("MatMulPackedBf16Sm90WgmmaKernel" in name for name in probe_kernels),
            f"Expected SM90 WGMMA kernel for Q6_K direct write, observed: {probe_kernels}",
        )
        for k, n, m, expect_wgmma in (
            (4096, 2561, 17, False),  # Q8_0 split-K intentional M<=32 fallback
            (4096, 2561, 33, True),  # Q8_0 split-K WGMMA
            (256, 32768, 17, True),  # Q8_0 direct write WGMMA
        ):
            raw = _make_synthetic_gguf_rows(rng, n, k, 8, 32, 34, quant_scale=2**-8)
            a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, dtype)
            _, kernel_names = _profile_cuda_kernels(
                _matmul_model(k, n, raw.shape[1], 8, dtype), {"A_f32": a, "B": raw}, "0"
            )
            used_wgmma = any("MatMulPackedBf16Sm90WgmmaKernel" in name for name in kernel_names)
            self.assertEqual(
                used_wgmma,
                expect_wgmma,
                f"Unexpected WGMMA selection for Q8_0 k={k} n={n} m={m}: {kernel_names}",
            )

        q4_k = (12, 256, 144)
        q5_k = (13, 256, 176)
        formats = (q4_k, q4_k, q5_k)
        raw_weights = [
            _make_synthetic_gguf_rows(rng, 8 * out_sz, k_sz, gtype, bel, bbytes, 2**-12).reshape(8, out_sz, -1)
            for out_sz, k_sz, (gtype, bel, bbytes) in zip((512, 512, 512), (512, 512, 512), formats, strict=True)
        ]
        model = _moe_model(8, 512, 512, 4, dtype, [f[0] for f in formats], [w.shape[-1] for w in raw_weights], True)
        x = rng.standard_normal((161, 512), dtype=np.float32) * 0.2
        logits = rng.standard_normal((161, 8), dtype=np.float32)
        _, moe_kernels = _profile_cuda_kernels(
            model, {"X_f32": x, "R_f32": logits, "G": raw_weights[0], "U": raw_weights[1], "D": raw_weights[2]}
        )
        self.assertTrue(
            any("MoEPackedFc1SwiGLUSm90WgmmaKernel" in name for name in moe_kernels),
            f"Expected SM90 WGMMA FC1 kernel, observed: {moe_kernels}",
        )
        self.assertTrue(
            any("MoEPackedFc2Sm90WgmmaKernel" in name for name in moe_kernels),
            f"Expected SM90 WGMMA FC2 kernel, observed: {moe_kernels}",
        )

    def test_sm90_wgmma_ptx_jit_fallback(self):
        if sys.platform == "win32" or _cuda_compute_capability() != (9, 0):
            self.skipTest("Requires Hopper SM90 CUDA device")
        # Run in an isolated subprocess with CUDA_FORCE_PTX_JIT=1 to confirm both MatMulPacked and MoEPacked
        # gracefully fall back to the generic BF16 path when 90a-real cubin images have no PTX.
        if os.environ.get("_ORT_TEST_SM90_PTX_JIT_CHILD") != "1":
            env = os.environ.copy()
            env["CUDA_FORCE_PTX_JIT"] = "1"
            env["_ORT_TEST_SM90_PTX_JIT_CHILD"] = "1"
            subprocess.run(
                [sys.executable, __file__, "TestGgufPackedOps.test_sm90_wgmma_ptx_jit_fallback"],
                env=env,
                check=True,
            )
            return

        rng = np.random.default_rng(20261216)
        dtype = TensorProto.BFLOAT16
        # Verify the CUDA provider actually includes PTX for the generic BF16 path; cubin-only local builds
        # (e.g. CMAKE_CUDA_ARCHITECTURES="90" without virtual PTX) cannot run any kernel under CUDA_FORCE_PTX_JIT=1.
        tiny_raw = _make_synthetic_gguf_rows(rng, 32, 256, 8, 32, 34, quant_scale=2**-8)
        try:
            _session(_matmul_model(256, 32, tiny_raw.shape[1], 8, dtype), "CUDAExecutionProvider", "0")
        except Exception as exc:
            if "no kernel image is available" in str(exc).lower():
                self.skipTest("CUDA provider was built without PTX for generic BF16 kernels")
            raise

        # Eligible MatMulPacked WGMMA shape (Q8_0 direct write)
        k, n, m = 256, 16640, 17
        raw = _make_synthetic_gguf_rows(rng, n, k, 8, 32, 34, quant_scale=2**-8)
        weights = _round_to_dtype(_dequantize_weights(raw, k, 8), dtype)
        a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, dtype)
        got, mm_kernels = _profile_cuda_kernels(
            _matmul_model(k, n, raw.shape[1], 8, dtype), {"A_f32": a, "B": raw}, "0"
        )
        np.testing.assert_allclose(got, _round_to_dtype(a @ weights.T, dtype), rtol=1e-2, atol=2e-3)
        if mm_kernels:
            self.assertFalse(
                any("Sm90Wgmma" in name for name in mm_kernels), f"Unexpected SM90 kernel under PTX JIT: {mm_kernels}"
            )

        # Decode + prefill WGMMA-eligible MoEPacked shapes
        q4_k = (12, 256, 144)
        self._check_moe(8, 512, 512, dtype, (q4_k, q4_k, q4_k), (1, 161), True, quant_scale=2**-12)

    def test_gather_packed_unaligned_weights(self):
        rng = np.random.default_rng(44)
        for gtype, bel, bbytes in GGUF_TYPES_INFO:
            for k in (1, 8, 33, 256) if bel == 1 else (256,):
                with self.subTest(gtype=gtype, k=k):
                    raw = _make_synthetic_gguf_rows(rng, 3, k, gtype, bel, bbytes)
                    indices = np.array([2, 0, 1, -1, 3], dtype=np.int64)
                    model = _gather_model(3, k, raw.shape[1], gtype)
                    session = _session(model, "CUDAExecutionProvider")
                    # The float-to-float Cast is removed, exposing the bound GatherPacked output.
                    got = _run_cuda_bound(
                        session,
                        {"W": (TensorProto.UINT8, raw, 1), "I": (TensorProto.INT64, indices, 0)},
                        (5, k),
                        TensorProto.FLOAT,
                        output_offset=4,
                    )
                    ref = _session(model, "CPUExecutionProvider").run(None, {"W": raw, "I": indices})[0]
                    np.testing.assert_array_equal(got, ref)

    def test_matmul_packed_unaligned_buffers(self):
        rng = np.random.default_rng(125)
        k = 256
        for dtype in self.activation_dtypes:
            for n in (32, 1025):
                for gtype, bel, bbytes in GGUF_TYPES_INFO:
                    raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes)
                    weights = _dequantize_weights(raw, k, gtype)
                    model = _bound_matmul_model(k, n, raw.shape[1], gtype, dtype)
                    session = _session(model, "CUDAExecutionProvider")
                    for m in (1, 3, 8, 9):
                        with self.subTest(dtype=dtype, n=n, gtype=gtype, m=m):
                            a = rng.standard_normal((m, k), dtype=np.float32) * 0.2
                            got = _run_cuda_bound(
                                session,
                                {"A": (dtype, _activation_storage(a, dtype), 2), "B": (TensorProto.UINT8, raw, 1)},
                                (m, n),
                                dtype,
                            )
                            target = _round_to_dtype(weights, dtype)
                            ref = _round_to_dtype(_round_to_dtype(a, dtype) @ target.T, dtype)
                            np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)

    def test_matmul_packed_f16_small_n_gemv(self):
        # EXL3 a_proj/b_proj retain F16 weights with either activation dtype and policy.
        rng = np.random.default_rng(127)
        k, n = 5120, 48
        w = rng.standard_normal((n, k)).astype(np.float16)
        for dtype in self.activation_dtypes:
            model = _model(
                [
                    helper.make_node("Cast", ["A_f32"], ["A"], to=dtype),
                    helper.make_node(
                        "MatMulPacked",
                        ["A", "B"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k,
                        N=n,
                        packed_type=1,
                        output_dtype=TensorProto.FLOAT,
                    ),
                ],
                [
                    helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                    helper.make_tensor_value_info("B", TensorProto.UINT8, [n, 2 * k]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
            )
            for policy in ("0", "1"):
                session = _session(model, "CUDAExecutionProvider", allow_unrounded_gemv=policy)
                for m in (1, 3, 8, 9):
                    with self.subTest(dtype=dtype, policy=policy, m=m):
                        a = _round_to_dtype(rng.standard_normal((m, k)).astype(np.float32), dtype)
                        got = session.run(None, {"A_f32": a, "B": w.view(np.uint8)})[0]
                        weight = _round_to_dtype(w.astype(np.float32), dtype) if (m == 9 or policy == "0") else w
                        ref = a.astype(np.float64) @ weight.astype(np.float64).T
                        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-3)

    def test_matmul_packed_f16_small_n_float_output_activations(self):
        k, n = 32, 16
        w = np.zeros((n, k), dtype=np.float16)
        w[:, :2] = [1.0, np.float16(0.33325)]
        a = np.zeros((8, k), dtype=np.float32)
        a[:, :2] = 1.0
        raw_sum = np.float32(w[0, 0]) + np.float32(w[0, 1])
        for dtype in self.activation_dtypes:
            rounded_sum = _round_to_dtype(np.array([raw_sum]), dtype)[0]
            for act in ("relu2", "silu", "softcap"):
                attrs = {"activation_type": act}
                if act == "softcap":
                    attrs["softcap"] = 0.7
                model = _model(
                    [
                        helper.make_node("Cast", ["A_f32"], ["A"], to=dtype),
                        helper.make_node(
                            "MatMulPacked",
                            ["A", "B"],
                            ["Y"],
                            domain="com.microsoft",
                            K=k,
                            N=n,
                            packed_type=1,
                            output_dtype=TensorProto.FLOAT,
                            **attrs,
                        ),
                    ],
                    [
                        helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                        helper.make_tensor_value_info("B", TensorProto.UINT8, [n, 2 * k]),
                    ],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
                )
                session = _session(model, "CUDAExecutionProvider")

                def activate(v, act=act):
                    if act == "relu2":
                        return np.maximum(v, 0) ** 2
                    if act == "silu":
                        return v / (1 + np.exp(-v))
                    return 0.7 * np.tanh(v / 0.7)

                expected = activate(rounded_sum)
                self.assertGreater(abs(expected - activate(raw_sum)), 1e-6)
                self.assertGreater(abs(expected - _round_to_dtype(np.array([expected]), dtype)[0]), 1e-6)
                for rows in (1, 3, 8):
                    with self.subTest(dtype=dtype, activation=act, rows=rows):
                        got = session.run(None, {"A_f32": a[:rows], "B": w.view(np.uint8)})[0]
                        np.testing.assert_allclose(got, expected, rtol=0, atol=2e-6)

    def test_matmul_packed_gemv_multirow_k_split(self):
        rng = np.random.default_rng(126)
        n = 513
        for k in (2560, 2816):
            for gtype, bel, bbytes in ((8, 32, 34), (14, 256, 210)):
                raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes, quant_scale=2**-10)
                weights = _dequantize_weights(raw, k, gtype)
                for dtype in self.activation_dtypes:
                    model = _model(
                        [
                            helper.make_node(
                                "MatMulPacked", ["A", "B"], ["Y"], domain="com.microsoft", K=k, N=n, packed_type=gtype
                            )
                        ],
                        [
                            helper.make_tensor_value_info("A", dtype, ["M", k]),
                            helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
                        ],
                        [helper.make_tensor_value_info("Y", dtype, ["M", n])],
                    )
                    so = ort.SessionOptions()
                    so.add_session_config_entry("ep.cuda.matmul_packed_allow_unrounded_gemv", "1")
                    session = ort.InferenceSession(
                        model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                    )
                    for a_offset, b_offset in ((0, 0), (2, 1)):
                        for m in (2, 3, 4, 7, 8):
                            with self.subTest(k=k, gtype=gtype, dtype=dtype, a_offset=a_offset, m=m):
                                a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, dtype)
                                got = _run_cuda_bound(
                                    session,
                                    {
                                        "A": (dtype, _activation_storage(a, dtype), a_offset),
                                        "B": (TensorProto.UINT8, raw, b_offset),
                                    },
                                    (m, n),
                                    dtype,
                                )
                                ref = _round_to_dtype(a @ weights.T, dtype)
                                np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)

        # Split-K cancellation regression: K=2560, N=512, unrounded BF16 GEMV with entries {0, 256, 512}
        # set to {2^20, -2^20, 2^-5} must preserve the 0.03125 residual across M=2 split-K reduction.
        if TensorProto.BFLOAT16 in self.activation_dtypes:
            k_cancel, n_cancel = 2560, 512
            w_row = np.zeros((1, k_cancel), dtype=np.float32)
            w_row[0, 0] = 2.0**20
            w_row[0, 256] = -(2.0**20)
            w_row[0, 512] = 2.0**-5
            raw_cancel = np.repeat(w_row.view(np.uint8), n_cancel, axis=0)
            model_cancel = _model(
                [
                    helper.make_node(
                        "MatMulPacked",
                        ["A", "B"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k_cancel,
                        N=n_cancel,
                        packed_type=0,
                    )
                ],
                [
                    helper.make_tensor_value_info("A", TensorProto.BFLOAT16, ["M", k_cancel]),
                    helper.make_tensor_value_info("B", TensorProto.UINT8, [n_cancel, raw_cancel.shape[1]]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.BFLOAT16, ["M", n_cancel])],
            )
            so_cancel = ort.SessionOptions()
            so_cancel.add_session_config_entry("ep.cuda.matmul_packed_allow_unrounded_gemv", "1")
            sess_cancel = ort.InferenceSession(
                model_cancel.SerializeToString(), sess_options=so_cancel, providers=["CUDAExecutionProvider"]
            )
            a_ones = np.ones((2, k_cancel), dtype=np.float32)
            got_cancel = _run_cuda_bound(
                sess_cancel,
                {
                    "A": (TensorProto.BFLOAT16, _activation_storage(a_ones, TensorProto.BFLOAT16), 0),
                    "B": (TensorProto.UINT8, raw_cancel, 0),
                },
                (2, n_cancel),
                TensorProto.BFLOAT16,
            )
            np.testing.assert_allclose(got_cancel, np.full((2, n_cancel), 0.03125, dtype=np.float32), rtol=0, atol=0)

        # Split-K infinity regression: +/-inf in either K-half with positive finite weights must preserve IEEE
        # +/-inf across compensated accumulation rather than producing NaN from (v - t).
        k_inf, n_inf = 2560, 512
        raw_inf = np.ones((n_inf, k_inf), dtype=np.float16).view(np.uint8)
        for dtype in self.activation_dtypes:
            model_inf = _model(
                [
                    helper.make_node(
                        "MatMulPacked",
                        ["A", "B"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k_inf,
                        N=n_inf,
                        packed_type=1,
                    )
                ],
                [
                    helper.make_tensor_value_info("A", dtype, ["M", k_inf]),
                    helper.make_tensor_value_info("B", TensorProto.UINT8, [n_inf, raw_inf.shape[1]]),
                ],
                [helper.make_tensor_value_info("Y", dtype, ["M", n_inf])],
            )
            so_inf = ort.SessionOptions()
            so_inf.add_session_config_entry("ep.cuda.matmul_packed_allow_unrounded_gemv", "1")
            sess_inf = ort.InferenceSession(
                model_inf.SerializeToString(), sess_options=so_inf, providers=["CUDAExecutionProvider"]
            )
            for m in (2, 3):
                with self.subTest(case="splitk_inf", dtype=dtype, m=m):
                    a_inf = np.ones((m, k_inf), dtype=np.float32)
                    a_inf[0, 0] = np.inf
                    a_inf[1, 2000] = -np.inf
                    got_inf = _run_cuda_bound(
                        sess_inf,
                        {
                            "A": (dtype, _activation_storage(a_inf, dtype), 0),
                            "B": (TensorProto.UINT8, raw_inf, 0),
                        },
                        (m, n_inf),
                        dtype,
                    )
                    self.assertTrue(np.all(np.isposinf(got_inf[0])))
                    self.assertTrue(np.all(np.isneginf(got_inf[1])))
                    if m == 3:
                        np.testing.assert_allclose(
                            got_inf[2], np.full((n_inf,), float(k_inf), dtype=np.float32), rtol=0, atol=0
                        )

    def test_matmul_packed_rounded_bf16_alignment_fallbacks(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(34002)
        k, dtype = 256, TensorProto.BFLOAT16
        # K=256 gives Q8 a 16-byte-aligned row stride, so B+1 alone
        # disables its vector record loads. NVFP4 N>=8192 stages on SM90.
        for gtype, bel, bbytes in ((8, 32, 34), (40, 64, 36)):
            for n in (35, 8193):
                row_bytes = (k // bel) * bbytes
                if gtype == 40:
                    raw = rng.integers(0, 256, (n, row_bytes), dtype=np.uint8)
                    raw.reshape(n, k // 64, 36)[..., :4] &= 0x7F
                    weights = _nvfp4_reference(raw, k)
                else:
                    raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes, quant_scale=0.019)
                    weights = _dequantize_weights(raw, k, gtype)
                model = _bound_matmul_model(k, n, row_bytes, gtype, dtype)
                session = _session(model, "CUDAExecutionProvider")
                for m in (1, 8):
                    a = np.zeros((m, k), dtype=np.float32)
                    a[np.arange(m), (np.arange(m) * 37 + 9) % k] = 1
                    ref = _round_to_dtype(a @ _round_to_dtype(weights, dtype).T, dtype)
                    aligned = None
                    for a_offset, b_offset in ((0, 0), (2, 0), (0, 1), (2, 1)):
                        with self.subTest(gtype=gtype, n=n, m=m, a_offset=a_offset, b_offset=b_offset):
                            got = _run_cuda_bound(
                                session,
                                {
                                    "A": (dtype, _activation_storage(a, dtype), a_offset),
                                    "B": (TensorProto.UINT8, raw, b_offset),
                                },
                                (m, n),
                                dtype,
                            )
                            np.testing.assert_array_equal(got, ref)
                            if aligned is None:
                                aligned = got
                            else:
                                np.testing.assert_array_equal(got.view(np.uint32), aligned.view(np.uint32))

    def test_moe_packed_relu_iq2_aligned_input_fallback(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(234002)
        dtype, hidden, intermediate = TensorProto.BFLOAT16, 1024, 256
        channel = 253
        gate = _make_synthetic_gguf_rows(rng, intermediate, hidden, 16, 256, 66, quant_scale=2**-5)
        # One surviving FC1 channel makes both projections exact single-product
        # oracles, so any alignment/dispatch difference is a bitwise failure.
        gate.reshape(intermediate, hidden // 256, 66)[:channel, :, :2] = 0
        gate.reshape(intermediate, hidden // 256, 66)[channel + 1 :, :, :2] = 0
        down = _make_synthetic_gguf_rows(rng, hidden, intermediate, 16, 256, 66, quant_scale=2**-7)
        gate_weights, down_weights = (
            _round_to_dtype(_dequantize_weights(w, k, 16), dtype) for w, k in ((gate, hidden), (down, intermediate))
        )
        gate, down = gate[None], down[None]
        model = _model(
            [
                helper.make_node(
                    "MoEPacked",
                    ["X", "R", "G", "", "D", "W"],
                    ["Y"],
                    domain="com.microsoft",
                    k=1,
                    normalize_routing_weights=0,
                    activation_type="relu_squared",
                    gate_type=16,
                    down_type=16,
                )
            ],
            [
                helper.make_tensor_value_info("X", dtype, ["M", hidden]),
                helper.make_tensor_value_info("R", TensorProto.FLOAT, ["M", 1]),
                helper.make_tensor_value_info("G", TensorProto.UINT8, list(gate.shape)),
                helper.make_tensor_value_info("D", TensorProto.UINT8, list(down.shape)),
                helper.make_tensor_value_info("W", TensorProto.FLOAT, ["M", 1]),
            ],
            [helper.make_tensor_value_info("Y", dtype, ["M", hidden])],
        )
        session = _session(model, "CUDAExecutionProvider")
        previous = None
        for m in (8, 9):
            x = np.zeros((m, hidden), dtype=np.float32)
            x[np.arange(m), (np.arange(m) * 29 + 13) % hidden] = 1
            fc1 = _round_to_dtype(x @ gate_weights.T, dtype)
            activation = _round_to_dtype(np.maximum(fc1, 0) ** 2, dtype)
            ref = _round_to_dtype(activation @ down_weights.T, dtype)
            aligned = None
            for offset in (0, 2):
                with self.subTest(m=m, input_offset=offset):
                    got = _run_cuda_bound(
                        session,
                        {
                            "X": (dtype, _activation_storage(x, dtype), offset),
                            "R": (TensorProto.FLOAT, np.zeros((m, 1), dtype=np.float32), 0),
                            "G": (TensorProto.UINT8, gate, 1),
                            "D": (TensorProto.UINT8, down, 1),
                            "W": (TensorProto.FLOAT, np.ones((m, 1), dtype=np.float32), 0),
                        },
                        (m, hidden),
                        dtype,
                    )
                    np.testing.assert_array_equal(got, ref)
                    if aligned is None:
                        aligned = got
                    else:
                        np.testing.assert_array_equal(got.view(np.uint32), aligned.view(np.uint32))
                    if previous is not None:
                        np.testing.assert_array_equal(got[:8].view(np.uint32), previous.view(np.uint32))
            previous = aligned

    def test_moe_packed_unaligned_buffers(self):
        rng = np.random.default_rng(1000)
        num_experts, hidden_size, inter_size = 2, 256, 256
        for dtype in self.activation_dtypes:
            for formats in (((1, 1, 2),) * 3, ((17, 256, 74), (17, 256, 74), (8, 32, 34))):
                raw_weights, weights = [], []
                for out_size, k, (gtype, bel, bbytes) in zip(
                    (inter_size, inter_size, hidden_size), (hidden_size, hidden_size, inter_size), formats, strict=True
                ):
                    raw = _make_synthetic_gguf_rows(rng, num_experts * out_size, k, gtype, bel, bbytes)
                    raw = raw.reshape(num_experts, out_size, -1)
                    raw_weights.append(raw)
                    weights.append(_dequantize_weights(raw, k, gtype))
                model = _model(
                    [
                        helper.make_node(
                            "MoEPacked",
                            ["X", "R", "G", "U", "D"],
                            ["Y"],
                            domain="com.microsoft",
                            k=2,
                            gate_type=formats[0][0],
                            up_type=formats[1][0],
                            down_type=formats[2][0],
                        )
                    ],
                    [
                        helper.make_tensor_value_info("X", dtype, ["M", hidden_size]),
                        helper.make_tensor_value_info("R", dtype, ["M", num_experts]),
                        *[
                            helper.make_tensor_value_info(name, TensorProto.UINT8, list(raw.shape))
                            for name, raw in zip(("G", "U", "D"), raw_weights, strict=True)
                        ],
                    ],
                    [helper.make_tensor_value_info("Y", dtype, ["M", hidden_size])],
                )
                session = _session(model, "CUDAExecutionProvider")
                for m in (4, 48):
                    with self.subTest(dtype=dtype, formats=formats, m=m):
                        x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                        logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                        inputs = {
                            "X": (dtype, _activation_storage(x, dtype), 2),
                            "R": (dtype, _activation_storage(logits, dtype), 2),
                        }
                        inputs.update(
                            {
                                name: (TensorProto.UINT8, raw, 1)
                                for name, raw in zip(("G", "U", "D"), raw_weights, strict=True)
                            }
                        )
                        got = _run_cuda_bound(session, inputs, (m, hidden_size), dtype)
                        ref = _moe_reference(x, logits, *weights, 2, dtype, True)
                        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    def test_matmul_nbits_prefill_offset_bindings(self):
        # Prefill (M = 512) MatMulNBits with the default dispatch options reaches the fpA_intB CUTLASS GEMM on most
        # GPUs (including SM120, where W8A8 also starts at M = 512 but needs aligned rows). A and Y bound at an
        # element offset must give the same result as aligned bindings instead of failing CUTLASS's alignment check.
        rng = np.random.default_rng(1002)
        m, n, k, block = 512, 256, 512, 32
        for bits in (4, 8):
            q = rng.integers(0, 1 << bits, size=(n, k), dtype=np.uint8)
            if bits == 4:
                packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8).reshape(n, k // block, block // 2)
            else:
                packed = q.reshape(n, k // block, block)
            for dtype in self.activation_dtypes:
                scales = _round_to_dtype(rng.uniform(0.001, 0.004, size=(n, k // block)).astype(np.float32), dtype)
                deq = (q.astype(np.float32) - (1 << (bits - 1))) * np.repeat(scales, block, axis=1)
                scale_init = (
                    helper.make_tensor("S", dtype, list(scales.shape), _f32_to_bf16_u16(scales).tobytes(), raw=True)
                    if dtype == TensorProto.BFLOAT16
                    else numpy_helper.from_array(scales.astype(np.float16), "S")
                )
                graph = helper.make_graph(
                    [
                        helper.make_node(
                            "MatMulNBits",
                            ["A", "B", "S"],
                            ["Y"],
                            domain="com.microsoft",
                            K=k,
                            N=n,
                            bits=bits,
                            block_size=block,
                        )
                    ],
                    "matmul_nbits_offsets",
                    [helper.make_tensor_value_info("A", dtype, ["M", k])],
                    [helper.make_tensor_value_info("Y", dtype, ["M", n])],
                    [numpy_helper.from_array(packed, "B"), scale_init],
                )
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                )
                options = ort.SessionOptions()
                options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                options.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
                session = ort.InferenceSession(
                    model.SerializeToString(), sess_options=options, providers=["CUDAExecutionProvider"]
                )
                a = rng.standard_normal((m, k), dtype=np.float32) * 0.5
                ref = _round_to_dtype(a, dtype) @ deq.T
                for offset in (0, 2):
                    with self.subTest(bits=bits, dtype=dtype, offset=offset):
                        got = _run_cuda_bound(
                            session, {"A": (dtype, _activation_storage(a, dtype), offset)}, (m, n), dtype, offset
                        )
                        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)

    def test_moe_packed_graph_replay_active_rows_output_alignment(self):
        # Replays of a captured decode read the active row count from ep.cuda.decode_active_rows_ptr, and the router
        # fills only the active rows. The finalize must skip the other rows both when the output is 16-byte aligned
        # (vectorized finalize) and when it is only element-aligned (scalar finalize).
        rng = np.random.default_rng(1001)
        num_experts, hidden_size, inter_size, top_k, rows = 256, 256, 256, 2, 8
        gtype, block_elements, block_bytes = 8, 32, 34
        raw_weights, weights = [], []
        for out_size, k in ((inter_size, hidden_size), (inter_size, hidden_size), (hidden_size, inter_size)):
            raw = _make_synthetic_gguf_rows(rng, num_experts * out_size, k, gtype, block_elements, block_bytes)
            raw = raw.reshape(num_experts, out_size, -1)
            raw_weights.append(raw)
            weights.append(_dequantize_weights(raw, k, gtype))
        output_bytes = rows * hidden_size * 2
        sentinel = 7.0
        for dtype in self.activation_dtypes:
            model = _model(
                [
                    helper.make_node(
                        "MoEPacked",
                        ["X", "R", "G", "U", "D"],
                        ["Y"],
                        domain="com.microsoft",
                        k=top_k,
                        normalize_routing_weights=1,
                        activation_type="swiglu",
                        gate_type=gtype,
                        up_type=gtype,
                        down_type=gtype,
                    )
                ],
                [
                    helper.make_tensor_value_info("X", dtype, [rows, hidden_size]),
                    helper.make_tensor_value_info("R", dtype, [rows, num_experts]),
                    *[
                        helper.make_tensor_value_info(name, TensorProto.UINT8, list(raw.shape))
                        for name, raw in zip(("G", "U", "D"), raw_weights, strict=True)
                    ],
                ],
                [helper.make_tensor_value_info("Y", dtype, [rows, hidden_size])],
            )
            x = rng.standard_normal((rows, hidden_size), dtype=np.float32) * 0.2
            logits = rng.standard_normal((rows, num_experts), dtype=np.float32)
            inputs = {
                "X": (dtype, _activation_storage(x, dtype)),
                "R": (dtype, _activation_storage(logits, dtype)),
                **{name: (TensorProto.UINT8, raw) for name, raw in zip(("G", "U", "D"), raw_weights, strict=True)},
            }
            sentinel_bytes = (
                _activation_storage(np.full((rows, hidden_size), sentinel, dtype=np.float32), dtype)
                .view(np.uint8)
                .ravel()
            )
            for output_offset in (0, 2):
                with self.subTest(dtype=dtype, output_offset=output_offset):
                    options = ort.SessionOptions()
                    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                    session = ort.InferenceSession(
                        model.SerializeToString(),
                        sess_options=options,
                        providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})],
                    )
                    # Driver-API buffers work with both the in-tree and the plugin CUDA EP.
                    binding = session.io_binding()
                    owners = {}
                    for name, (elem_type, raw_values) in inputs.items():
                        values = np.ascontiguousarray(raw_values)
                        owners[name] = _CudaDriverBuffer(values.nbytes)
                        owners[name].copy_from_numpy(values)
                        binding.bind_input(name, "cuda", 0, elem_type, list(values.shape), owners[name].data_ptr())
                    output_storage = _CudaDriverBuffer(output_bytes + 16)
                    binding.bind_output(
                        "Y", "cuda", 0, dtype, [rows, hidden_size], output_storage.data_ptr() + output_offset
                    )
                    word = _CudaDriverBuffer(8)
                    run_options = ort.RunOptions()
                    run_options.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(word.data_ptr()))

                    def run(
                        active_word,
                        word=word,
                        output_storage=output_storage,
                        session=session,
                        binding=binding,
                        run_options=run_options,
                        output_offset=output_offset,
                        sentinel_bytes=sentinel_bytes,
                        dtype=dtype,
                    ):
                        word.copy_from_numpy(np.array([active_word], dtype=np.int64))
                        storage = np.zeros(output_bytes + 16, dtype=np.uint8)
                        storage[output_offset : output_offset + output_bytes] = sentinel_bytes
                        output_storage.copy_from_numpy(storage)
                        _CudaDriverBuffer.sync()
                        session.run_with_iobinding(binding, run_options)
                        _CudaDriverBuffer.sync()
                        raw = output_storage.to_numpy_u8()[output_offset : output_offset + output_bytes]
                        if dtype == TensorProto.BFLOAT16:
                            return _bf16_u16_to_f32(raw.view(np.uint16)).reshape(rows, hidden_size)
                        return raw.view(np.float16).astype(np.float32).reshape(rows, hidden_size)

                    # Warm-up runs and the capture compute every row.
                    for _ in range(3):
                        run(0)
                    for active_word in (5, 2, 7, 0, 256 + 3, 1):
                        active = active_word if 0 < active_word < rows else rows
                        got = run(active_word)
                        ref = _moe_reference(x[:active], logits[:active], *weights, top_k, dtype, True)
                        np.testing.assert_allclose(got[:active], ref, rtol=2e-2, atol=2e-3, err_msg=f"{active_word=}")
                        np.testing.assert_array_equal(got[active:], sentinel, err_msg=f"{active_word=}")

    def _require_moe_offload(self):
        # MoE offload requires SM80+, which is exactly when BF16 activations are enabled for this suite.
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("MoE offload requires compute capability 8.0 or higher")

    def test_moe_packed_cuda_offload_parity(self):
        self._require_moe_offload()
        num_experts = 16
        hidden_size = 256
        inter_size = 64
        top_k = 4
        formats = ((16, 256, 66), (16, 256, 66), (42, 64, 18))
        rng = np.random.default_rng(1234)
        raw_weights = []
        weights = []
        for out_size, k, (gtype, bel, bbytes) in zip(
            (inter_size, inter_size, hidden_size), (hidden_size, hidden_size, inter_size), formats, strict=True
        ):
            raw = _make_synthetic_gguf_rows(rng, num_experts * out_size, k, gtype, bel, bbytes)
            raw = raw.reshape(num_experts, out_size, -1)
            raw_weights.append(raw)
            weights.append(_dequantize_weights(raw, k, gtype))

        row_bytes = [w.shape[-1] for w in raw_weights]
        for dtype in self.activation_dtypes:
            model = _model(
                [
                    helper.make_node("Cast", ["X_f32"], ["X"], to=int(dtype)),
                    helper.make_node("Cast", ["R_f32"], ["R"], to=int(dtype)),
                    helper.make_node(
                        "MoEPacked",
                        ["X", "R", "G", "U", "D"],
                        ["Y"],
                        domain="com.microsoft",
                        k=top_k,
                        normalize_routing_weights=1,
                        activation_type="swiglu",
                        gate_type=formats[0][0],
                        up_type=formats[1][0],
                        down_type=formats[2][0],
                    ),
                    helper.make_node("Cast", ["Y"], ["Y_f32"], to=int(TensorProto.FLOAT)),
                ],
                [
                    helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden_size]),
                    helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, ["M", num_experts]),
                ],
                [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", hidden_size])],
            )
            for name, raw in zip(("G", "U", "D"), raw_weights, strict=True):
                model.graph.initializer.append(numpy_helper.from_array(raw, name=name))

            slot_bytes = sum(inter_size * rb for rb in row_bytes[:2]) + hidden_size * row_bytes[2]
            so = ort.SessionOptions()
            so.add_session_config_entry("session.moe.offload.mode", "required")
            so.add_session_config_entry("session.moe.offload.placement", "adaptive")
            so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
            so.add_session_config_entry("session.moe.offload.device_expert_bytes", str(6 * slot_bytes + 4096))
            sess_offload = ort.InferenceSession(
                model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
            )

            for m in (0, 1, 4, 32, 2049):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                got = sess_offload.run(None, {"X_f32": x, "R_f32": logits})[0]
                ref = _moe_reference(x, logits, *weights, top_k, dtype, True)
                np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    @staticmethod
    def _offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats, quant_scale=2**-7):
        raw_weights, weights = [], []
        for out_size, k, (gtype, bel, bbytes) in zip(
            (inter_size, inter_size, hidden_size), (hidden_size, hidden_size, inter_size), formats, strict=True
        ):
            raw = _make_synthetic_gguf_rows(rng, num_experts * out_size, k, gtype, bel, bbytes, quant_scale)
            raw = raw.reshape(num_experts, out_size, -1)
            raw_weights.append(raw)
            weights.append(_dequantize_weights(raw, k, gtype))
        slot_bytes = sum(w[0].nbytes for w in raw_weights)
        return raw_weights, weights, slot_bytes

    @staticmethod
    def _offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights):
        # X, R and Y are graph inputs/outputs so that I/O binding controls their device addresses.
        model = _model(
            [
                helper.make_node(
                    "MoEPacked",
                    ["X", "R", "G", "U", "D"],
                    ["Y"],
                    domain="com.microsoft",
                    k=top_k,
                    normalize_routing_weights=1,
                    activation_type="swiglu",
                    gate_type=formats[0][0],
                    up_type=formats[1][0],
                    down_type=formats[2][0],
                )
            ],
            [
                helper.make_tensor_value_info("X", dtype, ["M", hidden_size]),
                helper.make_tensor_value_info("R", dtype, ["M", num_experts]),
            ],
            [helper.make_tensor_value_info("Y", dtype, ["M", hidden_size])],
        )
        for name, raw in zip(("G", "U", "D"), raw_weights, strict=True):
            model.graph.initializer.append(numpy_helper.from_array(raw, name=name))
        return model

    @staticmethod
    def _offload_session(model, resident_bytes, provider_options=None):
        so = ort.SessionOptions()
        so.add_session_config_entry("session.moe.offload.mode", "required")
        so.add_session_config_entry("session.moe.offload.placement", "adaptive")
        so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
        so.add_session_config_entry("session.moe.offload.device_expert_bytes", str(resident_bytes))
        ep_opts = {}
        for k, v in (provider_options or {}).items():
            if k.startswith(("session.", "ep.")):
                so.add_session_config_entry(k, str(v))
            else:
                ep_opts[k] = v
        return ort.InferenceSession(
            model.SerializeToString(),
            sess_options=so,
            providers=[("CUDAExecutionProvider", ep_opts)],
        )

    def test_moe_packed_cuda_offload_unaligned_buffers_and_small_prefill(self):
        self._require_moe_offload()
        # 64 experts with 8 resident: prefill with <= 128 routes checks the tile-descriptor workspace bound, and
        # element-aligned I/O-bound buffers check the cold-input copy and both offload finalizers.
        num_experts, hidden_size, inter_size, top_k = 64, 256, 64, 2
        formats = ((16, 256, 66), (16, 256, 66), (42, 64, 18))
        rng = np.random.default_rng(2024)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
        for dtype in self.activation_dtypes:
            model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
            session = self._offload_session(model, 8 * slot_bytes + 4096)
            for m in (1, 4, 17, 48):
                with self.subTest(dtype=dtype, m=m):
                    x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                    logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                    inputs = {
                        "X": (dtype, _activation_storage(x, dtype), 2),
                        "R": (dtype, _activation_storage(logits, dtype), 2),
                    }
                    got = _run_cuda_bound(session, inputs, (m, hidden_size), dtype)
                    ref = _moe_reference(x, logits, *weights, top_k, dtype, True)
                    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    def test_moe_packed_cuda_offload_large_shapes(self):
        self._require_moe_offload()
        cases = [
            # FP16 hidden_size=4096 needs 64 KiB of FC1 activation staging, above the default shared-memory limit.
            (4, 4096, 64, 2, ((1, 1, 2), (1, 1, 2), (1, 1, 2)), 2**-7, (TensorProto.FLOAT16,)),
            # inter_size > 4096 with a down type that has no AVX2 kernel uses the scalar CPU dot product. A small
            # quantization scale bounds intermediate-rounding noise of the 4352-term sums.
            (2, 256, 4352, 1, ((16, 256, 66), (16, 256, 66), (8, 32, 34)), 2**-10, self.activation_dtypes),
        ]
        rng = np.random.default_rng(2025)
        for num_experts, hidden_size, inter_size, top_k, formats, quant_scale, dtypes in cases:
            raw_weights, weights, slot_bytes = self._offload_moe_weights(
                rng, num_experts, hidden_size, inter_size, formats, quant_scale
            )
            for dtype in dtypes:
                model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
                # No resident experts runs every decode route on the CPU; half resident mixes both paths.
                for resident in (0, num_experts // 2):
                    session = self._offload_session(model, resident * slot_bytes + 4096)
                    for m in (1, 4, 48):
                        with self.subTest(hidden=hidden_size, inter=inter_size, dtype=dtype, resident=resident, m=m):
                            x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                            logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                            inputs = {
                                "X": (dtype, _activation_storage(x, dtype), 0),
                                "R": (dtype, _activation_storage(logits, dtype), 0),
                            }
                            got = _run_cuda_bound(session, inputs, (m, hidden_size), dtype, output_offset=0)
                            ref = _moe_reference(x, logits, *weights, top_k, dtype, True)
                            self.assertTrue(np.all(np.isfinite(got)))
                            self.assertGreater(np.max(np.abs(ref)), 1e-2)
                            np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    def test_moe_packed_cuda_offload_graph_replay_after_warmup(self):
        self._require_moe_offload()
        # A CUDA graph captured during warm-up runs must still compute cold experts when replayed by live runs.
        num_experts, hidden_size, inter_size, top_k, m = 16, 256, 64, 4, 2
        formats = ((16, 256, 66), (16, 256, 66), (42, 64, 18))
        rng = np.random.default_rng(2026)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
        dtype = TensorProto.FLOAT16
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
        session = self._offload_session(model, 4 * slot_bytes + 4096, {"enable_cuda_graph": "1"})

        try:
            x_value = ort.OrtValue.ortvalue_from_numpy(np.zeros((m, hidden_size), dtype=np.float16), "cuda", 0)
            r_value = ort.OrtValue.ortvalue_from_numpy(np.zeros((m, num_experts), dtype=np.float16), "cuda", 0)
            y_value = ort.OrtValue.ortvalue_from_numpy(np.zeros((m, hidden_size), dtype=np.float16), "cuda", 0)
            binding = session.io_binding()
            binding.bind_ortvalue_input("X", x_value)
            binding.bind_ortvalue_input("R", r_value)
            binding.bind_ortvalue_output("Y", y_value)

            warmup = ort.RunOptions()
            warmup.add_run_config_entry("ep.cuda.qmoe_in_warmup", "1")
            for _ in range(3):
                x_value.update_inplace(rng.standard_normal((m, hidden_size), dtype=np.float32).astype(np.float16) * 0.2)
                r_value.update_inplace(rng.standard_normal((m, num_experts), dtype=np.float32).astype(np.float16))
                session.run_with_iobinding(binding, warmup)

            for _ in range(3):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                x_value.update_inplace(x.astype(np.float16))
                r_value.update_inplace(logits.astype(np.float16))
                session.run_with_iobinding(binding)
                got = y_value.numpy().astype(np.float32)
                ref = _moe_reference(x, logits, *weights, top_k, dtype, True)
                np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)
        except RuntimeError:
            dev_id = session.get_input_memory_infos()[0].device_id
            x_dev = _CudaDriverBuffer(m * hidden_size * 2, dev_id)
            r_dev = _CudaDriverBuffer(m * num_experts * 2, dev_id)
            y_dev = _CudaDriverBuffer(m * hidden_size * 2, dev_id)
            x_dev.copy_from_numpy(np.zeros((m, hidden_size), dtype=np.float16))
            r_dev.copy_from_numpy(np.zeros((m, num_experts), dtype=np.float16))
            y_dev.copy_from_numpy(np.zeros((m, hidden_size), dtype=np.float16))
            binding = session.io_binding()
            binding.bind_input("X", "cuda", dev_id, dtype, (m, hidden_size), x_dev.data_ptr())
            binding.bind_input("R", "cuda", dev_id, dtype, (m, num_experts), r_dev.data_ptr())
            binding.bind_output("Y", "cuda", dev_id, dtype, (m, hidden_size), y_dev.data_ptr())

            warmup = ort.RunOptions()
            warmup.add_run_config_entry("ep.cuda.qmoe_in_warmup", "1")
            for _ in range(3):
                x_dev.copy_from_numpy(rng.standard_normal((m, hidden_size), dtype=np.float32).astype(np.float16) * 0.2)
                r_dev.copy_from_numpy(rng.standard_normal((m, num_experts), dtype=np.float32).astype(np.float16))
                _CudaDriverBuffer.sync()
                session.run_with_iobinding(binding, warmup)
                _CudaDriverBuffer.sync()

            for _ in range(3):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                x_dev.copy_from_numpy(x.astype(np.float16))
                r_dev.copy_from_numpy(logits.astype(np.float16))
                _CudaDriverBuffer.sync()
                session.run_with_iobinding(binding)
                _CudaDriverBuffer.sync()
                got = y_dev.to_numpy_u8().view(np.float16).reshape(m, hidden_size).astype(np.float32)
                ref = _moe_reference(x, logits, *weights, top_k, dtype, True)
                np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    def test_moe_packed_cuda_graph_after_elastic_eviction(self):
        self._require_moe_offload()
        if not _cuda_vmm_supported(0):
            self.skipTest("CUDA Driver VMM API not available on this host")
        num_experts, hidden_size, inter_size, top_k, m = 16, 512, 1024, 4, 2
        formats = ((16, 256, 66), (16, 256, 66), (42, 64, 18))
        rng = np.random.default_rng(2027)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
        dtype = TensorProto.FLOAT16
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
        with tempfile.TemporaryDirectory() as work_dir:
            profile_path = os.path.join(work_dir, "profile")
            with open(profile_path, "wb") as profile:
                profile.write(struct.pack("<6I", 0x50525453, 1, 1, num_experts, num_experts, num_experts))
                profile.writelines(struct.pack("<2H", 0, expert) for expert in reversed(range(num_experts)))
            session = self._offload_session(
                model,
                num_experts * slot_bytes + (1 << 20),
                {
                    "enable_cuda_graph": "1",
                    "session.moe.offload.placement": "static",
                    "session.moe.offload.popularity_file": profile_path,
                    "session.moe.offload.elastic_reclaim_bytes": str(8 * slot_bytes),
                },
            )
            self.assertEqual(session.get_provider_options()["CUDAExecutionProvider"]["enable_cuda_graph"], "1")
            reclaim = self._loaded_cuda_ep_function("OrtCudaMoeTrySetDeviceElasticReclaimBytes")
            if reclaim is None:
                self.skipTest("CUDA elastic reclaim API is not exported")
            reclaim.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
            reclaim.restype = ctypes.c_int

            x = (rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2).astype(np.float16)
            logits = np.full((m, num_experts), -10, dtype=np.float16)
            logits[:, :top_k] = np.arange(top_k, dtype=np.float16)
            ref = _moe_reference(x.astype(np.float32), logits.astype(np.float32), *weights, top_k, dtype, True)
            dev_id = session.get_input_memory_infos()[0].device_id
            x_dev = _CudaDriverBuffer(x.nbytes, dev_id)
            r_dev = _CudaDriverBuffer(logits.nbytes, dev_id)
            y_dev = _CudaDriverBuffer(x.nbytes, dev_id)
            x_dev.copy_from_numpy(x)
            r_dev.copy_from_numpy(logits)
            binding = session.io_binding()
            binding.bind_input("X", "cuda", dev_id, dtype, x.shape, x_dev.data_ptr())
            binding.bind_input("R", "cuda", dev_id, dtype, logits.shape, r_dev.data_ptr())
            binding.bind_output("Y", "cuda", dev_id, dtype, x.shape, y_dev.data_ptr())

            for _ in range(4):
                session.run_with_iobinding(binding)
            np.testing.assert_allclose(y_dev.to_numpy_u8().view(np.float16).reshape(x.shape), ref, rtol=2e-2, atol=2e-3)
            evicted = ctypes.c_uint64()
            try:
                self.assertEqual(reclaim(dev_id, 8 * slot_bytes, ctypes.byref(evicted)), 0)
                self.assertGreater(evicted.value, 0)
                for _ in range(4):
                    session.run_with_iobinding(binding)
                    got = y_dev.to_numpy_u8().view(np.float16).reshape(x.shape)
                    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)
            finally:
                self.assertEqual(reclaim(dev_id, 0, None), 0)

    # Formats that route decode work through every CPU cold-expert kernel family: dual-row and two-channel gate/up
    # kernels, four-column and single-row FC2 kernels, mixed gate/up types, and the scalar fallback.
    _CPU_COLD_EXPERT_FORMATS = (
        ((22, 256, 82), (22, 256, 82), (20, 32, 18)),  # IQ2_S / IQ4_NL
        ((16, 256, 66), (16, 256, 66), (42, 64, 18)),  # IQ2_XXS / Q2_0
        ((18, 256, 98), (18, 256, 98), (6, 32, 22)),  # IQ3_XXS / Q5_0
        ((17, 256, 74), (17, 256, 74), (23, 256, 136)),  # IQ2_XS / IQ4_XS
        ((23, 256, 136), (23, 256, 136), (22, 256, 82)),  # IQ4_XS / IQ2_S
        ((20, 32, 18), (42, 64, 18), (16, 256, 66)),  # IQ4_NL + Q2_0 / IQ2_XXS
        ((6, 32, 22), (18, 256, 98), (17, 256, 74)),  # Q5_0 + IQ3_XXS / IQ2_XS
        ((8, 32, 34), (2, 32, 18), (18, 256, 98)),  # Q8_0 + Q4_0 (scalar) / IQ3_XXS
    )

    def _assert_rounding_parity(self, got, expected, dtype):
        # With identical rounding points only rare one-ulp flips from summation order remain, while a missing or extra
        # rounding to the activation type changes a large fraction of the outputs.
        ulp = 2.0**-7 if dtype == TensorProto.BFLOAT16 else 2.0**-10
        row_scale = np.abs(expected).max(axis=-1, keepdims=True)
        self.assertGreater(float(row_scale.min()), 0.0)
        self.assertLessEqual(float(np.max(np.abs(got - expected) / (ulp * row_scale))), 2.0)
        self.assertLessEqual(float(np.mean(got != expected)), 0.05)

    def _run_offload_decode_rows(self, session, x, logits, dtype, offset=0):
        inputs = {
            "X": (dtype, _activation_storage(x, dtype), offset),
            "R": (dtype, _activation_storage(logits, dtype), offset),
        }
        return _run_cuda_bound(session, inputs, x.shape, dtype, output_offset=offset)

    def test_moe_packed_cuda_offload_cpu_kernels_match_reference(self):
        self._require_moe_offload()
        # No resident experts runs every decode route on the CPU, whose kernels keep the dequantized weights in FP32 and
        # round to the activation type where the CUDA kernels store it.
        num_experts, hidden_size, inter_size, top_k = 8, 256, 256, 4
        rng = np.random.default_rng(2027)
        for formats in self._CPU_COLD_EXPERT_FORMATS:
            raw_weights, weights, _ = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
            for dtype in self.activation_dtypes:
                model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
                session = self._offload_session(model, 4096, {"session.moe.offload.async_max_tokens": "16"})
                got, ref = [], []
                # One, three, and sixteen rows cover single-row, paired-row, and odd-row kernel tails.
                for m in (1, 3, 16):
                    x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                    logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                    got.append(self._run_offload_decode_rows(session, x, logits, dtype))
                    # Large negative IQ4_XS gate sums overflow exp(-g); SwiGLU is then zero, as in the kernels.
                    with np.errstate(over="ignore"):
                        ref.append(_moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=False))
                with self.subTest(formats=formats, dtype=dtype):
                    self._assert_rounding_parity(np.concatenate(got), np.concatenate(ref), dtype)

    def test_moe_packed_cuda_offload_multi_wave_bank_reuse(self):
        self._require_moe_offload()
        # With num_experts=8, resident=2, and prefill_wave_experts=1, up to 6 cold experts stream in 1-expert
        # waves within a single prefill invocation (reusing double-buffered gpu_bank[0..1] and d_wave_*[0..1]
        # across >= 4 nonempty waves).
        num_experts, hidden_size, inter_size, top_k = 8, 256, 256, 4
        formats = ((18, 256, 98), (18, 256, 98), (20, 32, 18))  # IQ3_XXS / IQ4_NL
        rng = np.random.default_rng(34114)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
        for dtype in self.activation_dtypes:
            model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
            session = self._offload_session(
                model,
                2 * slot_bytes + 4096,
                {"session.moe.offload.prefill_wave_experts": "1"},
            )
            for step, m in enumerate((20, 24, 36)):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                # Ensure at least 4 distinct cold experts (indices 2..7) are selected with varying route counts.
                for r in range(m):
                    c1 = 2 + ((r + step) % 6)
                    c2 = 2 + ((r + 2 * step + 1) % 6)
                    logits[r, c1] += 4.0
                    logits[r, c2] += 3.0
                got = self._run_offload_decode_rows(session, x, logits, dtype)
                ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=(m > 16))
                with self.subTest(dtype=dtype, step=step, m=m):
                    self._assert_rounding_parity(got, ref, dtype)

    def test_moe_packed_cuda_offload_fp16_preserves_small_signal(self):
        self._require_moe_offload()
        # Regression for H=1024, I=32 FP16 cold expert where input = [1, 1/512, 0, ...], gate/up select 512*x[1],
        # and down selects inter[0]: default cold decode must not quantize FP16 activations to Q8_0 (which would
        # zero out 1/512 next to 1.0).
        num_experts, hidden_size, inter_size, top_k = 2, 1024, 32, 1
        dtype = TensorProto.FLOAT16
        gate_f = np.zeros((num_experts, inter_size, hidden_size), dtype=np.float16)
        up_f = np.zeros((num_experts, inter_size, hidden_size), dtype=np.float16)
        down_f = np.zeros((num_experts, hidden_size, inter_size), dtype=np.float16)
        gate_f[:, 0, 1] = np.float16(512.0)
        up_f[:, 0, 1] = np.float16(512.0)
        down_f[:, 0, 0] = np.float16(1.0)
        raw_weights = [
            gate_f.view(np.uint8).reshape(num_experts, inter_size, -1),
            up_f.view(np.uint8).reshape(num_experts, inter_size, -1),
            down_f.view(np.uint8).reshape(num_experts, hidden_size, -1),
        ]
        formats = ((1, 1, 2), (1, 1, 2), (1, 1, 2))
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
        session = self._offload_session(model, 4096)
        x = np.zeros((2, hidden_size), dtype=np.float32)
        x[:, 0] = 1.0
        x[:, 1] = 1.0 / 512.0
        logits = np.array([[0.0, 4.0], [0.0, 4.0]], dtype=np.float32)
        got = self._run_offload_decode_rows(session, x, logits, dtype)
        expected_val = float(np.float16(1.0 / (1.0 + np.exp(-1.0))))
        np.testing.assert_allclose(got[:, 0], np.full((2,), expected_val, dtype=np.float32), rtol=5e-3, atol=5e-3)
        np.testing.assert_allclose(got[:, 1:], 0.0, rtol=0, atol=0)

    def test_moe_packed_cuda_offload_dense_bf16_q4_0_preserves_small_signal(self):
        self._require_moe_offload()
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires SM80+ BFLOAT16 support")
        # Regression for H=1024, I=256 dense BF16 cold expert with Q4_0 weights and all-nonzero input
        # [1, 1/512, ..., 1/512]: default cold decode must retain full FP32 dot arithmetic and produce 0.73046875
        # unless Q8 activation quantization is explicitly opted in.
        num_experts, hidden_size, inter_size, top_k = 2, 1024, 256, 1
        dtype = TensorProto.BFLOAT16

        def make_q4_0_zero(rows: int, k_dim: int) -> np.ndarray:
            arr = np.zeros((rows, k_dim // 32, 18), dtype=np.uint8)
            arr[:, :, 2:] = 0x88
            return arr

        def set_q4_0_single(arr: np.ndarray, row: int, col: int, scale: float):
            blk = arr[row, col // 32]
            blk[:2] = np.array([scale], dtype="<f2").view(np.uint8)
            blk[2:] = 0x88
            sub = col % 32
            if sub < 16:
                blk[2 + sub] = 0x89
            else:
                blk[2 + (sub - 16)] = 0x98

        gate_raw = make_q4_0_zero(num_experts * inter_size, hidden_size)
        up_raw = make_q4_0_zero(num_experts * inter_size, hidden_size)
        down_raw = make_q4_0_zero(num_experts * hidden_size, inter_size)
        for exp in range(num_experts):
            set_q4_0_single(gate_raw, exp * inter_size + 0, 1, 512.0)
            set_q4_0_single(up_raw, exp * inter_size + 0, 1, 512.0)
            set_q4_0_single(down_raw, exp * hidden_size + 0, 0, 1.0)
        raw_weights = [
            gate_raw.reshape(num_experts, inter_size, -1),
            up_raw.reshape(num_experts, inter_size, -1),
            down_raw.reshape(num_experts, hidden_size, -1),
        ]
        formats = ((2, 32, 18), (2, 32, 18), (2, 32, 18))
        slot_bytes = sum(w[0].nbytes for w in raw_weights)
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
        session = self._offload_session(model, 1 * slot_bytes + 4096)
        x = np.full((2, hidden_size), 1.0 / 512.0, dtype=np.float32)
        x[:, 0] = 1.0
        logits = np.array([[0.0, 4.0], [0.0, 4.0]], dtype=np.float32)
        got = self._run_offload_decode_rows(session, x, logits, dtype)
        expected_val = float(_round_to_dtype(np.array([1.0 / (1.0 + np.exp(-1.0))], dtype=np.float32), dtype)[0])
        self.assertEqual(expected_val, 0.73046875)
        np.testing.assert_allclose(got[:, 0], np.full((2,), expected_val, dtype=np.float32), rtol=0, atol=0)
        np.testing.assert_allclose(got[:, 1:], 0.0, rtol=0, atol=0)

    def test_moe_packed_cuda_offload_prefill_only_reclaims_cpu_pool(self):
        self._require_moe_offload()
        num_experts, hidden_size, inter_size, top_k = 4, 256, 64, 2
        formats = ((20, 32, 18), (20, 32, 18), (20, 32, 18))
        rng = np.random.default_rng(34117)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(
            rng, num_experts, hidden_size, inter_size, formats, quant_scale=2**-10
        )
        dtype = TensorProto.FLOAT16

        def spin_worker_ids():
            if not sys.platform.startswith("linux"):
                return set()
            ids = set()
            for tid in os.listdir("/proc/self/task"):
                try:
                    with open(f"/proc/self/task/{tid}/comm", encoding="utf-8") as f:
                        if f.read().strip() == "qmoe-spin":
                            ids.add(tid)
                except OSError:
                    # A transient thread can exit between listing /proc/self/task and reading comm.
                    continue
            return ids

        baseline = spin_worker_ids()
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
        for extra_cfg in (
            {"session.moe.offload.async_max_tokens": "0"},
            {"session.moe.offload.cpu_execution": "disabled"},
        ):
            session = self._offload_session(
                model,
                1 * slot_bytes + 4096,
                {
                    **extra_cfg,
                    "session.moe.offload.prefill_wave_experts": "1",
                    "session.moe.offload.cpu_threads": "4",
                },
            )
            x = rng.standard_normal((20, hidden_size), dtype=np.float32) * 0.2
            logits = np.tile(np.array([[-2.0, -1.5, 2.0, 1.0]], dtype=np.float32), (20, 1))
            got = self._run_offload_decode_rows(session, x, logits, dtype)
            ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=True)
            self._assert_rounding_parity(got, ref, dtype)
            if sys.platform.startswith("linux"):
                self.assertEqual(len(spin_worker_ids() - baseline), 3)
            del session
            gc.collect()
            if sys.platform.startswith("linux"):
                self.assertEqual(len(spin_worker_ids() - baseline), 0)

    def test_moe_packed_cuda_offload_large_hidden_batch4_q8_cold_decode(self):
        self._require_moe_offload()
        # Exercises Batch-4, Batch-4+1, Batch-4+Batch-2, and Batch-4+Batch-2+1 Q8 cold-expert routes (m in 4, 5, 6, 7)
        # with hidden_size=1024, inter_size=256 across IQ2_S, IQ3_XXS, and IQ4_NL in both FC1 and FC2.
        num_experts, hidden_size, inter_size, top_k = 4, 1024, 256, 2
        rng = np.random.default_rng(34115)
        format_combos = (
            ((22, 256, 82), (22, 256, 82), (20, 32, 18)),  # IQ2_S / IQ4_NL
            ((18, 256, 98), (18, 256, 98), (22, 256, 82)),  # IQ3_XXS / IQ2_S
            ((20, 32, 18), (20, 32, 18), (18, 256, 98)),  # IQ4_NL / IQ3_XXS
        )
        for formats in format_combos:
            raw_weights, weights, slot_bytes = self._offload_moe_weights(
                rng, num_experts, hidden_size, inter_size, formats, quant_scale=2**-10
            )
            for dtype in self.activation_dtypes:
                model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
                session = self._offload_session(
                    model,
                    1 * slot_bytes + 4096,
                    {"ep.cuda.moe_packed_cpu_q8_dot": "1"},
                )
                for m in (4, 5, 6, 7):
                    x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                    # Route all m tokens to cold experts 2 and 3 so cold expert 2 receives m routes (4, 5, 6, 7).
                    logits = np.tile(np.array([[-2.0, -1.5, 2.0, 1.0]], dtype=np.float32), (m, 1))
                    got = self._run_offload_decode_rows(session, x, logits, dtype)
                    single_rows = np.concatenate(
                        [
                            self._run_offload_decode_rows(session, x[r : r + 1], logits[r : r + 1], dtype)
                            for r in range(m)
                        ],
                        axis=0,
                    )
                    ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=False)
                    with self.subTest(formats=formats, dtype=dtype, m=m):
                        np.testing.assert_array_equal(got, single_rows)
                        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)

    def test_moe_packed_cuda_offload_cpu_wide_rows_match_narrow_rows(self):
        self._require_moe_offload()
        # ep.cuda.moe_packed_cpu_wide_rows decodes the weights of a cold expert once for the three to eight decode rows
        # routed to it instead of once per two or four rows; the results must not change.
        num_experts, hidden_size, inter_size, top_k = 4, 1024, 256, 2
        formats = ((18, 256, 98), (18, 256, 98), (22, 256, 82))  # IQ3_XXS / IQ2_S
        rng = np.random.default_rng(34117)
        raw_weights, _, slot_bytes = self._offload_moe_weights(
            rng, num_experts, hidden_size, inter_size, formats, quant_scale=2**-10
        )
        for dtype in self.activation_dtypes:
            model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
            narrow_session, wide_session = (
                self._offload_session(
                    model,
                    1 * slot_bytes + 4096,
                    {"ep.cuda.moe_packed_cpu_q8_dot": "1", "ep.cuda.moe_packed_cpu_wide_rows": wide_rows},
                )
                for wide_rows in ("0", "1")
            )
            for m in (3, 5, 8):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                # Every row routes to cold experts 2 and 3.
                logits = np.tile(np.array([[-2.0, -1.5, 2.0, 1.0]], dtype=np.float32), (m, 1))
                narrow = self._run_offload_decode_rows(narrow_session, x, logits, dtype)
                wide = self._run_offload_decode_rows(wide_session, x, logits, dtype)
                with self.subTest(dtype=dtype, m=m):
                    np.testing.assert_array_equal(wide, narrow)

    def test_moe_packed_cuda_offload_session_settings(self):
        if sys.platform == "win32" and os.environ.get("_ORT_QMOE_PRIORITY_TEST_CHILD") != "1":
            env = os.environ.copy()
            env["_ORT_QMOE_PRIORITY_TEST_CHILD"] = "1"
            subprocess.run(
                [sys.executable, __file__, f"{type(self).__name__}.{self._testMethodName}"],
                env=env,
                check=True,
                timeout=600,
            )
            return

        self._require_moe_offload()
        num_experts, hidden_size, inter_size, top_k = 4, 256, 256, 2
        formats = ((20, 32, 18), (20, 32, 18), (20, 32, 18))  # IQ4_NL
        rng = np.random.default_rng(34118)
        raw_weights, weights, _ = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
        dtype = TensorProto.BFLOAT16
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
        settings = {
            "ep.cuda.moe_packed_cpu_wide_rows": "1",
            "ep.cuda.moe_packed_cross_layer": "1",
            "ep.cuda.moe_packed_slot_policy": "pooled",
            "ep.cuda.moe_packed_promo_max": "32",
            "ep.cuda.moe_packed_promo_per_layer": "4",
            "ep.cuda.moe_packed_promo_pace_gbps": "40",
            "ep.cuda.moe_packed_host_vmm_prefault": "1",
            "ep.cuda.moe_packed_cpu_spin_us": "10000",
            "ep.cuda.moe_packed_l2_prefetch": "1",
            "ep.cuda.moe_packed_cpu_thread_priority": "highest",
        }
        # No resident experts: every decode route runs on the CPU.
        session = self._offload_session(model, 4096, settings)
        x = rng.standard_normal((4, hidden_size), dtype=np.float32) * 0.2
        logits = rng.standard_normal((4, num_experts), dtype=np.float32)
        got = self._run_offload_decode_rows(session, x, logits, dtype)
        ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=False)
        self._assert_rounding_parity(got, ref, dtype)
        if sys.platform == "win32":
            wake_x = np.tile(x, (16, 1))
            wake_logits = np.tile(logits, (16, 1))
            deadline = time.monotonic() + 10
            priorities = []
            while time.monotonic() < deadline:
                self._run_offload_decode_rows(session, wake_x, wake_logits, dtype)
                priorities = self._windows_thread_priorities("qmoe-spin")
                if priorities and all(priority == 2 for priority in priorities):
                    break
                time.sleep(0.01)
            self.assertTrue(priorities)
            self.assertTrue(all(p == 2 for p in priorities), priorities)  # THREAD_PRIORITY_HIGHEST
        del session
        gc.collect()

        for key, value in (
            ("ep.cuda.moe_packed_cpu_wide_rows", "2"),
            ("ep.cuda.moe_packed_cross_layer", "true"),
            ("ep.cuda.moe_packed_slot_policy", "shared"),
            ("ep.cuda.moe_packed_promo_max", "257"),
            ("ep.cuda.moe_packed_promo_per_layer", "-1"),
            ("ep.cuda.moe_packed_promo_pace_gbps", "0"),
            ("ep.cuda.moe_packed_host_vmm_prefault", ""),
            ("ep.cuda.moe_packed_cpu_spin_us", "10ms"),
            ("ep.cuda.moe_packed_l2_prefetch", "on"),
            ("ep.cuda.moe_packed_cpu_thread_priority", "high"),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(Exception, key):
                self._offload_session(model, 4096, {key: value})

    @staticmethod
    def _windows_thread_priorities(description):
        """The priorities of the threads of this process whose description is `description`."""
        kernel32 = ctypes.WinDLL("kernel32")

        class ThreadEntry32(ctypes.Structure):
            _fields_ = (
                ("dwSize", ctypes.c_uint32),
                ("cntUsage", ctypes.c_uint32),
                ("th32ThreadID", ctypes.c_uint32),
                ("th32OwnerProcessID", ctypes.c_uint32),
                ("tpBasePri", ctypes.c_long),
                ("tpDeltaPri", ctypes.c_long),
                ("dwFlags", ctypes.c_uint32),
            )

        kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        kernel32.Thread32First.argtypes = (ctypes.c_void_p, ctypes.POINTER(ThreadEntry32))
        kernel32.Thread32Next.argtypes = (ctypes.c_void_p, ctypes.POINTER(ThreadEntry32))
        kernel32.OpenThread.restype = ctypes.c_void_p
        kernel32.GetThreadDescription.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p))
        kernel32.GetThreadPriority.argtypes = (ctypes.c_void_p,)
        kernel32.LocalFree.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        thread_query_limited_information = 0x0800
        snapshot = kernel32.CreateToolhelp32Snapshot(0x4, 0)  # TH32CS_SNAPTHREAD
        priorities = []
        try:
            entry = ThreadEntry32()
            entry.dwSize = ctypes.sizeof(entry)
            pid = kernel32.GetCurrentProcessId()
            more = kernel32.Thread32First(snapshot, ctypes.byref(entry))
            while more:
                if entry.th32OwnerProcessID == pid:
                    thread = kernel32.OpenThread(thread_query_limited_information, False, entry.th32ThreadID)
                    if thread:
                        name = ctypes.c_wchar_p()
                        # Any non-negative HRESULT is a success (it can be HRESULT_FROM_NT(STATUS_SUCCESS)).
                        if kernel32.GetThreadDescription(thread, ctypes.byref(name)) >= 0:
                            if name.value == description:
                                priorities.append(kernel32.GetThreadPriority(thread))
                            kernel32.LocalFree(ctypes.cast(name, ctypes.c_void_p))
                        kernel32.CloseHandle(thread)
                more = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snapshot)
        return priorities

    @staticmethod
    def _loaded_cuda_ep_function(name):
        # An export of the CUDA EP library that the sessions loaded (the in-tree provider and the plugin share the file
        # name), so that it acts on their process-wide state. None when the library or the export is not found.
        library = None
        if sys.platform == "win32":
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel32.GetModuleHandleW.restype = ctypes.c_void_p
            handle = kernel32.GetModuleHandleW("onnxruntime_providers_cuda.dll")
            if handle:
                library = ctypes.CDLL("onnxruntime_providers_cuda.dll", handle=handle)
        elif os.path.exists("/proc/self/maps"):
            with open("/proc/self/maps", encoding="utf-8") as maps:
                paths = [
                    line.split()[-1] for line in maps if line.rstrip().endswith("/libonnxruntime_providers_cuda.so")
                ]
            if paths:
                library = ctypes.CDLL(paths[0])
        return getattr(library, name, None) if library is not None else None

    def test_moe_packed_cuda_offload_vram_reclaim_keeps_expert_weights(self):
        self._require_moe_offload()
        if not _cuda_vmm_supported(0):
            self.skipTest("CUDA Driver VMM API not available on this host")
        # Reclaiming VRAM retires GPU slots and copies each retired expert to a pinned host slot. Once the spares run
        # out, the slot comes from a colder pinned expert, which falls back to its initializer bytes. Prefill waves then
        # mix pinned experts, copied directly, with staged ones. Outputs must not change.
        num_experts, hidden_size, inter_size, top_k = 64, 256, 64, 4
        formats = ((16, 256, 66), (16, 256, 66), (42, 64, 18))  # IQ2_XXS / Q2_0
        rng = np.random.default_rng(2031)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
        dtype = TensorProto.FLOAT16
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)

        def check(session, m):
            x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
            logits = rng.standard_normal((m, num_experts), dtype=np.float32)
            got = self._run_offload_decode_rows(session, x, logits, dtype)
            ref = _moe_reference(x, logits, *weights, top_k, dtype, True)
            np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

        with mock.patch.dict(os.environ, {"ORT_QMOE_SHARED_RESIDENT_LOG": "1"}), self._capture_native_stderr() as cap:
            # About 40 resident experts (the loans telemetry needs more than 32), and the host holds the other 24 plus
            # six spare slots.
            session = self._offload_session(model, 40 * slot_bytes + 4096, {"ep.cuda.moe_packed_cross_layer": "1"})
            check(session, 1)
            ensure_free_vram = self._loaded_cuda_ep_function("OrtCudaMoEPackedEnsureFreeVram")
            if ensure_free_vram is not None:
                ensure_free_vram.argtypes = [ctypes.c_int, ctypes.c_uint64]
                ensure_free_vram.restype = ctypes.c_int
                # No device has this much free memory: the layer retires half of its resident experts.
                ensure_free_vram(0, 1 << 62)
                # Decode, then a 64-row prefill whose waves include the demoted experts, then decode again.
                for m in (1, 3, 64, 2):
                    check(session, m)
            del session
            gc.collect()
        if ensure_free_vram is None:
            self.skipTest("OrtCudaMoEPackedEnsureFreeVram is not exported by a loaded CUDA EP library")
        # Host-NUMA VMM demotion requires CUDA 13.0+; gate demoted=[1-9] on actual host-slot allocation while
        # retaining output-parity and staged-expert assertions on all builds.
        if re.search(r"QMoEOffload loans layer=0 .* host_spares=[1-9]", cap[0]):
            self.assertRegex(cap[0], r"QMoEOffload loans layer=0 .* demoted=[1-9]")
        self.assertRegex(cap[0], r"QMoEOffload stream layer=0 .* staged_experts=[1-9]")

    def test_moe_packed_cuda_offload_all_q8_formats_cold_decode(self):
        self._require_moe_offload()
        # Exercises Q8 INT8 cold-expert kernels (AVX-512 / AVX2) across IQ2_XXS, IQ2_XS, IQ4_XS, and Q2_0
        # in addition to IQ2_S, IQ3_XXS, and IQ4_NL.
        num_experts, hidden_size, inter_size, top_k = 4, 512, 256, 2
        rng = np.random.default_rng(34201)
        format_combos = (
            ((23, 256, 136), (23, 256, 136), (20, 32, 18)),  # IQ4_XS / IQ4_NL
            ((16, 256, 66), (17, 256, 74), (42, 64, 18)),  # IQ2_XXS + IQ2_XS (mixed, generic path) / Q2_0
            ((16, 256, 66), (16, 256, 66), (42, 64, 18)),  # IQ2_XXS same-type pair (FC1 tile path) / Q2_0
            ((17, 256, 74), (17, 256, 74), (20, 32, 18)),  # IQ2_XS same-type pair (FC1 tile path) / IQ4_NL
            ((22, 256, 82), (22, 256, 82), (42, 64, 18)),  # IQ2_S / Q2_0
            ((18, 256, 98), (18, 256, 98), (23, 256, 136)),  # IQ3_XXS / IQ4_XS
        )
        for formats in format_combos:
            qscale = 2**-13 if any(f[0] == 23 for f in formats) else 2**-10
            raw_weights, weights, slot_bytes = self._offload_moe_weights(
                rng, num_experts, hidden_size, inter_size, formats, quant_scale=qscale
            )
            for dtype in self.activation_dtypes:
                model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
                session = self._offload_session(
                    model,
                    1 * slot_bytes + 4096,
                    {"ep.cuda.moe_packed_cpu_q8_dot": "1"},
                )
                for m in (1, 3, 5):
                    x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                    logits = np.tile(np.array([[-2.0, -1.5, 2.0, 1.0]], dtype=np.float32), (m, 1))
                    got = self._run_offload_decode_rows(session, x, logits, dtype)
                    single_rows = np.concatenate(
                        [
                            self._run_offload_decode_rows(session, x[r : r + 1], logits[r : r + 1], dtype)
                            for r in range(m)
                        ],
                        axis=0,
                    )
                    ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=False)
                    with self.subTest(formats=formats, dtype=dtype, m=m):
                        np.testing.assert_array_equal(got, single_rows)
                        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)

    def test_moe_packed_cuda_offload_device_working_bytes_includes_metadata_banks(self):
        self._require_moe_offload()
        num_experts, hidden_size, inter_size, top_k = 4, 256, 64, 2
        formats = ((20, 32, 18), (20, 32, 18), (20, 32, 18))  # IQ4_NL
        rng = np.random.default_rng(34116)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(
            rng, num_experts, hidden_size, inter_size, formats, quant_scale=2**-10
        )
        dtype = TensorProto.BFLOAT16
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
        # 1-row workspace (5*256 + 512 + 256) + 2*slot_bytes (2*27648) = 57344 bytes, while WaveRouteDeviceBytes(2)
        # adds 2*(2*4 + 512*16 + 4) = 16408 bytes (total 73752 bytes). Setting device_working_bytes=60000 must reject
        # streaming prefill because the two metadata banks exceed the budget, whereas 80000 fits and succeeds.
        sess_too_small = self._offload_session(
            model,
            1 * slot_bytes + 4096,
            {
                "session.moe.offload.prefill_wave_experts": "1",
                "session.moe.offload.device_working_bytes": "60000",
            },
        )
        x = rng.standard_normal((20, hidden_size), dtype=np.float32) * 0.2
        logits = rng.standard_normal((20, num_experts), dtype=np.float32)
        with self.assertRaisesRegex(Exception, "device_working_bytes"):
            self._run_offload_decode_rows(sess_too_small, x, logits, dtype)

        sess_fits = self._offload_session(
            model,
            1 * slot_bytes + 4096,
            {
                "session.moe.offload.prefill_wave_experts": "1",
                "session.moe.offload.device_working_bytes": "80000",
            },
        )
        got = self._run_offload_decode_rows(sess_fits, x, logits, dtype)
        ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=True)
        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    @staticmethod
    @contextlib.contextmanager
    def _capture_native_stderr():
        sys.stderr.flush()
        saved_fd = os.dup(2)
        with tempfile.TemporaryFile(mode="w+b") as tmp:
            os.dup2(tmp.fileno(), 2)
            out = [""]
            try:
                yield out
            finally:
                sys.stderr.flush()
                os.dup2(saved_fd, 2)
                os.close(saved_fd)
                tmp.seek(0)
                out[0] = tmp.read().decode("utf-8", errors="replace")

    def test_moe_packed_cuda_offload_async_max_tokens_and_cpu_threads_policy(self):
        self._require_moe_offload()
        num_experts, hidden_size, inter_size, top_k = 4, 256, 64, 2
        formats = ((20, 32, 18), (20, 32, 18), (20, 32, 18))  # IQ4_NL
        rng = np.random.default_rng(34117)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(
            rng, num_experts, hidden_size, inter_size, formats, quant_scale=2**-10
        )
        dtype = TensorProto.BFLOAT16
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)

        # 1. async_max_tokens=0 routes even 1-row calls to GPU streaming prefill instead of CPU doorbell decode.
        with (
            mock.patch.dict(
                os.environ,
                {"ORT_QMOE_SHARED_RESIDENT_LOG": "1", "ORT_QMOE_SHARED_CPU_TIMING": "1"},
            ),
            self._capture_native_stderr() as cap_zero,
        ):
            sess_zero = self._offload_session(
                model,
                1 * slot_bytes + 4096,
                {"session.moe.offload.async_max_tokens": "0"},
            )
            x1 = rng.standard_normal((1, hidden_size), dtype=np.float32) * 0.2
            r1 = np.array([[-2.0, 3.0, 2.0, -1.0]], dtype=np.float32)
            got1 = self._run_offload_decode_rows(sess_zero, x1, r1, dtype)
            ref1 = _moe_reference(x1, r1, *weights, top_k, dtype, True, round_weights=True)
            np.testing.assert_allclose(got1, ref1, rtol=2e-2, atol=2e-3)
            del sess_zero
            gc.collect()
        self.assertRegex(cap_zero[0], r"QMoEOffload cpu layer=0 calls=0 ")
        self.assertRegex(cap_zero[0], r"QMoEOffload stream layer=0 tiles=1 ")

        # 2. async_max_tokens=4 routes m=3 (below) and m=4 (at) to CPU doorbell decode, and m=5 (above) to prefill,
        # while explicit session.moe.offload.cpu_threads=1 overrides ORT_QMOE_SHARED_CPU_THREADS=7.
        with (
            mock.patch.dict(
                os.environ,
                {
                    "ORT_QMOE_SHARED_RESIDENT_LOG": "1",
                    "ORT_QMOE_SHARED_CPU_TIMING": "1",
                    "ORT_QMOE_SHARED_CPU_THREADS": "7",
                },
            ),
            self._capture_native_stderr() as cap_thr,
        ):
            sess_thr = self._offload_session(
                model,
                1 * slot_bytes + 4096,
                {
                    "session.moe.offload.async_max_tokens": "4",
                    "session.moe.offload.cpu_threads": "1",
                },
            )
            for m in (3, 4, 5):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                logits = np.tile(np.array([[-2.0, 3.0, 2.0, -1.0]], dtype=np.float32), (m, 1))
                got = self._run_offload_decode_rows(sess_thr, x, logits, dtype)
                ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=(m > 4))
                np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)
            del sess_thr
            gc.collect()
        self.assertRegex(cap_thr[0], r"QMoEOffload cpu layer=0 calls=2 .* threads=1\b")
        self.assertRegex(cap_thr[0], r"QMoEOffload stream layer=0 tiles=1 ")

        # 3. Omitting session.moe.offload.cpu_threads falls back to ORT_QMOE_SHARED_CPU_THREADS=7.
        with (
            mock.patch.dict(
                os.environ,
                {
                    "ORT_QMOE_SHARED_CPU_TIMING": "1",
                    "ORT_QMOE_SHARED_CPU_THREADS": "7",
                },
            ),
            self._capture_native_stderr() as cap_env,
        ):
            sess_env = self._offload_session(model, 1 * slot_bytes + 4096)
            x2 = rng.standard_normal((2, hidden_size), dtype=np.float32) * 0.2
            r2 = np.tile(np.array([[-2.0, 3.0, 2.0, -1.0]], dtype=np.float32), (2, 1))
            _ = self._run_offload_decode_rows(sess_env, x2, r2, dtype)
            del sess_env
            gc.collect()
        self.assertRegex(cap_env[0], r"QMoEOffload cpu layer=0 calls=1 .* threads=7\b")

        # 4. Explicit session.moe.offload.cpu_threads > 64 is honored without clamping to 64.
        with (
            mock.patch.dict(os.environ, {"ORT_QMOE_SHARED_CPU_TIMING": "1"}),
            self._capture_native_stderr() as cap_68,
        ):
            sess_68 = self._offload_session(
                model,
                1 * slot_bytes + 4096,
                {
                    "session.moe.offload.async_max_tokens": "4",
                    "session.moe.offload.cpu_threads": "68",
                },
            )
            x68 = rng.standard_normal((2, hidden_size), dtype=np.float32) * 0.2
            r68 = np.tile(np.array([[-2.0, 3.0, 2.0, -1.0]], dtype=np.float32), (2, 1))
            got68 = self._run_offload_decode_rows(sess_68, x68, r68, dtype)
            ref68 = _moe_reference(x68, r68, *weights, top_k, dtype, True, round_weights=False)
            np.testing.assert_allclose(got68, ref68, rtol=2e-2, atol=2e-3)
            del sess_68
            gc.collect()
        self.assertRegex(cap_68[0], r"QMoEOffload cpu layer=0 calls=1 .* threads=68\b")

    def test_moe_packed_cuda_offload_pinned_ledger_and_auto_working_budget(self):
        self._require_moe_offload()
        num_experts, hidden_size, inter_size, top_k = 4, 256, 64, 2
        formats = ((20, 32, 18), (20, 32, 18), (20, 32, 18))  # IQ4_NL
        rng = np.random.default_rng(34118)
        raw_weights, weights, slot_bytes = self._offload_moe_weights(
            rng, num_experts, hidden_size, inter_size, formats, quant_scale=2**-10
        )
        dtype = TensorProto.BFLOAT16
        model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)

        # 1. Fully GPU-resident plan with session.moe.offload.pinned_bytes=0 succeeds for both decode and prefill
        # without allocating any pinned memory.
        sess_full_gpu = self._offload_session(
            model,
            num_experts * slot_bytes + 4096,
            {"session.moe.offload.pinned_bytes": "0", "session.moe.offload.placement": "static"},
        )
        for m in (2, 20):
            x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
            logits = rng.standard_normal((m, num_experts), dtype=np.float32)
            got = self._run_offload_decode_rows(sess_full_gpu, x, logits, dtype)
            ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=True)
            np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)
        del sess_full_gpu

        # 2. Partial-residency plan with pinned_bytes=0 rejects both decode and streaming prefill.
        sess_zero_pinned = self._offload_session(
            model,
            1 * slot_bytes + 4096,
            {"session.moe.offload.pinned_bytes": "0"},
        )
        x_dec = rng.standard_normal((2, hidden_size), dtype=np.float32) * 0.2
        r_dec = np.tile(np.array([[-2.0, 3.0, 2.0, -1.0]], dtype=np.float32), (2, 1))
        with self.assertRaisesRegex(Exception, "pinned_bytes"):
            self._run_offload_decode_rows(sess_zero_pinned, x_dec, r_dec, dtype)
        x_pref = rng.standard_normal((20, hidden_size), dtype=np.float32) * 0.2
        r_pref = np.tile(np.array([[-2.0, 3.0, 2.0, -1.0]], dtype=np.float32), (20, 1))
        with self.assertRaisesRegex(Exception, "pinned_bytes"):
            self._run_offload_decode_rows(sess_zero_pinned, x_pref, r_pref, dtype)
        del sess_zero_pinned

        # 3. Larger session followed by a smaller session with tight pinned_bytes (90,000 B: fits 1-expert wave
        # staging 2*27648 + RoutePinnedBytes(40) = 80,828 B, but not 2-expert wave staging or 396,352 B decode buffer).
        sess_large = self._offload_session(
            model,
            1 * slot_bytes + 4096,
            {"session.moe.offload.prefill_wave_experts": "3"},
        )
        _ = self._run_offload_decode_rows(sess_large, x_pref, r_pref, dtype)
        del sess_large

        with (
            mock.patch.dict(os.environ, {"ORT_QMOE_SHARED_RESIDENT_LOG": "1"}),
            self._capture_native_stderr() as cap_small,
        ):
            sess_small = self._offload_session(
                model,
                1 * slot_bytes + 4096,
                {"session.moe.offload.pinned_bytes": "90000"},
            )
            got_pref = self._run_offload_decode_rows(sess_small, x_pref, r_pref, dtype)
            ref_pref = _moe_reference(x_pref, r_pref, *weights, top_k, dtype, True, round_weights=True)
            np.testing.assert_allclose(got_pref, ref_pref, rtol=2e-2, atol=2e-3)
            del sess_small
            gc.collect()
        m_pin = re.search(r"QMoEOffload staging layer=0 weight_banks=2 pinned_bytes=(\d+)", cap_small[0])
        self.assertIsNotNone(m_pin)
        self.assertLessEqual(int(m_pin.group(1)), 90000)

        # 4. Automatic device_working_bytes (256 MiB default for 1-layer model) shrinks an 8192-row prefill chunk
        # when H=4096, I=2048, k=4 (where 8192 rows would need ~384.6 MiB > 256 MiB) into 2 chunks of 4096 rows.
        big_e, big_h, big_i, big_k = 4, 4096, 2048, 4
        big_formats = ((16, 256, 66), (16, 256, 66), (16, 256, 66))  # IQ2_XXS
        big_raw = [
            np.zeros((big_e, big_i, (big_h // 256) * 66), dtype=np.uint8),
            np.zeros((big_e, big_i, (big_h // 256) * 66), dtype=np.uint8),
            np.zeros((big_e, big_h, (big_i // 256) * 66), dtype=np.uint8),
        ]
        big_slot_bytes = sum(w[0].nbytes for w in big_raw)
        big_model = self._offload_moe_model(big_e, big_h, big_k, dtype, big_formats, big_raw)
        with (
            mock.patch.dict(os.environ, {"ORT_QMOE_SHARED_RESIDENT_LOG": "1"}),
            self._capture_native_stderr() as cap_auto_ws,
        ):
            sess_auto_ws = self._offload_session(big_model, 1 * big_slot_bytes + 4096)
            x_big = np.zeros((8192, big_h), dtype=np.float32)
            r_big = np.zeros((8192, big_e), dtype=np.float32)
            _ = self._run_offload_decode_rows(sess_auto_ws, x_big, r_big, dtype)
            del sess_auto_ws
            gc.collect()
        self.assertRegex(cap_auto_ws[0], r"QMoEOffload stream layer=0 tiles=2 ")

    def test_moe_packed_cuda_offload_mixed_placement_matches_gpu(self):
        self._require_moe_offload()
        # With half of the experts resident, most tokens combine GPU and CPU routes. FP16 CUDA and CPU kernels use the
        # same weights and rounding points, so the hybrid output must match the GPU-only output, which rounds the
        # combined routes once. Offset buffers select the element-wise input copy and finalize kernels.
        num_experts, hidden_size, inter_size, top_k = 8, 256, 256, 4
        dtype = TensorProto.FLOAT16
        rng = np.random.default_rng(2028)
        for formats in self._CPU_COLD_EXPERT_FORMATS[:2]:
            raw_weights, _, slot_bytes = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
            model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
            gpu_options = ort.SessionOptions()
            gpu_options.add_session_config_entry("session.moe.offload.mode", "disabled")
            gpu_session = ort.InferenceSession(
                model.SerializeToString(), sess_options=gpu_options, providers=["CUDAExecutionProvider"]
            )
            hybrid_session = self._offload_session(
                model,
                (num_experts // 2) * slot_bytes + 4096,
                {"session.moe.offload.async_max_tokens": "16"},
            )
            for offset in (0, 2):
                got, expected = [], []
                for m in (1, 3, 16):
                    x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                    logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                    got.append(self._run_offload_decode_rows(hybrid_session, x, logits, dtype, offset))
                    expected.append(self._run_offload_decode_rows(gpu_session, x, logits, dtype, offset))
                with self.subTest(formats=formats, offset=offset):
                    self._assert_rounding_parity(np.concatenate(got), np.concatenate(expected), dtype)

    def test_moe_packed_fc2_smem_lut_decode(self):
        # Exercises MoEPackedFc2Bf16TcKernel<1, kDownType> (num_rows * k <= 64) with shared-memory
        # GGUF codebook lookup tables (s_lut + DecodeGgufSubBlock8SmemLutTpl) across all 4 LUT formats,
        # including hidden_size=96 (< 128) where trailing warps in the 4-warp FC2 CTA are inactive.
        num_experts, inter_size, top_k = 8, 256, 4
        rng = np.random.default_rng(34067)
        down_lut_cases = (
            (256, ((17, 256, 74), (17, 256, 74), (16, 256, 66))),  # IQ2_XS / IQ2_XXS
            (256, ((17, 256, 74), (17, 256, 74), (17, 256, 74))),  # IQ2_XS / IQ2_XS
            (256, ((22, 256, 82), (22, 256, 82), (22, 256, 82))),  # IQ2_S / IQ2_S
            (256, ((18, 256, 98), (18, 256, 98), (18, 256, 98))),  # IQ3_XXS / IQ3_XXS
            (96, ((8, 32, 34), (8, 32, 34), (17, 256, 74))),  # hidden_size=96, Q8_0 / IQ2_XS
        )
        for hidden_size, formats in down_lut_cases:
            raw_weights, weights, _ = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
            for dtype in self.activation_dtypes:
                model = self._offload_moe_model(num_experts, hidden_size, top_k, dtype, formats, raw_weights)
                opts = ort.SessionOptions()
                opts.add_session_config_entry("session.moe.offload.mode", "disabled")
                session = ort.InferenceSession(
                    model.SerializeToString(), sess_options=opts, providers=["CUDAExecutionProvider"]
                )
                for m in (1, 4, 8):
                    x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                    logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                    got = self._run_offload_decode_rows(session, x, logits, dtype)
                    ref = _moe_reference(x, logits, *weights, top_k, dtype, True, round_weights=True)
                    with self.subTest(hidden_size=hidden_size, formats=formats, dtype=dtype, m=m):
                        self._assert_rounding_parity(got, ref, dtype)

    def test_matmul_packed_activation_types(self):
        rng = np.random.default_rng(2029)
        k, n = 256, 35
        for gtype, bel, bbytes in ((1, 1, 2), (8, 32, 34), (16, 256, 66)):
            raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes, quant_scale=2**-7)
            weights = _dequantize_weights(raw, k, gtype)
            for dtype in self.activation_dtypes:
                target = _round_to_dtype(weights, dtype)
                for act in ("none", "relu2", "relu_squared", "silu"):
                    model = _model(
                        [
                            helper.make_node("Cast", ["A_f32"], ["A_typed"], to=int(dtype)),
                            helper.make_node(
                                "MatMulPacked",
                                ["A_typed", "B"],
                                ["Y_typed"],
                                domain="com.microsoft",
                                K=k,
                                N=n,
                                packed_type=gtype,
                                activation_type=act,
                            ),
                            helper.make_node("Cast", ["Y_typed"], ["Y_f32"], to=int(TensorProto.FLOAT)),
                        ],
                        [
                            helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                            helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
                        ],
                        [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", n])],
                    )
                    session = _session(model, "CUDAExecutionProvider")
                    for m in (1, 3, 8) if gtype == 1 else (1, 3, 8, 9, 32):
                        with self.subTest(gtype=gtype, dtype=dtype, act=act, m=m):
                            a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
                            got = session.run(None, {"A_f32": a, "B": raw})[0]
                            pre = _round_to_dtype(a @ target.T, dtype)
                            if act == "none":
                                ref = pre
                            elif act in ("relu2", "relu_squared"):
                                pos = np.maximum(pre, 0.0)
                                ref = _round_to_dtype(pos * pos, dtype)
                            else:
                                ref = _round_to_dtype(pre / (1.0 + np.exp(-pre)), dtype)
                            np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-3)

        bad_model = _model(
            [
                helper.make_node(
                    "MatMulPacked",
                    ["A", "B"],
                    ["Y"],
                    domain="com.microsoft",
                    K=32,
                    N=1,
                    packed_type=1,
                    activation_type="gelu",
                )
            ],
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT16, ["M", 32]),
                helper.make_tensor_value_info("B", TensorProto.UINT8, [1, 64]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", 1])],
        )
        with self.assertRaisesRegex(Exception, "unsupported activation_type"):
            _session(bad_model, "CUDAExecutionProvider")

    def test_moe_packed_routed_scaling_factor_and_routing_epsilon(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(2030)
        # inter_size=1280 (5 IQ2_XXS blocks) exercises non-multiple-of-4 block counts with 2-byte aligned weights.
        num_experts, hidden_size, inter_size, top_k = 8, 512, 1280, 3
        dtype = TensorProto.BFLOAT16
        gate = _make_synthetic_gguf_rows(rng, num_experts * inter_size, hidden_size, 16, 256, 66, quant_scale=2**-9)
        down = _make_synthetic_gguf_rows(rng, num_experts * hidden_size, inter_size, 16, 256, 66, quant_scale=2**-9)
        gate_w = _round_to_dtype(_dequantize_weights(gate.reshape(num_experts, inter_size, -1), hidden_size, 16), dtype)
        down_w = _round_to_dtype(_dequantize_weights(down.reshape(num_experts, hidden_size, -1), inter_size, 16), dtype)
        gate = gate.reshape(num_experts, inter_size, -1)
        down = down.reshape(num_experts, hidden_size, -1)

        for normalize, scale_factor, eps in ((1, 5.0, 1e-20), (1, 2.5, 0.25), (0, 3.0, 0.0)):
            model = _model(
                [
                    helper.make_node("Cast", ["X_f32"], ["X"], to=int(dtype)),
                    helper.make_node(
                        "MoEPacked",
                        ["X", "S", "G", "", "D", "W"],
                        ["Y"],
                        domain="com.microsoft",
                        k=top_k,
                        normalize_routing_weights=normalize,
                        routed_scaling_factor=float(scale_factor),
                        routing_epsilon=float(eps),
                        activation_type="relu2",
                        gate_type=16,
                        down_type=16,
                    ),
                    helper.make_node("Cast", ["Y"], ["Y_f32"], to=int(TensorProto.FLOAT)),
                ],
                [
                    helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden_size]),
                    helper.make_tensor_value_info("S", TensorProto.FLOAT, ["M", num_experts]),
                    helper.make_tensor_value_info("G", TensorProto.UINT8, list(gate.shape)),
                    helper.make_tensor_value_info("D", TensorProto.UINT8, list(down.shape)),
                    helper.make_tensor_value_info("W", TensorProto.FLOAT, ["M", num_experts]),
                ],
                [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", hidden_size])],
            )
            session = _session(model, "CUDAExecutionProvider")
            for m in (1, 8, 9, 65):
                with self.subTest(normalize=normalize, scale_factor=scale_factor, eps=eps, m=m):
                    x = _round_to_dtype(rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2, dtype)
                    scores = np.arange(m * num_experts, dtype=np.float32).reshape(m, num_experts)
                    mixing = rng.uniform(0.1, 0.9, size=(m, num_experts)).astype(np.float32)
                    got = session.run(None, {"X_f32": x, "S": scores, "G": gate, "D": down, "W": mixing})[0]
                    experts = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
                    sel = np.take_along_axis(mixing, experts, axis=1)
                    if normalize:
                        denom = sel.sum(axis=1, keepdims=True) + np.float32(eps)
                        sel = (sel / np.where(denom == 0.0, np.float32(1.0), denom)) * np.where(
                            denom == 0.0, np.float32(0.0), np.float32(scale_factor)
                        )
                    else:
                        sel = sel * np.float32(scale_factor)
                    ref = np.zeros_like(x)
                    for r in range(m):
                        for rk, exp_id in enumerate(experts[r]):
                            fc1 = _round_to_dtype(x[r] @ gate_w[exp_id].T, dtype)
                            act = _round_to_dtype(np.maximum(fc1, 0.0) ** 2, dtype)
                            fc2 = _round_to_dtype(act @ down_w[exp_id].T, dtype)
                            ref[r] += sel[r, rk] * fc2
                    ref = _round_to_dtype(ref, dtype)
                    np.testing.assert_allclose(got, ref, rtol=2e-2, atol=float(scale_factor) * 2e-3)

    def test_moe_group_router_r8_and_fused_bias(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(2031)
        width, experts, k = 1024, 33, 6
        for dtype in self.activation_dtypes:
            model = _model(
                [
                    helper.make_node("Cast", ["X_f32"], ["X"], to=int(dtype)),
                    helper.make_node("Cast", ["W_f32"], ["W"], to=int(dtype)),
                    helper.make_node(
                        "MoEGroupRouter",
                        ["X", "B", "W"],
                        ["", "scores", "weights"],
                        domain="com.microsoft",
                        top_k=k,
                    ),
                ],
                [
                    helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", width]),
                    helper.make_tensor_value_info("B", TensorProto.FLOAT, [experts]),
                    helper.make_tensor_value_info("W_f32", TensorProto.FLOAT, [experts, width]),
                ],
                [
                    helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["M", experts]),
                    helper.make_tensor_value_info("weights", TensorProto.FLOAT, ["M", experts]),
                ],
            )
            session = _session(model, "CUDAExecutionProvider")
            for m in (1, 3, 8, 9, 16, 24, 32, 64, 65):
                with self.subTest(dtype=dtype, m=m):
                    x = _round_to_dtype(rng.uniform(-0.125, 0.125, (m, width)).astype(np.float32), dtype)
                    w = _round_to_dtype(rng.uniform(-0.125, 0.125, (experts, width)).astype(np.float32), dtype)
                    b = rng.uniform(-0.2, 0.2, (experts,)).astype(np.float32)
                    scores, weights = session.run(None, {"X_f32": x, "B": b, "W_f32": w})
                    logits = x.astype(np.float64) @ w.astype(np.float64).T
                    ref_weights = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
                    ref_scores = ref_weights + b[None, :]
                    np.testing.assert_allclose(weights, ref_weights, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(scores, ref_scores, rtol=1e-5, atol=1e-5)

    def test_mamba2_verify_prefill_right_aligned_snapshots(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(2032)
        heads, groups, slots = 4, 2, 8
        di = heads * 64
        channels = di + 2 * groups * 128
        stride = di + channels + heads
        session = _session(_mamba2_verify_model(heads, groups, slots), "CUDAExecutionProvider")
        rows = 37
        proj = rng.standard_normal((rows, stride), dtype=np.float32) * 0.25
        conv0 = rng.standard_normal((slots, channels, 3), dtype=np.float32) * 0.1
        ssm0 = rng.standard_normal((slots, heads, 128, 64), dtype=np.float32) * 0.05
        cw = rng.standard_normal((channels, 4), dtype=np.float32) * 0.2
        cb = rng.standard_normal((channels,), dtype=np.float32) * 0.1
        dt_b = rng.standard_normal((heads,), dtype=np.float32) * 0.1
        a_neg = -np.abs(rng.uniform(0.05, 0.5, size=(heads,)).astype(np.float32))
        d_skip = rng.uniform(0.1, 0.5, size=(heads,)).astype(np.float32)
        norm_w = rng.uniform(0.5, 1.5, size=(di,)).astype(np.float32)

        y_prefill, conv_prefill, ssm_prefill = session.run(
            None,
            {
                "proj_f": proj,
                "conv_in_f": conv0,
                "ssm_in": ssm0,
                "cw_f": cw,
                "cb_f": cb,
                "dt_bias": dt_b,
                "A_neg": a_neg,
                "D": d_skip,
                "norm_w": norm_w,
                "state_row": np.array([3], dtype=np.int32),
            },
        )
        cur_conv, cur_ssm, cur_sel = conv0, ssm0, 3
        y_chunks = []
        for start in range(0, rows, slots):
            step = min(slots, rows - start)
            yp, cur_conv, cur_ssm = session.run(
                None,
                {
                    "proj_f": proj[start : start + step],
                    "conv_in_f": cur_conv,
                    "ssm_in": cur_ssm,
                    "cw_f": cw,
                    "cb_f": cb,
                    "dt_bias": dt_b,
                    "A_neg": a_neg,
                    "D": d_skip,
                    "norm_w": norm_w,
                    "state_row": np.array([cur_sel], dtype=np.int32),
                },
            )
            y_chunks.append(yp)
            cur_sel = step - 1
        np.testing.assert_array_equal(y_prefill, np.concatenate(y_chunks, axis=0))
        np.testing.assert_array_equal(conv_prefill[slots - 1], cur_conv[cur_sel])
        np.testing.assert_allclose(ssm_prefill[slots - 1], cur_ssm[cur_sel], rtol=1e-6, atol=1e-6)

    def test_mamba2_verify_prefill_rows_beyond_grid_y_limit(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(2033)
        heads, groups, slots = 1, 1, 1
        di = heads * 64
        channels = di + 2 * groups * 128
        stride = di + channels + heads
        session = _session(_mamba2_verify_model(heads, groups, slots), "CUDAExecutionProvider")
        # More rows than CUDA's 65535 grid-y limit; the split point is not a multiple of the 16-row scan tile.
        rows, tail = 65537, 37
        proj = rng.standard_normal((rows, stride), dtype=np.float32) * 0.25
        feeds = {
            "conv_in_f": rng.standard_normal((slots, channels, 3), dtype=np.float32) * 0.1,
            "ssm_in": rng.standard_normal((slots, heads, 128, 64), dtype=np.float32) * 0.05,
            "cw_f": rng.standard_normal((channels, 4), dtype=np.float32) * 0.2,
            "cb_f": rng.standard_normal((channels,), dtype=np.float32) * 0.1,
            "dt_bias": rng.standard_normal((heads,), dtype=np.float32) * 0.1,
            "A_neg": -rng.uniform(0.05, 0.5, size=(heads,)).astype(np.float32),
            "D": rng.uniform(0.1, 0.5, size=(heads,)).astype(np.float32),
            "norm_w": rng.uniform(0.5, 1.5, size=(di,)).astype(np.float32),
            "state_row": np.zeros(1, dtype=np.int32),
        }
        y_full, conv_full, ssm_full = session.run(None, {**feeds, "proj_f": proj})
        y_head, conv_head, ssm_head = session.run(None, {**feeds, "proj_f": proj[: rows - tail]})
        y_tail, conv_tail, ssm_tail = session.run(
            None, {**feeds, "proj_f": proj[rows - tail :], "conv_in_f": conv_head, "ssm_in": ssm_head}
        )
        self.assertTrue(np.isfinite(y_full).all())
        np.testing.assert_array_equal(y_full, np.concatenate([y_head, y_tail], axis=0))
        np.testing.assert_array_equal(conv_full, conv_tail)
        np.testing.assert_array_equal(ssm_full, ssm_tail)

    def test_moe_packed_routing_epsilon_zero_denominator(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(2034)
        num_experts, hidden_size, inter_size, top_k = 8, 256, 256, 2
        gate = _make_synthetic_gguf_rows(rng, num_experts * inter_size, hidden_size, 16, 256, 66, quant_scale=2**-9)
        down = _make_synthetic_gguf_rows(rng, num_experts * hidden_size, inter_size, 16, 256, 66, quant_scale=2**-9)
        gate = gate.reshape(num_experts, inter_size, -1)
        down = down.reshape(num_experts, hidden_size, -1)
        model = _model(
            [
                helper.make_node("Cast", ["X_f32"], ["X"], to=int(TensorProto.BFLOAT16)),
                helper.make_node(
                    "MoEPacked",
                    ["X", "S", "G", "", "D", "W"],
                    ["Y"],
                    domain="com.microsoft",
                    k=top_k,
                    normalize_routing_weights=1,
                    routed_scaling_factor=2.0,
                    routing_epsilon=0.25,
                    activation_type="relu2",
                    gate_type=16,
                    down_type=16,
                ),
                helper.make_node("Cast", ["Y"], ["Y_f32"], to=int(TensorProto.FLOAT)),
            ],
            [
                helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden_size]),
                helper.make_tensor_value_info("S", TensorProto.FLOAT, ["M", num_experts]),
                helper.make_tensor_value_info("G", TensorProto.UINT8, list(gate.shape)),
                helper.make_tensor_value_info("D", TensorProto.UINT8, list(down.shape)),
                helper.make_tensor_value_info("W", TensorProto.FLOAT, ["M", num_experts]),
            ],
            [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", hidden_size])],
        )
        session = _session(model, "CUDAExecutionProvider")
        # m=65 covers the multi-warp routing kernel and the prefill expert kernels.
        for m in (1, 65):
            with self.subTest(m=m):
                x = rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.2
                scores = np.tile(np.arange(num_experts, dtype=np.float32), (m, 1))
                mixing = rng.uniform(0.1, 0.9, size=(m, num_experts)).astype(np.float32)
                # Experts 7 and 6 are selected; -0.75 + 0.5 + routing_epsilon makes the denominator exactly zero.
                mixing[::2, 7] = -0.75
                mixing[::2, 6] = 0.5
                got = session.run(None, {"X_f32": x, "S": scores, "G": gate, "D": down, "W": mixing})[0]
                self.assertTrue(np.isfinite(got).all())
                np.testing.assert_array_equal(got[::2], np.zeros_like(got[::2]))
                if m > 1:
                    self.assertTrue(np.any(got[1::2] != 0.0))

    def test_matmul_packed_activation_rows_beyond_grid_y_limit(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(2035)
        dtype = TensorProto.BFLOAT16
        k, n, m = 256, 8, 65537
        raw = _make_synthetic_gguf_rows(rng, n, k, 8, 32, 34, quant_scale=2**-7)
        target = _round_to_dtype(_dequantize_weights(raw, k, 8), dtype)
        nodes = [helper.make_node("Cast", ["A_f32"], ["A_typed"], to=int(dtype))]
        for act in ("none", "relu2"):
            nodes += [
                helper.make_node(
                    "MatMulPacked",
                    ["A_typed", "B"],
                    [f"Y_{act}_typed"],
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    packed_type=8,
                    activation_type=act,
                ),
                helper.make_node("Cast", [f"Y_{act}_typed"], [f"Y_{act}"], to=int(TensorProto.FLOAT)),
            ]
        model = _model(
            nodes,
            [
                helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
            ],
            [helper.make_tensor_value_info(f"Y_{act}", TensorProto.FLOAT, ["M", n]) for act in ("none", "relu2")],
        )
        session = _session(model, "CUDAExecutionProvider")
        # More rows than CUDA's 65535 grid-y limit reach the BF16 cuBLAS prefill activation epilogue.
        a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
        pre, got = session.run(None, {"A_f32": a, "B": raw})
        np.testing.assert_allclose(pre, _round_to_dtype(a @ target.T, dtype), rtol=1e-2, atol=2e-3)
        # The epilogue squares the rounded GEMM output, so it must match the activation-free node bit for bit.
        pos = np.maximum(pre, 0.0)
        np.testing.assert_array_equal(got, _round_to_dtype(pos * pos, dtype))

    def test_matmul_packed_q5k_q6k_q80_pdl_and_large_n_softcap(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        output_path = os.environ.get("_ORT_PACKED_TEST_OUTPUT")
        if output_path is None:
            disabled, enabled = _run_cuda_mode_subprocesses(
                f"{type(self).__name__}.{self._testMethodName}",
                (
                    "ORT_MATMUL_PACKED_PRELOAD_PDL",
                    "ORT_MATMUL_PACKED_FEW_ROW_PDL",
                    "ORT_MATMUL_PACKED_Q6K_PDL",
                    "ORT_MATMUL_PACKED_Q6K_WIDE_PDL",
                ),
            )
            self.assertEqual(disabled.keys(), enabled.keys())
            disabled_launches = int(disabled.pop("_pdl_launches"))
            enabled_launches = int(enabled.pop("_pdl_launches"))
            pdl_supported = int(enabled.pop("_pdl_supported"))
            disabled.pop("_pdl_supported")
            self.assertEqual(disabled_launches, 0)
            if pdl_supported:
                self.assertGreater(enabled_launches, 0)
            for case in disabled:
                with self.subTest(case=case):
                    np.testing.assert_array_equal(enabled[case], disabled[case])
            return

        get_pdl_launches = self._loaded_cuda_ep_function("OrtCudaMatMulPackedGetPdlLaunchCount")
        is_pdl_supported = self._loaded_cuda_ep_function("OrtCudaMatMulPackedIsPdlSupported")
        if get_pdl_launches is not None:
            get_pdl_launches.restype = ctypes.c_uint64
        if is_pdl_supported is not None:
            is_pdl_supported.restype = ctypes.c_int
        pdl_launches_before = int(get_pdl_launches()) if get_pdl_launches is not None else 0

        rng = np.random.default_rng(2041)
        dtype = TensorProto.BFLOAT16
        k = 2304
        results = {}

        # 1. Q5_K (13) & Q8_0 (8) constant-initializer preload PDL + MT=2 large-N (N >= 65536) & narrow-N (N = 2304),
        #    plus BF16 (30) few-row (N = 128) constant-weight PDL: verify bit-exact parity vs PDL=0 and prefill (M=33).
        for gtype, bel, bbytes, n_list in (
            (13, 256, 176, (2304, 65568)),
            (8, 32, 34, (2304, 65568)),
            (30, 1, 2, (128,)),
        ):
            for n in n_list:
                raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes, quant_scale=2**-8)
                model = _model(
                    [
                        helper.make_node("Cast", ["A_f32"], ["A_bf16"], to=int(dtype)),
                        helper.make_node(
                            "MatMulPacked",
                            ["A_bf16", "B_const"],
                            ["Y"],
                            domain="com.microsoft",
                            K=k,
                            N=n,
                            packed_type=gtype,
                            activation_type="softcap",
                            softcap=30.0,
                            output_dtype=int(TensorProto.FLOAT),
                        ),
                    ],
                    [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k])],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
                )
                model.graph.initializer.append(numpy_helper.from_array(raw, name="B_const"))
                session = _session(model, "CUDAExecutionProvider")
                m_cases = (1, 8) if n >= 65536 else (1, 8, 33)
                for m in m_cases:
                    with self.subTest(gtype=gtype, n=n, m=m):
                        a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
                        got = session.run(None, {"A_f32": a})[0]
                        results[f"{gtype}_{k}_{n}_{m}"] = got
                        if m > 8:
                            w_ref = _round_to_dtype(_dequantize_weights(raw, k, gtype), dtype)
                            pre = _round_to_dtype(a @ w_ref.T, dtype)
                            ref = 30.0 * np.tanh(pre / 30.0)
                            np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-3)
                del session

        # Q6_K: divisible and remainder splits for narrow (20 warps) and wide (4, 8, or 10 warps) dispatches.
        for k, n in (
            (2304, 2304),
            (2560, 2304),
            (2304, 12288),
            (2560, 12288),
            (2304, 32800),
            (2560, 32800),
            (3072, 32800),
        ):
            raw = _make_synthetic_gguf_rows(rng, n, k, 14, 256, 210, quant_scale=2**-8)
            model = _model(
                [
                    helper.make_node("Cast", ["A_f32"], ["A_bf16"], to=int(dtype)),
                    helper.make_node(
                        "MatMulPacked",
                        ["A_bf16", "B_const"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k,
                        N=n,
                        packed_type=14,
                        activation_type="softcap",
                        softcap=30.0,
                        output_dtype=int(TensorProto.FLOAT),
                    ),
                ],
                [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
            )
            model.graph.initializer.append(numpy_helper.from_array(raw, name="B_const"))
            session = _session(model, "CUDAExecutionProvider")
            for m in (1, 7, 8):
                with self.subTest(gtype=14, k=k, n=n, m=m):
                    a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
                    results[f"14_{k}_{n}_{m}"] = session.run(None, {"A_f32": a})[0]
            del session

        # All Q6_K weights are exactly 1. These values expose different warp partition orders under cancellation.
        k = 2304
        block = np.zeros(210, dtype=np.uint8)
        block[:128] = 0x11
        block[128:192] = 0xAA
        block[192:208] = 1
        block[208:210] = np.array([1.0], dtype="<f2").view(np.uint8)
        row = np.tile(block, k // 256)
        for n, small_index, negative_index, expected in (
            (16, 32, 640, 1.0),
            (10240, 128, 2080, 0.0),
            (32768, 128, 2080, 0.0),
        ):
            raw = np.tile(row, (n, 1))
            model = _model(
                [
                    helper.make_node("Cast", ["A_f32"], ["A_bf16"], to=int(dtype)),
                    helper.make_node(
                        "MatMulPacked",
                        ["A_bf16", "B_const"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k,
                        N=n,
                        packed_type=14,
                        output_dtype=int(TensorProto.FLOAT),
                    ),
                ],
                [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, [1, k])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, n])],
            )
            model.graph.initializer.append(numpy_helper.from_array(raw, name="B_const"))
            a = np.zeros((1, k), dtype=np.float32)
            a[0, 0], a[0, small_index], a[0, negative_index] = 1e8, 1.0, -1e8
            got = _session(model, "CUDAExecutionProvider").run(None, {"A_f32": a})[0]
            np.testing.assert_array_equal(got, np.full_like(got, expected))
            results[f"14_cancel_{n}"] = got
        # Re-probe after session creation so the CUDA EP library is guaranteed to be loaded.
        get_pdl_launches = self._loaded_cuda_ep_function("OrtCudaMatMulPackedGetPdlLaunchCount")
        is_pdl_supported = self._loaded_cuda_ep_function("OrtCudaMatMulPackedIsPdlSupported")
        if get_pdl_launches is not None:
            get_pdl_launches.restype = ctypes.c_uint64
        if is_pdl_supported is not None:
            is_pdl_supported.restype = ctypes.c_int
        pdl_launches_after = int(get_pdl_launches()) if get_pdl_launches is not None else 0
        results["_pdl_launches"] = np.array(max(0, pdl_launches_after - pdl_launches_before), dtype=np.int64)
        results["_pdl_supported"] = np.array(
            int(is_pdl_supported()) if is_pdl_supported is not None else 0, dtype=np.int64
        )
        np.savez(output_path, **results)

    def test_matmul_packed_f16_small_n_respects_allow_unrounded_gemv(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        # F16 weights 1.00390625 (1 + 2^-8, exact in F16) round to 1.0 in BF16 (step 2^-7). With allow_unrounded_gemv=0,
        # M=8 (few-row GEMV threshold) must match M=9 (GEMM path) by rounding F16 weights to BF16; allow_unrounded_gemv=1
        # retains the exact F16 weight value at M=8.
        k, n = 128, 32
        w_f16 = np.full((n, k), np.float16(1.0 + 2.0**-8), dtype=np.float16)
        raw = w_f16.view(np.uint8).reshape(n, k * 2)
        a_f32 = np.ones((9, k), dtype=np.float32)

        def run_case(allow_unrounded):
            model = _model(
                [
                    helper.make_node("Cast", ["A_f32"], ["A_bf16"], to=int(TensorProto.BFLOAT16)),
                    helper.make_node(
                        "MatMulPacked",
                        ["A_bf16", "B_const"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k,
                        N=n,
                        packed_type=1,  # F16
                        output_dtype=int(TensorProto.FLOAT),
                    ),
                ],
                [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
            )
            model.graph.initializer.append(numpy_helper.from_array(raw, name="B_const"))
            sess = _session(model, "CUDAExecutionProvider", allow_unrounded_gemv=str(allow_unrounded))
            y8 = sess.run(None, {"A_f32": a_f32[:8]})[0]
            y9 = sess.run(None, {"A_f32": a_f32[:9]})[0]
            return y8, y9

        y8_rounded, y9_rounded = run_case(0)
        np.testing.assert_array_equal(y8_rounded, y9_rounded[:8])
        np.testing.assert_allclose(y8_rounded, np.full_like(y8_rounded, float(k)), rtol=0.0, atol=1e-4)

        y8_unrounded, _ = run_case(1)
        expected_unrounded = float(k) * float(np.float16(1.0 + 2.0**-8))
        np.testing.assert_allclose(y8_unrounded, np.full_like(y8_unrounded, expected_unrounded), rtol=0.0, atol=1e-4)

    def test_matmul_packed_pdl_fallback_when_disabled(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        output_path = os.environ.get("_ORT_PACKED_TEST_OUTPUT")
        if output_path is None:
            with tempfile.TemporaryDirectory() as work_dir:
                out = os.path.join(work_dir, "fallback.npz")
                env = os.environ.copy()
                for key in (
                    "ORT_MATMUL_PACKED_PRELOAD_PDL",
                    "ORT_MATMUL_PACKED_FEW_ROW_PDL",
                    "ORT_MATMUL_PACKED_Q6K_PDL",
                    "ORT_MATMUL_PACKED_Q6K_WIDE_PDL",
                ):
                    env[key] = "0"
                env["_ORT_PACKED_TEST_OUTPUT"] = out
                subprocess.run(
                    [sys.executable, __file__, f"{type(self).__name__}.{self._testMethodName}"], env=env, check=True
                )
                with np.load(out) as data:
                    self.assertEqual(int(data["pdl_launches"]), 0)
            return

        rng = np.random.default_rng(2049)
        k, n = 2304, 128
        raw = _make_synthetic_gguf_rows(rng, n, k, 30, 1, 2, quant_scale=2**-8)
        model = _model(
            [
                helper.make_node("Cast", ["A_f32"], ["A_bf16"], to=int(TensorProto.BFLOAT16)),
                helper.make_node(
                    "MatMulPacked",
                    ["A_bf16", "B_const"],
                    ["Y"],
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    packed_type=30,
                    output_dtype=int(TensorProto.FLOAT),
                ),
            ],
            [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, [1, k])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, n])],
        )
        model.graph.initializer.append(numpy_helper.from_array(raw, name="B_const"))
        sess = _session(model, "CUDAExecutionProvider")
        get_pdl_launches = self._loaded_cuda_ep_function("OrtCudaMatMulPackedGetPdlLaunchCount")
        if get_pdl_launches is not None:
            get_pdl_launches.restype = ctypes.c_uint64
        before = int(get_pdl_launches()) if get_pdl_launches is not None else 0
        a = _round_to_dtype(rng.standard_normal((1, k), dtype=np.float32) * 0.25, TensorProto.BFLOAT16)
        _ = sess.run(None, {"A_f32": a})[0]
        after = int(get_pdl_launches()) if get_pdl_launches is not None else 0
        np.savez(output_path, pdl_launches=np.array(max(0, after - before), dtype=np.int64))

    def test_moe_packed_sigmoid_routing_situ_and_fused_gate_up(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(34396)
        num_experts, hidden_size, inter_size, top_k = 4, 256, 128, 2
        gtype, bel, bbytes = 8, 32, 34  # Q8_0
        raw_g = np.stack(
            [
                _make_synthetic_gguf_rows(rng, inter_size, hidden_size, gtype, bel, bbytes, quant_scale=2**-8)
                for _ in range(num_experts)
            ],
            axis=0,
        )
        raw_u = np.stack(
            [
                _make_synthetic_gguf_rows(rng, inter_size, hidden_size, gtype, bel, bbytes, quant_scale=2**-8)
                for _ in range(num_experts)
            ],
            axis=0,
        )
        raw_d = np.stack(
            [
                _make_synthetic_gguf_rows(rng, hidden_size, inter_size, gtype, bel, bbytes, quant_scale=2**-8)
                for _ in range(num_experts)
            ],
            axis=0,
        )
        raw_gu = np.concatenate([raw_g, raw_u], axis=1)
        wg = np.stack([_dequantize_weights(raw_g[e], hidden_size, gtype) for e in range(num_experts)], axis=0)
        wu = np.stack([_dequantize_weights(raw_u[e], hidden_size, gtype) for e in range(num_experts)], axis=0)
        wd = np.stack([_dequantize_weights(raw_d[e], inter_size, gtype) for e in range(num_experts)], axis=0)

        gu_scales = np.array([1.25, 0.75, 1.5, 0.9], dtype=np.float32)
        d_scales = np.array([0.8, 1.1, 0.95, 1.3], dtype=np.float32)
        router_bias = np.array([-2.0, -2.0, 3.0, 3.5], dtype=np.float32)
        situ_beta, situ_linear_beta, routed_scale = 3.0, 2.5, 1.5
        dtype = TensorProto.BFLOAT16

        def ref_situ_sigmoid(x_f32, logits_f32):
            m = x_f32.shape[0]
            out = np.zeros((m, hidden_size), dtype=np.float32)
            probs = 1.0 / (1.0 + np.exp(-logits_f32.astype(np.float64)))
            sel_scores = probs + router_bias[None, :]
            for r in range(m):
                order = np.argsort(-sel_scores[r], kind="stable")[:top_k]
                ws = probs[r, order]
                ws = (ws / np.sum(ws)) * routed_scale
                acc = np.zeros(hidden_size, dtype=np.float64)
                for e, w in zip(order, ws, strict=True):
                    g = (x_f32[r].astype(np.float64) @ wg[e].astype(np.float64).T) * float(gu_scales[e])
                    u = (x_f32[r].astype(np.float64) @ wu[e].astype(np.float64).T) * float(gu_scales[e])
                    act_g = (situ_beta * np.tanh(g / situ_beta)) / (1.0 + np.exp(-g))
                    act_u = situ_linear_beta * np.tanh(u / situ_linear_beta)
                    act = _round_to_dtype((act_g * act_u).astype(np.float32), dtype).astype(np.float64)
                    y_e = (act @ wd[e].astype(np.float64).T) * float(d_scales[e])
                    acc += float(w) * y_e
                out[r] = _round_to_dtype(acc.astype(np.float32), dtype)
            return out

        def make_moe_model(fused_gu):
            inits = [
                numpy_helper.from_array(raw_gu if fused_gu else raw_g, name="W_g"),
                numpy_helper.from_array(raw_d, name="W_d"),
                numpy_helper.from_array(gu_scales, name="S_gu"),
                numpy_helper.from_array(d_scales, name="S_d"),
                numpy_helper.from_array(router_bias, name="R_bias"),
            ]
            if not fused_gu:
                inits.append(numpy_helper.from_array(raw_u, name="W_u"))
            node_inputs = ["X_bf16", "R_f32", "W_g", "" if fused_gu else "W_u", "W_d", "", "S_gu", "S_d", "R_bias"]
            attrs = {
                "k": top_k,
                "gate_type": gtype,
                "down_type": gtype,
                "routing_type": "sigmoid",
                "normalize_routing_weights": 1,
                "routed_scaling_factor": routed_scale,
                "activation_type": "situ",
                "situ_beta": situ_beta,
                "situ_linear_beta": situ_linear_beta,
            }
            if not fused_gu:
                attrs["up_type"] = gtype
            m_proto = _model(
                [
                    helper.make_node("Cast", ["X_f32"], ["X_bf16"], to=int(dtype)),
                    helper.make_node("MoEPacked", node_inputs, ["Y_bf16"], domain="com.microsoft", **attrs),
                    helper.make_node("Cast", ["Y_bf16"], ["Y"], to=int(TensorProto.FLOAT)),
                ],
                [
                    helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden_size]),
                    helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, ["M", num_experts]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", hidden_size])],
            )
            m_proto.graph.initializer.extend(inits)
            return m_proto

        def make_cuda_only_session(m_proto):
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            return ort.InferenceSession(
                m_proto.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
            )

        sess_sep = make_cuda_only_session(make_moe_model(False))
        sess_fused = make_cuda_only_session(make_moe_model(True))
        for m in (1, 4, 17):
            with self.subTest(m=m):
                x = _round_to_dtype(rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.25, dtype)
                logits = rng.standard_normal((m, num_experts), dtype=np.float32) * 0.5
                y_sep = sess_sep.run(None, {"X_f32": x, "R_f32": logits})[0]
                y_fused = sess_fused.run(None, {"X_f32": x, "R_f32": logits})[0]
                ref = ref_situ_sigmoid(x, logits)
                np.testing.assert_allclose(y_sep, ref, rtol=3e-2, atol=5e-2)
                np.testing.assert_allclose(y_fused, y_sep, rtol=1e-2, atol=2e-2)

    def test_moe_packed_to_q8_matmul_compute_first_handoff(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        self._require_moe_offload()
        output_path = os.environ.get("_ORT_PACKED_TEST_OUTPUT")
        if output_path is None:
            disabled, enabled = _run_cuda_mode_subprocesses(
                f"{type(self).__name__}.{self._testMethodName}",
                ("ORT_MATMUL_PACKED_COMPUTE_FIRST",),
            )
            self.assertEqual(disabled.keys(), enabled.keys())
            pdl_supported = bool(int(enabled["_pdl_supported"]))
            self.assertEqual(int(disabled["_indep_pdl_launches"]), 0)
            self.assertEqual(int(enabled["_dep_pdl_launches"]), 0)
            if pdl_supported:
                self.assertGreater(int(enabled["_indep_pdl_launches"]), 0)
            for case in disabled:
                if case.startswith("_"):
                    continue
                with self.subTest(case=case):
                    np.testing.assert_array_equal(enabled[case], disabled[case])
            return

        rng = np.random.default_rng(34397)
        num_experts, hidden_size, inter_size, top_k = 4, 512, 256, 2
        gtype, bel, bbytes = 8, 32, 34  # Q8_0
        formats = ((gtype, bel, bbytes),) * 3
        raw_weights, _, slot_bytes = self._offload_moe_weights(rng, num_experts, hidden_size, inter_size, formats)
        raw_q8 = _make_synthetic_gguf_rows(rng, hidden_size, hidden_size, gtype, bel, bbytes, quant_scale=2**-9)
        dtype = TensorProto.BFLOAT16
        results = {}
        pdl_supported = 0

        for dep_on_moe in (False, True):
            mm_in = "MOE_bf16" if dep_on_moe else "S_bf16"
            m_proto = _model(
                [
                    helper.make_node("Cast", ["X_f32"], ["X_bf16"], to=int(dtype)),
                    helper.make_node("Cast", ["S_f32"], ["S_bf16"], to=int(dtype)),
                    helper.make_node(
                        "MoEPacked",
                        ["X_bf16", "R_f32", "G", "U", "D"],
                        ["MOE_bf16"],
                        domain="com.microsoft",
                        k=top_k,
                        normalize_routing_weights=1,
                        activation_type="swiglu",
                        gate_type=gtype,
                        up_type=gtype,
                        down_type=gtype,
                    ),
                    helper.make_node(
                        "MatMulPacked",
                        [mm_in, "W_q8"],
                        ["MM_out"],
                        domain="com.microsoft",
                        K=hidden_size,
                        N=hidden_size,
                        packed_type=gtype,
                        output_dtype=int(TensorProto.FLOAT),
                    ),
                    helper.make_node("Cast", ["MOE_bf16"], ["MOE_out"], to=int(TensorProto.FLOAT)),
                ],
                [
                    helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, [2, hidden_size]),
                    helper.make_tensor_value_info("S_f32", TensorProto.FLOAT, [2, hidden_size]),
                    helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, [2, num_experts]),
                ],
                [
                    helper.make_tensor_value_info("MOE_out", TensorProto.FLOAT, [2, hidden_size]),
                    helper.make_tensor_value_info("MM_out", TensorProto.FLOAT, [2, hidden_size]),
                ],
            )
            for name, raw in zip(("G", "U", "D"), raw_weights, strict=True):
                m_proto.graph.initializer.append(numpy_helper.from_array(raw, name=name))
            m_proto.graph.initializer.append(numpy_helper.from_array(raw_q8, name="W_q8"))

            sess = self._offload_session(
                m_proto,
                2 * slot_bytes + 4096,
                {
                    "enable_cuda_graph": "1",
                    "session.disable_cpu_ep_fallback": "1",
                },
            )
            get_pdl_launches = self._loaded_cuda_ep_function("OrtCudaMatMulPackedGetPdlLaunchCount")
            is_pdl_supported = self._loaded_cuda_ep_function("OrtCudaMatMulPackedIsPdlSupported")
            if get_pdl_launches is not None:
                get_pdl_launches.restype = ctypes.c_uint64
            if is_pdl_supported is not None:
                is_pdl_supported.restype = ctypes.c_int
                pdl_supported = int(is_pdl_supported())
            pdl_before = int(get_pdl_launches()) if get_pdl_launches is not None else 0

            x = _round_to_dtype(rng.standard_normal((2, hidden_size), dtype=np.float32) * 0.25, dtype)
            s = _round_to_dtype(rng.standard_normal((2, hidden_size), dtype=np.float32) * 0.25, dtype)
            r_in = rng.standard_normal((2, num_experts), dtype=np.float32)
            x_v = ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0)
            s_v = ort.OrtValue.ortvalue_from_numpy(s, "cuda", 0)
            r_v = ort.OrtValue.ortvalue_from_numpy(r_in, "cuda", 0)
            moe_v = ort.OrtValue.ortvalue_from_numpy(np.zeros((2, hidden_size), dtype=np.float32), "cuda", 0)
            mm_v = ort.OrtValue.ortvalue_from_numpy(np.zeros((2, hidden_size), dtype=np.float32), "cuda", 0)
            binding = sess.io_binding()
            binding.bind_ortvalue_input("X_f32", x_v)
            binding.bind_ortvalue_input("S_f32", s_v)
            binding.bind_ortvalue_input("R_f32", r_v)
            binding.bind_ortvalue_output("MOE_out", moe_v)
            binding.bind_ortvalue_output("MM_out", mm_v)
            for _ in range(3):
                sess.run_with_iobinding(binding)
            pdl_after = int(get_pdl_launches()) if get_pdl_launches is not None else 0
            tag = "dep" if dep_on_moe else "indep"
            results[f"{tag}_moe"] = moe_v.numpy()
            results[f"{tag}_mm"] = mm_v.numpy()
            results[f"_{tag}_pdl_launches"] = np.array(max(0, pdl_after - pdl_before), dtype=np.int64)
            del sess
        results["_pdl_supported"] = np.array(pdl_supported, dtype=np.int64)
        np.savez(output_path, **results)

    def test_moe_packed_sm12x_nvfp4_and_situ_pipe_parity(self):
        if TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM80+")
        output_path = os.environ.get("_ORT_PACKED_TEST_OUTPUT")
        if output_path is None:
            disabled, enabled = _run_cuda_mode_subprocesses(
                f"{type(self).__name__}.{self._testMethodName}",
                (
                    "ORT_MOE_PACKED_SM120A_NVFP4",
                    "ORT_MOE_PACKED_SM120A_DECODE_PIPE",
                    "ORT_MOE_PACKED_DECODE_PIPE",
                    "ORT_MOE_PACKED_ALLGPU_FUSED_TOPK",
                ),
            )
            self.assertEqual(disabled.keys(), enabled.keys())
            for case in disabled:
                with self.subTest(case=case):
                    reference = disabled[case]
                    relative_l2 = np.linalg.norm(enabled[case] - reference) / np.linalg.norm(reference)
                    if case == "40_40_65":
                        # The fast prefill path quantizes both activation matrices to NVFP4.
                        self.assertLess(relative_l2, 0.20)
                    else:
                        self.assertLess(relative_l2, 0.005)
                        np.testing.assert_allclose(
                            enabled[case], reference, rtol=1e-2, atol=5e-3 + 0.002 * np.max(np.abs(reference))
                        )
            return

        rng = np.random.default_rng(2042)
        dtype = TensorProto.BFLOAT16
        # 128 experts exercise fused pure-GPU and mapped full-resident routing, situ activation, and FC2 TMA pipes.
        num_experts, hidden_size, inter_size, top_k = 128, 512, 1536, 8
        # A reversed profile plus an elastic slot makes the fully resident expert map non-identity.
        profile_path = output_path + ".profile"
        with open(profile_path, "wb") as profile:
            profile.write(struct.pack("<6I", 0x50525453, 1, 1, num_experts, num_experts, num_experts))
            profile.writelines(struct.pack("<2H", 0, expert) for expert in reversed(range(num_experts)))
        bias = rng.uniform(-0.1, 0.1, size=(num_experts,)).astype(np.float32)
        gu_scales = rng.uniform(0.8, 1.2, size=(num_experts,)).astype(np.float32)
        dn_scales = rng.uniform(0.8, 1.2, size=(num_experts,)).astype(np.float32)
        results = {}

        def make_nvfp4_rows(rows, cols):
            raw = rng.integers(0, 256, size=(rows, cols // 64, 36), dtype=np.uint8)
            raw[..., :4] = rng.integers(0x34, 0x3C, size=(rows, cols // 64, 4), dtype=np.uint8)
            return raw.reshape(rows, -1)

        for g_fmt, d_fmt in (
            ((40, 64, 36), (40, 64, 36)),  # NVFP4 FC1 + NVFP4 FC2 (SM120/121 mxf4nvf4 prefill + PipeNvfp4Sm120 decode)
            ((18, 256, 98), (20, 32, 18)),  # IQ3_XXS FC1 + IQ4_NL FC2 (PipeKernel situ + scales + 6-buf IQ4_NL FC2)
            ((12, 256, 144), (6, 32, 22)),  # Q4_K FC1 + Q5_0 FC2
            ((13, 256, 176), (6, 32, 22)),  # Q5_K FC1 + Q5_0 FC2
        ):
            if g_fmt[0] == 40:
                g_raw = make_nvfp4_rows(num_experts * inter_size, hidden_size).reshape(num_experts, inter_size, -1)
                u_raw = make_nvfp4_rows(num_experts * inter_size, hidden_size).reshape(num_experts, inter_size, -1)
            else:
                g_raw = _make_synthetic_gguf_rows(
                    rng, num_experts * inter_size, hidden_size, *g_fmt, quant_scale=2**-9
                ).reshape(num_experts, inter_size, -1)
                u_raw = _make_synthetic_gguf_rows(
                    rng, num_experts * inter_size, hidden_size, *g_fmt, quant_scale=2**-9
                ).reshape(num_experts, inter_size, -1)
            if d_fmt[0] == 40:
                d_raw = make_nvfp4_rows(num_experts * hidden_size, inter_size).reshape(num_experts, hidden_size, -1)
            else:
                d_raw = _make_synthetic_gguf_rows(
                    rng, num_experts * hidden_size, inter_size, *d_fmt, quant_scale=2**-9
                ).reshape(num_experts, hidden_size, -1)

            gu_fused = np.concatenate([g_raw, u_raw], axis=1)
            model = _model(
                [
                    helper.make_node("Cast", ["X_f32"], ["X"], to=int(dtype)),
                    helper.make_node("Add", ["B_f32", "B_offset"], ["B"]),
                    helper.make_node(
                        "MoEPacked",
                        ["X", "R_f32", "GU", "", "D", "", "GU_S", "D_S", "B"],
                        ["Y"],
                        domain="com.microsoft",
                        k=top_k,
                        normalize_routing_weights=1,
                        routed_scaling_factor=8.0,
                        routing_epsilon=1e-20,
                        activation_type="situ",
                        routing_type="sigmoid",
                        situ_beta=4.0,
                        situ_linear_beta=25.0,
                        gate_type=g_fmt[0],
                        up_type=g_fmt[0],
                        down_type=d_fmt[0],
                    ),
                    helper.make_node("Cast", ["Y"], ["Y_f32"], to=int(TensorProto.FLOAT)),
                ],
                [
                    helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden_size]),
                    helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, ["M", num_experts]),
                    helper.make_tensor_value_info("B_f32", TensorProto.FLOAT, [num_experts]),
                ],
                [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", hidden_size])],
            )
            for name, arr in (
                ("GU", gu_fused),
                ("D", d_raw),
                ("GU_S", gu_scales),
                ("D_S", dn_scales),
                ("B_offset", np.array(0.03125, dtype=np.float32)),
            ):
                model.graph.initializer.append(numpy_helper.from_array(arr, name=name))

            sess_gpu = _session(model, "CUDAExecutionProvider")
            slot_bytes = gu_fused[0].nbytes + d_raw[0].nbytes
            sess_offload_full = self._offload_session(
                model,
                num_experts * slot_bytes + (1 << 20),
                {
                    "session.moe.offload.placement": "static",
                    "session.moe.offload.pinned_bytes": "0",
                    "session.moe.offload.popularity_file": profile_path,
                    "session.moe.offload.elastic_reclaim_bytes": str(slot_bytes),
                },
            )

            for m in (1, 8, 65):
                with self.subTest(gate_type=g_fmt[0], down_type=d_fmt[0], m=m):
                    x = _round_to_dtype(rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.25, dtype)
                    logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                    current_bias = bias.copy()
                    current_bias[(m * 3) % num_experts] += 0.35
                    feeds = {"X_f32": x, "R_f32": logits, "B_f32": current_bias}
                    got_gpu = sess_gpu.run(None, feeds)[0]
                    got_off = sess_offload_full.run(None, feeds)[0]
                    if g_fmt[0] == 40:
                        self.assertGreater(float(np.max(np.abs(got_gpu))), 1.0)
                        if m == 65:
                            for row in (0, 32, 64):
                                ref = _nvfp4_situ_reference(
                                    x[row],
                                    logits[row],
                                    current_bias + 0.03125,
                                    g_raw,
                                    u_raw,
                                    d_raw,
                                    gu_scales,
                                    dn_scales,
                                    top_k,
                                    quantized=False,
                                )
                                references = [ref]
                                if os.environ["ORT_MOE_PACKED_SM120A_NVFP4"] != "0":
                                    references.append(
                                        _nvfp4_situ_reference(
                                            x[row],
                                            logits[row],
                                            current_bias + 0.03125,
                                            g_raw,
                                            u_raw,
                                            d_raw,
                                            gu_scales,
                                            dn_scales,
                                            top_k,
                                            quantized=True,
                                        )
                                    )
                                errors = [
                                    np.linalg.norm(got_gpu[row] - ref) / np.linalg.norm(ref) for ref in references
                                ]
                                self.assertLess(min(errors), 0.005, f"row {row}: reference errors {errors}")
                    np.testing.assert_allclose(got_off, got_gpu, rtol=1e-2, atol=5e-3)
                    results[f"{g_fmt[0]}_{d_fmt[0]}_{m}"] = got_gpu
            del sess_gpu, sess_offload_full
            gc.collect()
        np.savez(output_path, **results)

    def test_moe_packed_nvfp4_prefill_128_route_tiles_parity(self):
        if _cuda_compute_capability() not in ((12, 0), (12, 1)):
            self.skipTest("Requires CUDA SM120/121 native NVFP4 kernels")
        if os.environ.get("ORT_MOE_PACKED_SM120A_NVFP4", "1") == "0":
            self.skipTest("Native NVFP4 kernels are disabled")
        output_path = os.environ.get("_ORT_PACKED_TEST_OUTPUT")
        if output_path is None:
            narrow, wide = _run_cuda_mode_subprocesses(
                f"{type(self).__name__}.{self._testMethodName}",
                ("ORT_MOE_PACKED_PREFILL_TILE128_MIN_ROUTES",),
            )
            self.assertEqual(narrow.keys(), wide.keys())
            for case in narrow:
                with self.subTest(case=case):
                    np.testing.assert_array_equal(wide[case], narrow[case])
            return

        rng = np.random.default_rng(2049)
        experts, hidden, inter, top_k = 8, 576, 320, 8
        model = _moe_model(
            experts,
            hidden,
            inter,
            top_k,
            TensorProto.BFLOAT16,
            (40, 40, 40),
            (hidden // 64 * 36, hidden // 64 * 36, inter // 64 * 36),
            True,
        )
        weights = {}
        for name, rows, cols in (("G", inter, hidden), ("U", inter, hidden), ("D", hidden, inter)):
            raw = rng.integers(0, 256, size=(experts, rows, cols // 64, 36), dtype=np.uint8)
            raw[..., :4] = rng.integers(0x24, 0x2C, size=raw[..., :4].shape, dtype=np.uint8)
            weights[name] = raw.reshape(experts, rows, -1)
        session = _session(model, "CUDAExecutionProvider")
        results = {}
        # All rows visit every expert: full 128-route tiles plus one- and nine-route tails.
        # Non-256-multiple dimensions also exercise partial K chunks in both GEMMs.
        for rows in (257, 1024, 1033):
            feeds = {
                **weights,
                "X_f32": rng.normal(0, 0.25, size=(rows, hidden)).astype(np.float32),
                "R_f32": rng.normal(size=(rows, experts)).astype(np.float32),
            }
            results[str(rows)] = session.run(None, feeds)[0]
            self.assertTrue(np.isfinite(results[str(rows)]).all())
            self.assertGreater(float(np.max(np.abs(results[str(rows)]))), 0.0)
        np.savez(output_path, **results)

    def test_moe_packed_bf16_kquant_fc2_pipe_parity(self):
        """BF16 SM90+ MoEPacked FC2 TMA+PDL pipe dispatch across Q4_K (12), Q5_K (13), and Q6_K (14)."""
        cap = _cuda_compute_capability()
        if cap is None or cap[0] < 9 or TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM90+ with BF16 support")
        output_path = os.environ.get("_ORT_PACKED_TEST_OUTPUT")
        if output_path is None:
            disabled, enabled = _run_cuda_mode_subprocesses(
                f"{type(self).__name__}.{self._testMethodName}",
                ("ORT_MOE_PACKED_DECODE_PIPE", "ORT_MOE_PACKED_SM120A_DECODE_PIPE", "ORT_MOE_PACKED_ALLGPU_PIPE"),
            )
            self.assertEqual(disabled.keys(), enabled.keys())
            # GetMoEPackedPipeDevice() rejects the pipe when the build has no sm_90+ image for this device, so both
            # subprocesses then run the same fallback and produce identical bits.
            if all(np.array_equal(enabled[case], disabled[case]) for case in disabled):
                self.skipTest("MoEPacked FC2 pipe did not dispatch (no compatible sm_90+ kernel image)")
            for case in disabled:
                with self.subTest(case=case):
                    ref = disabled[case]
                    got = enabled[case]
                    rel_l2 = np.linalg.norm(got - ref) / np.linalg.norm(ref)
                    self.assertLess(rel_l2, 0.005)
                    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=5e-3 + 0.002 * np.max(np.abs(ref)))
            return

        rng = np.random.default_rng(2051)
        dtype = TensorProto.BFLOAT16
        # >= 128 experts and inter_size % 256 == 0 enter MoEPackedFc2PipeKernel on SM90+.
        num_experts, hidden_size, inter_size, top_k = 128, 512, 512, 8
        results = {}
        for g_fmt, d_fmt in (
            ((12, 256, 144), (12, 256, 144)),  # Q4_K FC1 + Q4_K FC2 pipe
            ((12, 256, 144), (13, 256, 176)),  # Q4_K FC1 + Q5_K FC2 pipe
            ((12, 256, 144), (14, 256, 210)),  # Q4_K FC1 + Q6_K (PipeQ6KHalf) FC2 pipe
        ):
            g_raw = _make_synthetic_gguf_rows(
                rng, num_experts * inter_size, hidden_size, *g_fmt, quant_scale=2**-9
            ).reshape(num_experts, inter_size, -1)
            u_raw = _make_synthetic_gguf_rows(
                rng, num_experts * inter_size, hidden_size, *g_fmt, quant_scale=2**-9
            ).reshape(num_experts, inter_size, -1)
            d_raw = _make_synthetic_gguf_rows(
                rng, num_experts * hidden_size, inter_size, *d_fmt, quant_scale=2**-9
            ).reshape(num_experts, hidden_size, -1)
            model = _moe_model(
                num_experts,
                hidden_size,
                inter_size,
                top_k,
                dtype,
                (g_fmt[0], g_fmt[0], d_fmt[0]),
                (g_raw.shape[-1], u_raw.shape[-1], d_raw.shape[-1]),
                True,
            )
            sess = _session(model, "CUDAExecutionProvider")
            for m in (1, 8):
                with self.subTest(down_type=d_fmt[0], m=m):
                    x = _round_to_dtype(rng.standard_normal((m, hidden_size), dtype=np.float32) * 0.25, dtype)
                    logits = rng.standard_normal((m, num_experts), dtype=np.float32)
                    got = sess.run(None, {"X_f32": x, "R_f32": logits, "G": g_raw, "U": u_raw, "D": d_raw})[0]
                    self.assertTrue(np.isfinite(got).all())
                    self.assertGreater(float(np.max(np.abs(got))), 0.0)
                    results[f"d{d_fmt[0]}_m{m}"] = got
            del sess
            gc.collect()
        np.savez(output_path, **results)

    def test_matmul_packed_q8_0_w8a8_prefill(self):
        """Opt-in SM120/SM89 Q8_0 W8A8 INT8 TC prefill: opt-in gating, tolerance, chunking, NaN/tiny rows, fallbacks."""
        cap = _cuda_compute_capability()
        if cap not in ((12, 0), (8, 9)) or TensorProto.BFLOAT16 not in self.activation_dtypes:
            self.skipTest("Requires CUDA SM120 or SM89 with BF16 support")

        def _make_q8_0_model(n, k, raw_b):
            graph = helper.make_graph(
                [
                    helper.make_node("Cast", ["A_f32"], ["A"], to=int(TensorProto.BFLOAT16)),
                    helper.make_node(
                        "MatMulPacked",
                        ["A", "B"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k,
                        N=n,
                        packed_type=8,
                    ),
                    helper.make_node("Cast", ["Y"], ["Y_f32"], to=int(TensorProto.FLOAT)),
                ],
                "matmul_packed_q8_0_w8a8",
                [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k])],
                [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", n])],
                [numpy_helper.from_array(raw_b, "B")],
            )
            return helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

        def _make_session(model, w8a8_opt=None, deterministic=False, cuda_graph=False):
            so = ort.SessionOptions()
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            if w8a8_opt is not None:
                so.add_session_config_entry("ep.cuda.matmul_packed_q8_w8a8_prefill", w8a8_opt)
            so.use_deterministic_compute = deterministic
            prov = [("CUDAExecutionProvider", {"enable_cuda_graph": "1"})] if cuda_graph else ["CUDAExecutionProvider"]
            # The kernel falls back to ORT_MATMUL_PACKED_Q8_W8A8_PREFILL when the session option is absent; pin it off
            # so the default sessions stay on the BF16 path.
            with mock.patch.dict(os.environ, {"ORT_MATMUL_PACKED_Q8_W8A8_PREFILL": "0"}):
                return ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=prov)

        rng = np.random.default_rng(2052)
        n, k = 128, 128
        raw_b = _make_synthetic_gguf_rows(rng, n, k, 8, 32, 34, quant_scale=2**-7)
        # Introduce varied per-block scales across columns (1e-4 to 1e-1).
        b_blocks = raw_b.reshape(n, k // 32, 34).copy()
        scales_f16 = rng.uniform(1e-4, 1e-1, size=(n, k // 32)).astype(np.float16)
        b_blocks[:, :, :2] = scales_f16.view(np.uint8).reshape(n, k // 32, 2)
        raw_b = b_blocks.reshape(n, -1)
        w_ref = _round_to_dtype(_dequantize_weights(raw_b, k, 8), TensorProto.BFLOAT16)
        model = _make_q8_0_model(n, k, raw_b)

        # Invalid option value must fail session creation.
        with self.assertRaisesRegex(Exception, "ep.cuda.matmul_packed_q8_w8a8_prefill"):
            _make_session(model, w8a8_opt="yes")

        sess_default = _make_session(model)
        sess_w8a8 = _make_session(model, w8a8_opt="1")
        sess_det = _make_session(model, w8a8_opt="1", deterministic=True)

        # 1) Default (opt-out) and deterministic fallback preserve exact BF16-rounded numerics on high-dynamic-range rows.
        a_hdr = np.zeros((512, k), dtype=np.float32)
        a_hdr[:, 0] = 32768.0
        a_hdr[:, 1] = 1.0
        # Build unit Q8_0 weight selecting element 1 with scale 1.0 (element 0 = 0, element 1 = 1).
        hdr_b = np.zeros((16, k // 32, 34), dtype=np.uint8)
        hdr_b[:, :, :2] = np.array([1.0], dtype=np.float16).view(np.uint8)
        hdr_b[:, 0, 2 + 1] = 1
        hdr_model = _make_q8_0_model(16, k, hdr_b.reshape(16, -1))
        out_def = _make_session(hdr_model).run(None, {"A_f32": a_hdr})[0]
        out_opt_off = _make_session(hdr_model, w8a8_opt="0").run(None, {"A_f32": a_hdr})[0]
        out_det = _make_session(hdr_model, w8a8_opt="1", deterministic=True).run(None, {"A_f32": a_hdr})[0]
        out_w8a8 = _make_session(hdr_model, w8a8_opt="1").run(None, {"A_f32": a_hdr})[0]
        np.testing.assert_allclose(out_def, 1.0, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(out_opt_off, 1.0, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(out_det, 1.0, atol=0.0, rtol=0.0)
        if ", cuda-plugin-ep=" in ort.get_build_info() or any(
            device.ep_name == "CUDAExecutionProvider" for device in ort.get_ep_devices()
        ):
            np.testing.assert_array_equal(out_w8a8, out_opt_off)
            return
        # W8A8 actually dispatched on opt-in (row-wise INT8 rounds 1.0 relative to 32768.0 to 0).
        np.testing.assert_allclose(out_w8a8, 0.0, atol=0.0, rtol=0.0)

        # 2) Dispatch boundary (M=511 BF16 vs M=512 W8A8) with varied block scales (W8A8 relative L2 tolerance < 3%).
        for m in (511, 512):
            with self.subTest(m=m):
                a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.5, TensorProto.BFLOAT16)
                ref = a @ w_ref.T
                got = sess_w8a8.run(None, {"A_f32": a})[0]
                got_def = sess_default.run(None, {"A_f32": a})[0]
                rel_l2 = np.linalg.norm(got - ref) / np.linalg.norm(ref)
                if m < 512:
                    np.testing.assert_array_equal(got, got_def)
                    self.assertLess(rel_l2, 0.01)
                else:
                    self.assertLess(rel_l2, 0.03)
                    self.assertFalse(np.array_equal(got, got_def))

        # 3) Exceptional inputs: tiny finite BF16 row (max = 2^-125 -> 127/max overflows FP32) and NaN activation row.
        a_exc = _round_to_dtype(rng.standard_normal((512, k), dtype=np.float32) * 0.5, TensorProto.BFLOAT16)
        a_exc[0, :] = np.float32(2.0**-125)
        a_exc[1, 3] = np.nan
        got_exc = sess_w8a8.run(None, {"A_f32": a_exc})[0]
        self.assertTrue(np.isfinite(got_exc[0]).all())
        self.assertGreater(float(np.max(np.abs(got_exc[0]))), 0.0)
        self.assertTrue(np.isnan(got_exc[1]).all())
        self.assertTrue(np.isfinite(got_exc[2:]).all())

        # 4) NaN Q8_0 weight block scale propagates NaN into that output column.
        nan_b = b_blocks.copy()
        nan_b[0, 0, :2] = np.array([np.nan], dtype=np.float16).view(np.uint8)
        sess_nan_w = _make_session(_make_q8_0_model(n, k, nan_b.reshape(n, -1)), w8a8_opt="1")
        a_ok = _round_to_dtype(rng.standard_normal((512, k), dtype=np.float32) * 0.5, TensorProto.BFLOAT16)
        got_nan_w = sess_nan_w.run(None, {"A_f32": a_ok})[0]
        self.assertTrue(np.isnan(got_nan_w[:, 0]).all())
        self.assertTrue(np.isfinite(got_nan_w[:, 1:]).all())

        # BF16 fallback for exceptional rows/columns preserves signed infinity. The finite dot must not overflow
        # while applying the W8A8 scales: 64 * 2^120 * 2^-7 = 2^119.
        inf_b = np.ones((16, 2, 34), dtype=np.uint8)
        inf_b[:, :, :2] = np.array([2**-7], dtype=np.float16).view(np.uint8)
        inf_b[0, 0, :2] = np.array([np.inf], dtype=np.float16).view(np.uint8)
        inf_model = _make_q8_0_model(16, 64, inf_b.reshape(16, -1))
        a_inf = np.ones((512, 64), dtype=np.float32)
        a_inf[0, 0] = np.inf
        a_inf[1, 0] = -np.inf
        a_inf[2, :] = 2**120
        got_inf = _make_session(inf_model, w8a8_opt="1").run(None, {"A_f32": a_inf})[0]
        ref_inf = _make_session(inf_model, w8a8_opt="0").run(None, {"A_f32": a_inf})[0]
        np.testing.assert_array_equal(got_inf[:3], ref_inf[:3])
        np.testing.assert_array_equal(got_inf[:, 0], ref_inf[:, 0])
        self.assertTrue(np.isposinf(got_inf[0, 1]))
        self.assertTrue(np.isneginf(got_inf[1, 1]))
        self.assertTrue(np.isposinf(got_inf[3, 0]))
        np.testing.assert_array_equal(got_inf[2, 1:], np.full(15, 2.0**119, dtype=np.float32))

        # 5) Multi-chunk M: N=131072, K=64 caps C buffer at 128 MiB -> 256 rows/chunk (2 chunks at M=512).
        big_n, small_k = 131072, 64
        big_b = np.zeros((big_n, small_k // 32, 34), dtype=np.uint8)
        big_b[:, :, :2] = np.array([0.0625], dtype=np.float16).view(np.uint8)
        big_b[:, :, 2:] = np.int8(2).view(np.uint8)
        sess_big = _make_session(_make_q8_0_model(big_n, small_k, big_b.reshape(big_n, -1)), w8a8_opt="1")
        a_big = np.ones((512, small_k), dtype=np.float32)
        got_big = sess_big.run(None, {"A_f32": a_big})[0]
        np.testing.assert_allclose(got_big, 8.0, rtol=1e-2, atol=1e-2)

        # 6) A graph-enabled session must use the BF16 path from the first warm-up through replay.
        sess_cg = _make_session(hdr_model, w8a8_opt="1", cuda_graph=True)
        in_buf = _CudaDriverBuffer(a_hdr.nbytes)
        in_buf.copy_from_numpy(a_hdr)
        out_buf = _CudaDriverBuffer(out_def.nbytes)
        binding = sess_cg.io_binding()
        binding.bind_input("A_f32", "cuda", 0, np.float32, list(a_hdr.shape), in_buf.data_ptr())
        binding.bind_output("Y_f32", "cuda", 0, np.float32, list(out_def.shape), out_buf.data_ptr())
        for phase in ("first warm-up", "second warm-up", "capture", "replay"):
            with self.subTest(phase=phase):
                sess_cg.run_with_iobinding(binding)
                got_cg = out_buf.to_numpy_u8().view(np.float32).reshape(out_def.shape)
                np.testing.assert_array_equal(got_cg, out_def)
        del sess_default, sess_w8a8, sess_det, sess_nan_w, sess_big, sess_cg
        gc.collect()


def _dequantize_ptq1_0_ref(raw: np.ndarray, k: int) -> np.ndarray:
    """Independent reference decoder matching PrismML ggml dequantize_row_ptq1_0."""
    assert k % 128 == 0
    rows = raw.shape[0]
    nb = k // 128
    assert raw.shape == (rows, nb * 28)
    pow3 = (1, 3, 9, 27, 81)
    out = np.empty((rows, k), dtype=np.float32)
    for r in range(rows):
        for b in range(nb):
            blk = raw[r, b * 28 : (b + 1) * 28]
            qs = blk[:24].astype(np.uint16)
            qh = blk[24:26].astype(np.uint16)
            d = float(blk[26:28].view("<f2")[0].astype(np.float32))
            base = b * 128
            for n, p3 in enumerate(pow3):
                q = (qs[:16] * p3) & 0xFF
                out[r, base + n * 16 : base + (n + 1) * 16] = (((q * 3) >> 8).astype(np.int32) - 1) * d
            for n, p3 in enumerate(pow3):
                q = (qs[16:24] * p3) & 0xFF
                out[r, base + 80 + n * 8 : base + 80 + (n + 1) * 8] = (((q * 3) >> 8).astype(np.int32) - 1) * d
            for n in range(4):
                p3 = pow3[n]
                q = (qh * p3) & 0xFF
                out[r, base + 120 + n * 2 : base + 120 + (n + 1) * 2] = (((q * 3) >> 8).astype(np.int32) - 1) * d
    return out


def _sylvester_hadamard_ref(x: np.ndarray, block_size: int, pre=None, post=None) -> np.ndarray:
    orig_shape = x.shape
    k = orig_shape[-1]
    assert k % block_size == 0
    y = x.astype(np.float32).reshape(-1, k).copy()
    if pre is not None:
        y *= pre.astype(np.float32)[None, :]
    y_blk = y.reshape(-1, block_size)
    h = 1
    while h < block_size:
        y_view = y_blk.reshape(-1, block_size // (2 * h), 2, h)
        a = y_view[:, :, 0, :].copy()
        b = y_view[:, :, 1, :].copy()
        y_view[:, :, 0, :] = a + b
        y_view[:, :, 1, :] = a - b
        h *= 2
    y *= np.float32(block_size**-0.5)
    if post is not None:
        y *= post.astype(np.float32)[None, :]
    return y.reshape(orig_shape)


class TestPtq1AndFastWalshHadamard(unittest.TestCase):
    def test_ptq1_gather_packed_cpu_and_cuda_match_reference(self):
        rng = np.random.default_rng(20261130)
        k, vocab = 256, 7
        raw = _make_synthetic_gguf_rows(rng, vocab, k, 143, 128, 28, quant_scale=0.125)
        # Ensure exhaustive byte coverage in block 0 across 0..255.
        for r in range(vocab):
            raw[r, :26] = np.arange(r * 37, r * 37 + 26, dtype=np.uint8)
        ref_table = _dequantize_ptq1_0_ref(raw, k)
        indices = np.array([3, 0, -1, vocab + 2, 6, 1], dtype=np.int64)
        safe_idx = np.where((indices >= 0) & (indices < vocab), indices, 0)

        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")

        for provider in providers:
            for out_dt in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
                if (
                    provider == "CUDAExecutionProvider"
                    and out_dt == TensorProto.BFLOAT16
                    and not _cuda_bf16_supported()
                ):
                    continue
                model = _gather_model(vocab, k, raw.shape[1], 143, dtype=out_dt)
                sess = _session(model, provider)
                got = sess.run(None, {"W": raw, "I": indices})[0]
                expected = ref_table[safe_idx]
                if out_dt != TensorProto.FLOAT:
                    expected = _round_to_dtype(expected, out_dt)
                np.testing.assert_array_equal(got, expected)

    def test_ptq1_matmul_packed_cuda_decode_and_prefill(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        rng = np.random.default_rng(20261131)
        k, n = 512, 37
        raw = _make_synthetic_gguf_rows(rng, n, k, 143, 128, 28, quant_scale=2**-5)
        ref_w = _dequantize_ptq1_0_ref(raw, k)
        dtypes = [TensorProto.FLOAT16]
        if _cuda_bf16_supported():
            dtypes.append(TensorProto.BFLOAT16)

        for dtype in dtypes:
            w_typed = _round_to_dtype(ref_w, dtype)
            for m in (1, 2, 3, 4, 8, 16, 48, 128, 160):
                for act in ("none", "silu"):
                    nodes = [
                        helper.make_node("Cast", ["A_f32"], ["A_typed"], to=int(dtype)),
                        helper.make_node(
                            "MatMulPacked",
                            ["A_typed", "B"],
                            ["Y_typed"],
                            domain="com.microsoft",
                            K=k,
                            N=n,
                            packed_type=143,
                            activation_type=act,
                        ),
                        helper.make_node("Cast", ["Y_typed"], ["Y"], to=int(TensorProto.FLOAT)),
                    ]
                    model = _model(
                        nodes,
                        [
                            helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                            helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
                        ],
                        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
                    )
                    sess = _session(model, "CUDAExecutionProvider")
                    a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
                    got = sess.run(None, {"A_f32": a, "B": raw})[0]
                    ref = a @ w_typed.T
                    if act == "silu":
                        v = _round_to_dtype(ref, dtype)
                        ref = v / (1.0 + np.exp(-v))
                    ref = _round_to_dtype(ref, dtype)
                    atol = 2e-2 if dtype == TensorProto.BFLOAT16 else 4e-3
                    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=atol)

            # Also verify output_dtype=FLOAT on both decode (M=3) and BM=128 prefill (M=128)
            for m in (3, 128):
                nodes = [
                    helper.make_node("Cast", ["A_f32"], ["A_typed"], to=int(dtype)),
                    helper.make_node(
                        "MatMulPacked",
                        ["A_typed", "B"],
                        ["Y"],
                        domain="com.microsoft",
                        K=k,
                        N=n,
                        packed_type=143,
                        output_dtype=int(TensorProto.FLOAT),
                    ),
                ]
                model = _model(
                    nodes,
                    [
                        helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                        helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
                    ],
                    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
                )
                sess = _session(model, "CUDAExecutionProvider")
                a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
                got = sess.run(None, {"A_f32": a, "B": raw})[0]
                ref = a @ w_typed.T
                atol = 2e-2 if dtype == TensorProto.BFLOAT16 else 4e-3
                np.testing.assert_allclose(got, ref, rtol=1e-2, atol=atol)

    def test_ptq1_matmul_packed_cuda_multi_cta_shapes(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        rng = np.random.default_rng(20261133)
        # K / 128 = 10 exercises the GEMV epilogue tail; N = 200 spans several partial GEMV/MMQ CTAs.
        k, n = 1280, 200
        raw = _make_synthetic_gguf_rows(rng, n, k, 143, 128, 28, quant_scale=2**-6)
        ref_w = _dequantize_ptq1_0_ref(raw, k)
        dtypes = [TensorProto.FLOAT16]
        if _cuda_bf16_supported():
            dtypes.append(TensorProto.BFLOAT16)
        for dtype in dtypes:
            session = _session(_matmul_model(k, n, raw.shape[1], 143, dtype), "CUDAExecutionProvider")
            w_typed = _round_to_dtype(ref_w, dtype)
            for m in (1, 5, 8, 9, 65, 300):
                with self.subTest(dtype=dtype, m=m):
                    a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
                    got = session.run(None, {"A_f32": a, "B": raw})[0]
                    ref = _round_to_dtype(a @ w_typed.T, dtype)
                    atol = 3e-2 if dtype == TensorProto.BFLOAT16 else 8e-3
                    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=atol)

    def test_ptq1_matmul_packed_cuda_stream_k(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        # The stream-K choice is cached per process; run both forced stream-K (2) and pure tiling fallback (0)
        # in child processes, verify dispatch directly via PTQ1_MMQ_DISPATCH, and compare both against the
        # same NumPy reference.
        mode = os.environ.get("ORT_MATMUL_PACKED_PTQ1_STREAMK")
        if mode not in ("0", "2"):
            for req_mode in ("2", "0"):
                env = os.environ.copy()
                env["ORT_MATMUL_PACKED_PTQ1_STREAMK"] = req_mode
                env["ORT_MATMUL_PACKED_PTQ1_STREAMK_LOG"] = "1"
                proc = subprocess.run(
                    [sys.executable, __file__, "TestPtq1AndFastWalshHadamard.test_ptq1_matmul_packed_cuda_stream_k"],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                if _cuda_bf16_supported():
                    if req_mode == "2":
                        self.assertIn("PTQ1_MMQ_DISPATCH stream_k=1", proc.stderr)
                    else:
                        self.assertIn("PTQ1_MMQ_DISPATCH stream_k=0", proc.stderr)
                        self.assertNotIn("PTQ1_MMQ_DISPATCH stream_k=1", proc.stderr)
            return
        rng = np.random.default_rng(20261137)
        # Uneven K-block ranges split tiles across CTAs (slot 0/1 partials and fix-up), plus partial M/N edge tiles.
        for k, n, ms in ((2560, 1000, (9, 130, 300)), (384, 2048, (17, 200))):
            raw = _make_synthetic_gguf_rows(rng, n, k, 143, 128, 28, quant_scale=2**-6)
            ref_w = _dequantize_ptq1_0_ref(raw, k)
            dtypes = [TensorProto.FLOAT16]
            if _cuda_bf16_supported():
                dtypes.append(TensorProto.BFLOAT16)
            for dtype in dtypes:
                session = _session(_matmul_model(k, n, raw.shape[1], 143, dtype), "CUDAExecutionProvider")
                w_typed = _round_to_dtype(ref_w, dtype)
                for m in ms:
                    with self.subTest(mode=mode, k=k, n=n, dtype=dtype, m=m):
                        a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, dtype)
                        feed = {"A_f32": a, "B": raw}
                        got = session.run(None, feed)[0]
                        np.testing.assert_array_equal(session.run(None, feed)[0], got)
                        ref = _round_to_dtype(a @ w_typed.T, dtype)
                        atol = 3e-2 if dtype == TensorProto.BFLOAT16 else 8e-3
                        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=atol)

    def test_ptq1_matmul_packed_cuda_propagates_non_finite_activations(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        rng = np.random.default_rng(20261134)
        k, n = 256, 48
        raw = _make_synthetic_gguf_rows(rng, n, k, 143, 128, 28, quant_scale=2**-5)
        session = _session(_matmul_model(k, n, raw.shape[1], 143, TensorProto.FLOAT16), "CUDAExecutionProvider")
        for m in (1, 4, 16):
            for bad in (np.nan, np.inf):
                with self.subTest(m=m, bad=bad):
                    a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.25, TensorProto.FLOAT16)
                    a[0, 37] = bad
                    got = session.run(None, {"A_f32": a, "B": raw})[0]
                    self.assertFalse(np.any(np.isfinite(got[0])))
                    self.assertTrue(np.all(np.isfinite(got[1:])))

    def test_ptq1_matmul_packed_cuda_tiny_bf16_activations_and_long_hadamard(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers() or not _cuda_bf16_supported():
            self.skipTest("Requires CUDAExecutionProvider with BF16 support")
        rng = np.random.default_rng(20261138)
        k, n = 1024, 64
        raw = _make_synthetic_gguf_rows(rng, n, k, 143, 128, 28, quant_scale=2**-2)
        ref_w = _round_to_dtype(_dequantize_ptq1_0_ref(raw, k), TensorProto.BFLOAT16)
        sess_plain = _session(_matmul_model(k, n, raw.shape[1], 143, TensorProto.BFLOAT16), "CUDAExecutionProvider")
        fused_model = _model(
            [
                helper.make_node("Cast", ["A_f32"], ["A"], to=int(TensorProto.BFLOAT16)),
                helper.make_node(
                    "MatMulPacked",
                    ["A", "B"],
                    ["Y_t"],
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    packed_type=143,
                    input_hadamard_block_size=1024,
                ),
                helper.make_node("Cast", ["Y_t"], ["Y"], to=int(TensorProto.FLOAT)),
            ],
            [
                helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
        )
        sess_fused = _session(fused_model, "CUDAExecutionProvider")
        for m in (2, 16):
            a = np.zeros((m, k), dtype=np.float32)
            a[0, 0] = np.ldexp(1.0, -122)
            a[1, 33] = -np.ldexp(1.0, -122)
            got_plain = sess_plain.run(None, {"A_f32": a, "B": raw})[0]
            ref_plain = _round_to_dtype(a @ ref_w.T, TensorProto.BFLOAT16)
            self.assertTrue(np.all(np.isfinite(got_plain)))
            np.testing.assert_allclose(got_plain, ref_plain, rtol=2e-2, atol=1e-34)
            got_fused = sess_fused.run(None, {"A_f32": a, "B": raw})[0]
            self.assertTrue(np.all(np.isfinite(got_fused)))
        # M=65536 exceeds grid.y=65535 for QuantizePtq1MmqFwhtKernel and must fall back cleanly to scratch Hadamard.
        a_long = np.zeros((65536, k), dtype=np.float32)
        a_long[0, 0] = 0.25
        a_long[-1, -1] = -0.25
        got_long = sess_fused.run(None, {"A_f32": a_long, "B": raw})[0]
        self.assertEqual(got_long.shape, (65536, n))
        self.assertTrue(np.all(np.isfinite(got_long)))

    def test_q4_0_matmul_packed_cuda_tensor_core_gemv(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        rng = np.random.default_rng(20261135)
        dtypes = [TensorProto.FLOAT16]
        if _cuda_bf16_supported():
            dtypes.append(TensorProto.BFLOAT16)
        # N >= 256 and K >= 256 select the Q4_0 tensor-core GEMV; N = 300 leaves a partial 16-row tile.
        # N = 8200 with K = 512 selects the 8-warp variant; K % 1024 == 0 selects the shared-memory staged variants.
        for k, n in ((256, 300), (512, 8200), (2048, 300), (3072, 8200)):
            raw = _make_synthetic_gguf_rows(rng, n, k, 2, 32, 18, quant_scale=2**-6)
            weights = _dequantize_weights(raw, k, 2)
            for dtype in dtypes:
                session = _session(_matmul_model(k, n, raw.shape[1], 2, dtype), "CUDAExecutionProvider")
                target = _round_to_dtype(weights, dtype)
                for m in (1, 3, 8):
                    with self.subTest(k=k, n=n, dtype=dtype, m=m):
                        a = _round_to_dtype(rng.standard_normal((m, k), dtype=np.float32) * 0.2, dtype)
                        got = session.run(None, {"A_f32": a, "B": raw})[0]
                        ref = _round_to_dtype(a @ target.T, dtype)
                        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2)

    def test_matmul_packed_input_hadamard_matches_separate_node(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        rng = np.random.default_rng(20261136)
        k = 2048
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(k,))
        dtypes = [TensorProto.FLOAT16]
        if _cuda_bf16_supported():
            dtypes.append(TensorProto.BFLOAT16)
        # PTQ1_0 fuses a 1024-block transform into its activation quantizer (decode and prefill); other block sizes and
        # Q4_0 / F16 weights apply it into scratch first.
        cases = ((143, 128, 28, 200, 1024), (143, 128, 28, 200, 128), (2, 32, 18, 300, 1024), (1, 1, 2, 48, 1024))
        for gtype, bel, bbytes, n, block in cases:
            raw = _make_synthetic_gguf_rows(rng, n, k, gtype, bel, bbytes, quant_scale=2**-6)
            for dtype in dtypes:
                for use_signs in (True, False):
                    graph_inputs = [
                        helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, ["M", k]),
                        helper.make_tensor_value_info("B", TensorProto.UINT8, [n, raw.shape[1]]),
                    ]
                    if use_signs:
                        graph_inputs.append(helper.make_tensor_value_info("S", TensorProto.FLOAT, [k]))
                    output = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])]
                    fwht_inputs = ["A", "S"] if use_signs else ["A"]
                    separate = _model(
                        [
                            helper.make_node("Cast", ["A_f32"], ["A"], to=int(dtype)),
                            helper.make_node(
                                "FastWalshHadamard", fwht_inputs, ["H"], domain="com.microsoft", block_size=block
                            ),
                            helper.make_node(
                                "MatMulPacked", ["H", "B"], ["Y_t"], domain="com.microsoft", K=k, N=n, packed_type=gtype
                            ),
                            helper.make_node("Cast", ["Y_t"], ["Y"], to=int(TensorProto.FLOAT)),
                        ],
                        graph_inputs,
                        output,
                    )
                    fused_inputs = ["A", "B"] + ([""] * 3 + ["S"] if use_signs else [])
                    fused = _model(
                        [
                            helper.make_node("Cast", ["A_f32"], ["A"], to=int(dtype)),
                            helper.make_node(
                                "MatMulPacked",
                                fused_inputs,
                                ["Y_t"],
                                domain="com.microsoft",
                                K=k,
                                N=n,
                                packed_type=gtype,
                                input_hadamard_block_size=block,
                            ),
                            helper.make_node("Cast", ["Y_t"], ["Y"], to=int(TensorProto.FLOAT)),
                        ],
                        graph_inputs,
                        output,
                    )
                    sess_separate = _session(separate, "CUDAExecutionProvider")
                    sess_fused = _session(fused, "CUDAExecutionProvider")
                    for m in (1, 3, 8, 9, 130):
                        with self.subTest(gtype=gtype, block=block, dtype=dtype, signs=use_signs, m=m):
                            a = rng.standard_normal((m, k), dtype=np.float32) * 0.25
                            feed = {"A_f32": a, "B": raw}
                            if use_signs:
                                feed["S"] = signs
                            np.testing.assert_array_equal(
                                sess_fused.run(None, feed)[0], sess_separate.run(None, feed)[0]
                            )

    def test_ptq1_rejected_by_moe_packed(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        dtype = TensorProto.BFLOAT16 if _cuda_bf16_supported() else TensorProto.FLOAT16
        k, inter, experts = 128, 128, 4
        rb = (k // 128) * 28
        model = _model(
            [
                helper.make_node(
                    "MoEPacked",
                    ["X", "R", "G", "U", "D"],
                    ["Y"],
                    domain="com.microsoft",
                    k=2,
                    activation_type="swiglu",
                    gate_type=143,
                    up_type=143,
                    down_type=143,
                )
            ],
            [
                helper.make_tensor_value_info("X", dtype, [2, k]),
                helper.make_tensor_value_info("R", TensorProto.FLOAT, [2, experts]),
                helper.make_tensor_value_info("G", TensorProto.UINT8, [experts, inter, rb]),
                helper.make_tensor_value_info("U", TensorProto.UINT8, [experts, inter, rb]),
                helper.make_tensor_value_info("D", TensorProto.UINT8, [experts, k, rb]),
            ],
            [helper.make_tensor_value_info("Y", dtype, [2, k])],
        )
        with self.assertRaisesRegex(Exception, "unsupported|gate_type"):
            _session(model, "CUDAExecutionProvider")

    def test_fast_walsh_hadamard_cpu_and_cuda(self):
        rng = np.random.default_rng(20261132)
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")

        for block_size, k in ((16, 64), (128, 384), (1024, 5120), (4096, 4096)):
            x = (rng.standard_normal((2, 3, k)) * 0.5).astype(np.float32)
            pre = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(k,))
            post = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(k,))
            for use_pre, use_post in ((True, False), (False, True), (True, True), (False, False)):
                for dtype in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    x_typed = x if dtype == TensorProto.FLOAT else _round_to_dtype(x, dtype)
                    ref = _sylvester_hadamard_ref(
                        x_typed, block_size, pre if use_pre else None, post if use_post else None
                    )
                    if dtype != TensorProto.FLOAT:
                        ref = _round_to_dtype(ref, dtype)
                    op_inputs = ["X_typed"]
                    if use_pre or use_post:
                        op_inputs.append("PRE" if use_pre else "")
                    if use_post:
                        op_inputs.append("POST")
                    nodes = [
                        helper.make_node("Cast", ["X"], ["X_typed"], to=int(dtype)),
                        helper.make_node(
                            "FastWalshHadamard",
                            op_inputs,
                            ["Y_typed"],
                            domain="com.microsoft",
                            block_size=block_size,
                        ),
                        helper.make_node("Cast", ["Y_typed"], ["Y"], to=int(TensorProto.FLOAT)),
                    ]
                    graph_inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["B", "S", k])]
                    if use_pre:
                        graph_inputs.append(helper.make_tensor_value_info("PRE", TensorProto.FLOAT, [k]))
                    if use_post:
                        graph_inputs.append(helper.make_tensor_value_info("POST", TensorProto.FLOAT, [k]))
                    model = _model(
                        nodes,
                        graph_inputs,
                        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["B", "S", k])],
                    )
                    feed = {"X": x_typed}
                    if use_pre:
                        feed["PRE"] = pre
                    if use_post:
                        feed["POST"] = post
                    for provider in providers:
                        if (
                            provider == "CUDAExecutionProvider"
                            and dtype == TensorProto.BFLOAT16
                            and not _cuda_bf16_supported()
                        ):
                            continue
                        sess = _session(model, provider)
                        got = sess.run(None, feed)[0]
                        atol = 1e-5 if dtype == TensorProto.FLOAT else (2e-2 if dtype == TensorProto.BFLOAT16 else 2e-3)
                        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=atol)
                    # Only test all dtypes/modes thoroughly on block_size=1024; sample float16/float32 on others for speed.
                    if block_size != 1024 and dtype == TensorProto.FLOAT16:
                        break


@unittest.skipIf("CUDAExecutionProvider" not in ort.get_available_providers(), "CUDAExecutionProvider is required")
class TestMamba2VerifyBatched(unittest.TestCase):
    def test_mamba2_verify_batched_continuous_batching_parity(self):
        self._mamba2_verify_batched_parity(
            8,
            (
                ([8, 8, 8], [2, 0, 4], [3, 7, 1]),
                ([8, 53, 5], [4, 1, 2], [6, 0, 2]),
            ),
        )

    def test_mamba2_verify_batched_single_slot_parity(self):
        self._mamba2_verify_batched_parity(
            1,
            tuple((rows, [2, 0], [0, 0]) for rows in ([1, 5], [1, 2], [2, 0], [0, 2], [1, 1])),
        )

    def test_mamba2_verify_batched_prefill_invalid_selector_parity(self):
        # 25 rows exceed the 8 * batch_size decode cutoff without changing the prefix-sum contract.
        self._mamba2_verify_batched_parity(8, (([8, 8, 9], [1, -1, 3], [2, 0, 9]),))

    def _mamba2_verify_batched_parity(self, slots, cases):
        if not _cuda_bf16_supported():
            self.skipTest("Requires CUDA SM80+")
        rng = np.random.default_rng(2036)
        heads, groups, num_banks = 4, 2, 5
        di = heads * 64
        channels = di + 2 * groups * 128
        stride = di + channels + heads
        single_sess = _session(
            _mamba2_verify_model(heads, groups, slots, include_readout=True), "CUDAExecutionProvider"
        )
        batched_sess = _session(_mamba2_verify_batched_model(heads, groups, slots), "CUDAExecutionProvider")

        cw = rng.standard_normal((channels, 4), dtype=np.float32) * 0.2
        cb = rng.standard_normal((channels,), dtype=np.float32) * 0.1
        dt_b = rng.standard_normal((heads,), dtype=np.float32) * 0.1
        a_neg = -np.abs(rng.uniform(0.05, 0.5, size=(heads,)).astype(np.float32))
        d_skip = rng.uniform(0.1, 0.5, size=(heads,)).astype(np.float32)
        norm_w = rng.uniform(0.5, 1.5, size=(di,)).astype(np.float32)

        for seq_rows, active_slots, sel_rows in cases:
            with self.subTest(slots=slots, seq_rows=seq_rows):
                cu = np.array([0, *np.cumsum(seq_rows)], dtype=np.int32)
                total_rows = int(cu[-1])
                proj = rng.standard_normal((total_rows, stride), dtype=np.float32) * 0.25
                conv_banks = _round_to_dtype(
                    rng.standard_normal((num_banks, slots, channels, 3), dtype=np.float32) * 0.1,
                    TensorProto.BFLOAT16,
                )
                ssm_banks = rng.standard_normal((num_banks, slots, heads, 128, 64), dtype=np.float32) * 0.05

                y_b, conv_b, ssm_b, xbc_b, readout_b = batched_sess.run(
                    None,
                    {
                        "proj_f": proj,
                        "conv_in_f": conv_banks,
                        "ssm_in": ssm_banks,
                        "cw_f": cw,
                        "cb_f": cb,
                        "dt_bias": dt_b,
                        "A_neg": a_neg,
                        "D": d_skip,
                        "norm_w": norm_w,
                        "state_row": np.array(sel_rows, dtype=np.int32),
                        "cu_seqlens": cu,
                        "state_slots": np.array(active_slots, dtype=np.int32),
                    },
                )

                ref_conv = conv_banks.copy()
                ref_ssm = ssm_banks.copy()
                ref_y = []
                ref_readout = []
                for idx, (slot, sel) in enumerate(zip(active_slots, sel_rows, strict=True)):
                    if seq_rows[idx] == 0:
                        continue
                    seq = slice(cu[idx], cu[idx + 1])
                    valid_bank = 0 <= slot < num_banks
                    if not valid_bank or not 0 <= sel < slots:
                        self.assertTrue(np.isnan(xbc_b[seq]).all())
                    if not valid_bank:
                        rejected = np.full((seq_rows[idx], di), np.nan, dtype=np.float32)
                        ref_y.append(rejected)
                        ref_readout.append(rejected)
                        continue
                    yi, ci, si, ri = single_sess.run(
                        None,
                        {
                            "proj_f": proj[seq],
                            "conv_in_f": conv_banks[slot],
                            "ssm_in": ssm_banks[slot],
                            "cw_f": cw,
                            "cb_f": cb,
                            "dt_bias": dt_b,
                            "A_neg": a_neg,
                            "D": d_skip,
                            "norm_w": norm_w,
                            "state_row": np.array([sel], dtype=np.int32),
                        },
                    )
                    ref_y.append(yi)
                    ref_readout.append(ri)
                    ref_conv[slot] = ci
                    ref_ssm[slot] = si

                np.testing.assert_array_equal(y_b, np.concatenate(ref_y, axis=0))
                np.testing.assert_array_equal(conv_b, ref_conv)
                np.testing.assert_array_equal(ssm_b, ref_ssm)
                np.testing.assert_array_equal(readout_b, np.concatenate(ref_readout, axis=0))


if __name__ == "__main__":
    unittest.main()
