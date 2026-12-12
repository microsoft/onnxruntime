# --------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
# Copyright 2020 The HuggingFace Inc. team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# -------------------------------------------------------------------------
import functools
import gc
import math
import os
import platform
import random
import re
import sys
import threading
import typing
import unittest
from copy import deepcopy
from dataclasses import dataclass
from unittest import mock

import numpy
import torch
from cuda_plugin_ep_helper import get_cuda_provider_name, resolve_cuda_plugin_ep
from einops import rearrange, repeat
from env_var_helper import scoped_env_var

# --- ONNX and Torch/Numpy Dtype Mappings ---
from gqa_test_helper import (
    ONNX_TENSOR_TYPE_MAP,
    TORCH_DTYPE_MAP,
    compute_scale,
    dequantize_tensor,
    quantize_tensor_with_scale,
)
from onnx import TensorProto, helper
from packaging import version
from parameterized import parameterized

from onnxruntime import InferenceSession, OrtValue, SessionOptions, get_available_providers, get_build_info
from onnxruntime import __version__ as ort_version

# Set seed for reproducibility
torch.manual_seed(0)
random.seed(69)

try:
    from rotary_flash import apply_rotary_emb
except ImportError:
    apply_rotary_emb = None

# Reduces number of tests to run for faster pipeline checks
pipeline_mode = os.getenv("PIPELINE_MODE", "1") == "1"

# Number of values per parameter (compared to pipeline mode)
param_count = int(os.getenv("PARAM_COUNT", "3")) if not pipeline_mode else 2

# When quick build is used, flash attention only supports head_size=128
quick_build = ", quick-build=" in get_build_info()

has_int4_kv_cache = ", int4-kv-cache=" in get_build_info()

has_fp8_kv_cache = ", fp8-kv-cache=" in get_build_info()

# Enable debug print if tensor or node dumping is enabled in build.
enable_debug_print = ("dump-tensor" in get_build_info()) or ("dump-node" in get_build_info())

enable_deterministic_check = True
# #################################################################################################
#  Configuration and Helper Classes
# #################################################################################################


class TestBorrowedKVCache(unittest.TestCase):
    @parameterized.expand(
        [
            (provider, device, dtype, tensor_type, head_size, query_length, with_past)
            for provider, device, dtype, tensor_type in (
                ("CPUExecutionProvider", "cpu", numpy.float32, TensorProto.FLOAT),
                ("CUDAExecutionProvider", "cuda", numpy.float16, TensorProto.FLOAT16),
            )
            for head_size in (64, 512)
            for query_length, with_past in ((1, True), (7, False), (7, True))
        ]
    )
    def test_cache_inputs_remain_unchanged(
        self, provider, device, dtype, tensor_type, head_size, query_length, with_past
    ):
        """Omitted present outputs must preserve borrowed caches across repeated runs."""
        if provider not in get_available_providers():
            self.skipTest(f"{provider} unavailable")
        self.check_borrowed_cache(provider, device, dtype, tensor_type, head_size, query_length, with_past)

    @parameterized.expand([(head_size, query_length) for head_size in (16, 64) for query_length in (1, 7)])
    def test_cpu_fp16_generic_reference(self, head_size, query_length):
        """Check generic CPU FP16 attention with padded caches and multiple KV heads."""
        self.check_borrowed_cache(
            "CPUExecutionProvider", "cpu", numpy.float16, TensorProto.FLOAT16, head_size, query_length, True
        )

    @parameterized.expand(
        [
            (head_size, query_length, window)
            for head_size in (64, 128, 256)
            for query_length in (1, 7)
            for window in (1, 16, 32)
        ]
    )
    def test_unfused_sliding_window_reference(self, head_size, query_length, window):
        """Force unfused CUDA attention and verify that the window includes the current token."""
        if "CUDAExecutionProvider" not in get_available_providers():
            self.skipTest("CUDAExecutionProvider unavailable")
        with (
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "1"),
            scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", "1"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
        ):
            kernel = get_sdpa_kernel_from_debug_info(
                lambda: self.check_borrowed_cache(
                    "CUDAExecutionProvider",
                    "cuda",
                    numpy.float16,
                    TensorProto.FLOAT16,
                    head_size,
                    query_length,
                    True,
                    window,
                )
            )
            self.assertEqual(kernel, "MATH")

    @parameterized.expand(
        [
            (kernel, query_length, valid_length, capacity, window)
            for kernel in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH")
            for query_length, valid_length, capacity in ((8, 3, 9), (128, 64, 64))
            for window in (-1, 2)
        ]
    )
    def test_query_longer_than_borrowed_kv(self, kernel, query_length, valid_length, capacity, window):
        if "CUDAExecutionProvider" not in get_available_providers():
            self.skipTest("CUDAExecutionProvider unavailable")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("Forced Flash/MEA regression requires SM80 or later")
        if not has_sdpa_kernel(kernel):
            self.skipTest(f"{kernel} is not built into this CUDA execution provider")
        kernels, actual = run_query_longer_than_borrowed_kv(kernel, query_length, valid_length, capacity, window)
        self.assertEqual(set(kernels), {kernel})
        expected = numpy.zeros(actual.shape, dtype=numpy.float16)
        for row in range(query_length - valid_length, query_length):
            end = valid_length - query_length + row + 1
            start = max(0, end - window) if window > 0 else 0
            expected[:, row] = numpy.arange(start + 1, end + 1).mean()
        # MEA's legacy fully masked prefix is unspecified; compare every row that has causal keys.
        first_row = query_length - valid_length if kernel == "EFFICIENT_ATTENTION" else 0
        numpy.testing.assert_allclose(actual[:, first_row:], expected[:, first_row:], rtol=2e-3, atol=2e-3)

    def check_borrowed_cache(
        self, provider, device, dtype, tensor_type, head_size, query_length, with_past, local_window_size=16
    ):
        random = numpy.random.default_rng(42)
        batch_size = 1 if query_length > 1 and with_past else 2
        shapes = {
            "query": [batch_size, query_length, 8 * head_size],
            "key": [batch_size, 0, 2 * head_size],
            "value": [batch_size, 0, 2 * head_size],
            "past_key": [batch_size, 2, 64, head_size],
            "past_value": [batch_size, 2, 64, head_size],
        }
        feeds = {name: random.uniform(-1, 1, shape).astype(dtype) for name, shape in shapes.items()}
        lengths = [32, 28] if query_length == 1 else ([38] if with_past else [6, 4])
        feeds["seqlens_k"] = numpy.asarray(lengths, dtype=numpy.int32)
        feeds["total_sequence_length"] = numpy.asarray([max(lengths) + 1], dtype=numpy.int32)
        inputs = [helper.make_tensor_value_info(name, tensor_type, shape) for name, shape in shapes.items()]
        inputs += [helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [batch_size])]
        inputs += [helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, [1])]
        options = SessionOptions()
        options.intra_op_num_threads = 12
        if device == "cuda":
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")

        def make_session(omit_outputs):
            outputs = [helper.make_tensor_value_info("output", tensor_type, shapes["query"])]
            if not omit_outputs:
                outputs += [
                    helper.make_tensor_value_info("present_key", tensor_type, shapes["past_key"]),
                    helper.make_tensor_value_info("present_value", tensor_type, shapes["past_value"]),
                ]
            node = helper.make_node(
                "GroupQueryAttention",
                list(feeds),
                [output.name for output in outputs],
                domain="com.microsoft",
                num_heads=8,
                kv_num_heads=2,
                local_window_size=local_window_size,
            )
            model = helper.make_model(
                helper.make_graph([node], "borrowed-cache", inputs, outputs),
                opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                ir_version=10,
            )
            return InferenceSession(model.SerializeToString(), options, providers=[provider])

        expected_session = make_session(False)
        borrowed_session = make_session(True)
        caches = {name: OrtValue.ortvalue_from_numpy(feeds[name], device, 0) for name in ("past_key", "past_value")}
        originals = {name: feeds[name].copy() for name in caches}
        for _ in range(2):
            expected = expected_session.run(["output"], feeds)[0]
            binding = borrowed_session.io_binding()
            for name, values in feeds.items():
                if name in caches:
                    binding.bind_ortvalue_input(name, caches[name])
                else:
                    binding.bind_cpu_input(name, values)
            binding.bind_output("output", device)
            borrowed_session.run_with_iobinding(binding)
            actual = binding.copy_outputs_to_cpu()[0]
            self.assertTrue(numpy.isfinite(actual).all())
            tolerance = 2e-3 if dtype == numpy.float16 else 2e-5
            numpy.testing.assert_allclose(actual, expected, rtol=tolerance, atol=2e-5)
            if with_past:
                reference = numpy.empty((batch_size, query_length, 8, head_size), dtype=numpy.float64)
                queries = feeds["query"].reshape(reference.shape).astype(numpy.float64)
                for batch_index, last_position in enumerate(feeds["seqlens_k"]):
                    for query_index in range(query_length):
                        end = int(last_position) + 2 - query_length + query_index
                        start = max(0, end - local_window_size)
                        for head_index in range(8):
                            keys = originals["past_key"][batch_index, head_index // 4, start:end].astype(numpy.float64)
                            values = originals["past_value"][batch_index, head_index // 4, start:end].astype(
                                numpy.float64
                            )
                            scores = keys @ queries[batch_index, query_index, head_index] / math.sqrt(head_size)
                            weights = numpy.exp(scores - scores.max())
                            reference[batch_index, query_index, head_index] = (weights / weights.sum()) @ values
                numpy.testing.assert_allclose(
                    actual,
                    reference.reshape(actual.shape),
                    rtol=tolerance,
                    atol=tolerance,
                )
                feeds["seqlens_k"] -= 3
                feeds["total_sequence_length"] -= 3
            for name, cache in caches.items():
                numpy.testing.assert_array_equal(cache.numpy(), originals[name])
            feeds["query"] = random.uniform(-1, 1, shapes["query"]).astype(dtype)


class TestQuerySeqlensQuantizedCache(unittest.TestCase):
    def run_chunk(
        self,
        past,
        padded,
        valid,
        packed,
        shares=((False, False), (False, True), (True, False), (True, True)),
        windowed=False,
        total_sequence_length=16,
        absolute_past=None,
    ):
        """Runs one INT8 PER_TENSOR chunk on a 16-row cache, once for each way of sharing past and present.

        valid is the query_seqlens value. None omits the input. Unit scales and
        V = 0.4 tell the two attention inputs apart: reading the quantized cache gives 0 for the new rows and
        reading the float K/V gives 0.4. Returns (share_key, share_value, kernels, feeds, output, present)
        for every entry of shares. past counts resident rows; absolute_past can override the absolute
        past length for a windowed cache.
        """
        if "CUDAExecutionProvider" not in get_available_providers() or not has_quantized_kv_cache():
            self.skipTest("CUDA quantized KV cache is unavailable")
        if not has_sdpa_kernel("FLASH_ATTENTION"):
            self.skipTest("Quantized FlashAttention is not built into this CUDA execution provider")
        capacity, head_size = 16, 128
        cache_shape = [1, 1, capacity, head_size]
        query = numpy.zeros((1, padded, 2 * head_size), dtype=numpy.float16)
        key = numpy.zeros((1, padded, head_size), dtype=numpy.float16)
        value = numpy.full_like(key, 0.4)
        feeds = {"query": numpy.concatenate((query, key, value), axis=2) if packed else query}
        if not packed:
            feeds.update(key=key, value=value)
        feeds.update(
            past_key=numpy.zeros(cache_shape, dtype=numpy.int8),
            past_value=numpy.zeros(cache_shape, dtype=numpy.int8),
            seqlens_k=numpy.asarray(
                [(past if absolute_past is None else absolute_past) + (padded if valid is None else valid) - 1],
                dtype=numpy.int32,
            ),
            total_sequence_length=numpy.asarray([total_sequence_length], dtype=numpy.int32),
            k_scale=numpy.ones(1, dtype=numpy.float32),
            v_scale=numpy.ones(1, dtype=numpy.float32),
        )
        if valid is not None:
            feeds["query_seqlens"] = numpy.asarray([valid], dtype=numpy.int32)
        for token in range(past):
            feeds["past_value"][:, :, token] = 2 * token + 1
        names = [
            "query",
            "" if packed else "key",
            "" if packed else "value",
            "past_key",
            "past_value",
            "seqlens_k",
            "total_sequence_length",
            "",
            "",
            "",
            "",
            "",
            "k_scale",
            "v_scale",
            "",
            "",
            "query_seqlens" if valid is not None else "",
        ]
        inputs = [
            helper.make_tensor_value_info(name, helper.np_dtype_to_tensor_dtype(array.dtype), array.shape)
            for name, array in feeds.items()
        ]
        outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT16, query.shape)]
        outputs += [
            helper.make_tensor_value_info(name, TensorProto.INT8, cache_shape)
            for name in ("present_key", "present_value")
        ]
        node = helper.make_node(
            "GroupQueryAttention",
            names,
            [out.name for out in outputs],
            domain="com.microsoft",
            num_heads=2,
            kv_num_heads=1,
            causal=1,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_TENSOR",
            kv_cache_bit_width=8,
            sliding_window_cache=int(windowed),
            local_window_size=capacity if windowed else -1,
        )
        model = helper.make_model(
            helper.make_graph([node], "quantized-query-seqlens", inputs, outputs),
            opset_imports=[helper.make_opsetid("com.microsoft", 1)],
            ir_version=10,
        )
        options = SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        results = []
        with (
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"),
        ):
            session = InferenceSession(model.SerializeToString(), options, providers=["CUDAExecutionProvider"])
            for share_key, share_value in shares:
                binding = session.io_binding()
                values = {
                    name: OrtValue.ortvalue_from_numpy(array, "cuda" if name != "total_sequence_length" else "cpu", 0)
                    for name, array in feeds.items()
                }
                for name, ort_value in values.items():
                    binding.bind_ortvalue_input(name, ort_value)
                present = []
                for name, share in (("key", share_key), ("value", share_value)):
                    dest = (
                        values[f"past_{name}"]
                        if share
                        else OrtValue.ortvalue_from_numpy(numpy.full(cache_shape, -37, dtype=numpy.int8), "cuda", 0)
                    )
                    present.append(dest)
                    binding.bind_ortvalue_output(f"present_{name}", dest)
                binding.bind_output("output", "cuda")
                kernels = get_sdpa_kernel_from_debug_info(
                    lambda binding=binding: session.run_with_iobinding(binding), all_kernels=True
                )
                output = binding.copy_outputs_to_cpu()[-1]
                results.append((share_key, share_value, kernels, feeds, output, present))
        return results

    @parameterized.expand([(past, padded, packed) for past in (0, 3) for padded in (2, 8) for packed in (False, True)])
    def test_first_chunk_and_separate_present(self, past, padded, packed):
        valid = 2
        for share_key, share_value, kernels, feeds, actual, present in self.run_chunk(past, padded, valid, packed):
            with self.subTest(share_key=share_key, share_value=share_value):
                self.assertEqual(set(kernels), {"FLASH_ATTENTION"})
                if past == 0:
                    numpy.testing.assert_allclose(actual[:, :valid], numpy.float16(0.4), rtol=1e-3, atol=1e-3)
                else:
                    for row in range(valid):
                        numpy.testing.assert_allclose(
                            actual[:, row], past * past / (past + row + 1), rtol=1e-3, atol=1e-3
                        )
                for name, dest in zip(("key", "value"), present, strict=True):
                    expected = feeds[f"past_{name}"].copy()
                    expected[:, :, past : past + valid] = 0
                    numpy.testing.assert_array_equal(dest.numpy()[:, :, : past + valid], expected[:, :, : past + valid])

    @parameterized.expand(
        [
            (padded, packed, windowed, bound)
            for padded in (2, 8)
            for packed in (False, True)
            for windowed, bound in ((False, 16), (True, 16), (True, 1))
        ]
    )
    def test_single_valid_row_matches_single_token_step(self, padded, packed, windowed, bound):
        # Match both legacy singleton classifications: a tight bound is a first prompt, a capacity
        # bound is quantized decode. Windowed caches permit the tight bound even when S > T.
        ((_, _, single_kernels, _, single, _),) = self.run_chunk(
            0,
            1,
            None,
            packed,
            shares=((True, True),) if windowed else ((False, False),),
            windowed=windowed,
            total_sequence_length=bound,
        )
        self.assertEqual(set(single_kernels), {"FLASH_ATTENTION"})
        numpy.testing.assert_allclose(single, numpy.float16(0.4) if bound == 1 else 0, atol=1e-3)
        for share_key, share_value, kernels, _, actual, present in self.run_chunk(
            0,
            padded,
            1,
            packed,
            shares=((True, True),) if windowed else ((False, False), (False, True), (True, False), (True, True)),
            windowed=windowed,
            total_sequence_length=bound,
        ):
            with self.subTest(share_key=share_key, share_value=share_value):
                self.assertEqual(set(kernels), {"FLASH_ATTENTION"})
                numpy.testing.assert_array_equal(actual[:, :1], single)
                for dest in present:
                    numpy.testing.assert_array_equal(dest.numpy()[:, :, :1], 0)

    def test_windowed_int_max_absolute_length(self):
        # Absolute P + S exceeds INT_MAX, but all cache-relative geometry fits in the 16-row window.
        maximum_length = numpy.iinfo(numpy.int32).max
        ((_, _, kernels, feeds, actual, present),) = self.run_chunk(
            16,
            8,
            1,
            False,
            shares=((True, True),),
            windowed=True,
            total_sequence_length=maximum_length,
            absolute_past=maximum_length - 1,
        )
        self.assertEqual(set(kernels), {"FLASH_ATTENTION"})
        expected_value = feeds["past_value"][0, 0, 1:, 0].astype(numpy.float32).sum() / 16
        numpy.testing.assert_allclose(actual[:, :1], expected_value, rtol=1e-3, atol=1e-3)
        for name, dest in zip(("key", "value"), present, strict=True):
            expected = numpy.zeros_like(feeds[f"past_{name}"])
            expected[:, :, :-1] = feeds[f"past_{name}"][:, :, 1:]
            numpy.testing.assert_array_equal(dest.numpy(), expected)

    @parameterized.expand([(padded, packed) for padded in (2, 8) for packed in (False, True)])
    def test_omitted_query_seqlens_keeps_quantized_read(self, padded, packed):
        # Without query_seqlens, a first chunk whose total_sequence_length is the cache capacity is a
        # subsequent chunk: it attends to the quantized cache, which the new input must not change.
        ((_, _, _, _, actual, _),) = self.run_chunk(0, padded, None, packed, shares=((False, False),))
        numpy.testing.assert_allclose(actual, 0, atol=1e-3)


def has_openvino_gpu():
    try:
        import openvino  # noqa: PLC0415
    except ImportError:
        return False
    return any(device.startswith("GPU") for device in openvino.Core().available_devices)


class TestOpenVINOQuerySeqlensCapability(unittest.TestCase):
    def test_query_seqlens_declined_during_partitioning(self):
        if "OpenVINOExecutionProvider" not in get_available_providers():
            self.skipTest("OpenVINOExecutionProvider unavailable")
        if not has_openvino_gpu():
            self.skipTest("OpenVINO Python runtime or GPU device unavailable")
        config = GQAConfig(
            batch_size=1,
            q_sequence_length=2,
            kv_sequence_length=2,
            num_heads=2,
            kv_num_heads=1,
            head_size=128,
            past_kv_sequence_length=0,
            buffer_sequence_length=16,
            kv_cache_type="fp16",
            share_buffer=True,
        )
        options = SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        providers = [("OpenVINOExecutionProvider", {"device_type": "GPU"})]
        # The otherwise identical unpadded node must be claimable, so rejection cannot pass vacuously.
        InferenceSession(
            create_group_query_attention_graph_prompt(config, TensorProto.FLOAT16), options, providers=providers
        )
        config.has_query_seqlens = True
        with self.assertRaisesRegex(Exception, "fallback to CPU EP has been explicitly disabled"):
            InferenceSession(
                create_group_query_attention_graph_prompt(config, TensorProto.FLOAT16), options, providers=providers
            )


class CaptureStdout:
    """Capture output written to OS file descriptor 1 (C++ stdout).

    Uses fd-level dup2 redirection rather than contextlib.redirect_stdout because the kernel
    debug info is emitted by the native ONNX Runtime library directly to fd 1, which Python's
    redirect_stdout (which only swaps sys.stdout) cannot intercept.
    """

    def __init__(self):
        self.fd = 1
        self.chunk_size = 1024
        self.output = b""

    def _capture(self):
        chunks = []
        while chunk := os.read(self._pipe_reader, self.chunk_size):
            chunks.append(chunk)
        self.output = b"".join(chunks)

    def __enter__(self):
        sys.stdout.flush()
        self._duped_fd = os.dup(self.fd)
        self._pipe_reader, pipe_writer = os.pipe()
        os.dup2(pipe_writer, self.fd)
        os.close(pipe_writer)
        self._capture_thread = threading.Thread(target=self._capture)
        self._capture_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.flush()
        os.dup2(self._duped_fd, self.fd)
        self._capture_thread.join()
        os.close(self._pipe_reader)
        os.close(self._duped_fd)


def get_sdpa_kernel_from_debug_info(run_func, all_kernels=False):
    captured_text = None
    with scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"):
        with CaptureStdout() as captured:
            run_func()
        captured_text = captured.output.decode(errors="replace")

    if captured_text is not None:
        if all_kernels:
            return re.findall(r"SdpaKernel=([A-Z_]+)", captured_text)
        match = re.search(r"SdpaKernel=(?P<kernel>[A-Z_]+)", captured_text)
        if match is not None:
            return match.group("kernel")

        print("Failed to get sdpa kernel from debug info:", captured_text)

    return None


def run_query_longer_than_borrowed_kv(kernel, query_length, valid_length, capacity, window):
    """Runs one borrowed-KV CUDA GQA call whose query is longer than the valid cache, forcing `kernel`.

    The cache holds valid_length tokens followed by poisoned rows that no kernel may read. Returns the
    SDPA kernels reported by the debug info and the output.
    """
    head_size = 128
    shapes = {
        "query": [1, query_length, 2 * head_size],
        "key": [1, 0, head_size],
        "value": [1, 0, head_size],
        "past_key": [1, 1, capacity, head_size],
        "past_value": [1, 1, capacity, head_size],
    }
    feeds = {name: numpy.zeros(shape, dtype=numpy.float16) for name, shape in shapes.items()}
    feeds["past_value"][:] = 50  # Poison cache capacity beyond the true key length.
    for token in range(valid_length):
        feeds["past_value"][:, :, token] = token + 1
    feeds["seqlens_k"] = numpy.asarray([valid_length - 1], dtype=numpy.int32)
    feeds["total_sequence_length"] = numpy.asarray([valid_length], dtype=numpy.int32)
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape) for name, shape in shapes.items()]
    inputs += [
        helper.make_tensor_value_info(name, TensorProto.INT32, [1]) for name in ("seqlens_k", "total_sequence_length")
    ]
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT16, shapes["query"])
    node = helper.make_node(
        "GroupQueryAttention",
        list(feeds),
        ["output"],
        domain="com.microsoft",
        num_heads=2,
        kv_num_heads=1,
        causal=1,
        local_window_size=window,
    )
    model = helper.make_model(
        helper.make_graph([node], "borrowed-negative-offset", inputs, [output]),
        opset_imports=[helper.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )
    options = SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    with (
        scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0" if kernel == "FLASH_ATTENTION" else "1"),
        scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", "1" if kernel == "MATH" else "0"),
        scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
        scoped_env_var("ORT_ENABLE_XQA", "0"),
        scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"),
    ):
        session = InferenceSession(model.SerializeToString(), options, providers=["CUDAExecutionProvider"])
        results = []
        kernels = get_sdpa_kernel_from_debug_info(
            lambda: results.append(session.run(None, feeds)[0]),
            all_kernels=True,
        )
    return kernels, results[0]


@functools.cache
def has_sdpa_kernel(kernel):
    """Whether CUDA GroupQueryAttention dispatches to `kernel` when it is the only fused kernel enabled.

    Flash attention and memory efficient attention are optional build features that are independent of the GPU,
    and a build without one falls back to the next kernel. Tests that assert an exact dispatch therefore have to
    check the build, which is done by forcing the kernel once on a small supported call.
    """
    if "CUDAExecutionProvider" not in get_available_providers() or not torch.cuda.is_available():
        return False
    if kernel == "MATH":
        return True
    if torch.cuda.get_device_capability()[0] < 8:
        return False
    kernels, _ = run_query_longer_than_borrowed_kv(kernel, 8, 8, 9, -1)
    return set(kernels) == {kernel}


class TestSDPAKernelAvailability(unittest.TestCase):
    @parameterized.expand(["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"])
    def test_unavailable_without_torch_cuda(self, kernel):
        with (
            mock.patch(f"{__name__}.get_available_providers", return_value=["CUDAExecutionProvider"]),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            self.assertFalse(has_sdpa_kernel.__wrapped__(kernel))

    def test_math_available_before_sm80(self):
        with (
            mock.patch(f"{__name__}.get_available_providers", return_value=["CUDAExecutionProvider"]),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
        ):
            self.assertTrue(has_sdpa_kernel.__wrapped__("MATH"))


@dataclass
class GQAConfig:
    batch_size: int
    q_sequence_length: int
    kv_sequence_length: int
    num_heads: int
    kv_num_heads: int
    head_size: int
    past_kv_sequence_length: int = 0
    buffer_sequence_length: int = 0
    # Test-specific parameters
    local_window_size: int = -1
    # Opt into the cache-relative (windowed) KV cache. Requires local_window_size > 0 and a
    # past/present shared buffer whose capacity C is at least local_window_size. There is no
    # requirement involving q_sequence_length: a multi-token step that would need more than C
    # entries runs against a longer staging buffer, so prefill of any length works at C == W.
    # Slack above local_window_size is worth allocating anyway: it lets the append point drift, so
    # the CPU kernel compacts once every C - W + 1 steps instead of on every step.
    sliding_window_cache: int = 0
    # Adds the optional query_seqlens input (input 16), the number of valid rows in a right-padded
    # query chunk. The step runners bind it; its value is not part of the config.
    has_query_seqlens: bool = False
    # Length of the cos/sin caches. 0 means "same as buffer_sequence_length". A windowed KV cache is
    # shorter than the sequence, so RoPE positions must be driven by a separately sized rotary cache.
    rope_cache_length: int = 0
    rotary: bool = False
    rotary_interleaved: bool = False
    packed: bool = False
    softcap: float = 0.0
    use_smooth_softmax: bool = False
    has_head_sink: bool = False
    # When True, head_sink is baked into the model as a constant initializer (instead of a runtime
    # input). This exercises the GroupQueryAttention::PrePack path that converts the constant
    # head_sink to a cached FP32 XQA buffer.
    head_sink_as_initializer: bool = False
    kv_cache_type: str = ""
    share_buffer: bool = True
    share_kv_scale: bool = False
    causal: bool = True

    has_position_ids: bool = False
    has_attention_bias: bool = False
    # attention_bias leading dims: dim 0 is batch_size (or 1 when broadcast), dim 1 is
    # 1 (broadcast over heads) or num_heads. Defaults keep the original [batch, 1, ...] shape.
    attention_bias_broadcast_dim_0: bool = False
    attention_bias_per_head: bool = False

    # Quantization parameters
    k_quant_type: str = "NONE"
    v_quant_type: str = "NONE"
    kv_cache_bit_width: int = 0

    # Fused per-head Q/K RMSNorm (QK-Norm) applied before RoPE. Weight shape (head_size,) shared across heads.
    has_qk_norm: bool = False
    qk_norm_epsilon: float = 1e-6


# #################################################################################################
#  Rotary Embedding Implementations (CPU and CUDA)
# #################################################################################################


# PyTorch implementation for CPU and fallback
class LlamaMSRotaryEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def rotate_tensor(self, x, cos, sin, pos, interleaved):
        rot_dim = 2 * cos.shape[3]
        x_rot = x[:, :, :, :rot_dim]

        if interleaved:
            x1 = x_rot[:, :, :, 0::2]
            x2 = x_rot[:, :, :, 1::2]
        else:
            half = x_rot.shape[-1] // 2
            x1 = x_rot[:, :, :, 0:half]
            x2 = x_rot[:, :, :, half : 2 * half]

        seq_len = x.shape[1]
        batch_size = x.shape[0]

        cos = cos.squeeze(0).squeeze(1)
        sin = sin.squeeze(0).squeeze(1)

        if seq_len == 1:
            pos_i = pos.long()
            cos_x = cos[pos_i].unsqueeze(1)
            sin_x = sin[pos_i].unsqueeze(1)
        else:
            cos_x_list = []
            sin_x_list = []
            for b in range(batch_size):
                pos_b = pos[b]
                cos_x_list.append(cos[pos_b : pos_b + seq_len])
                sin_x_list.append(sin[pos_b : pos_b + seq_len])
            cos_x = torch.stack(cos_x_list, dim=0)
            sin_x = torch.stack(sin_x_list, dim=0)

        cos_x = cos_x.unsqueeze(2)
        sin_x = sin_x.unsqueeze(2)

        real = cos_x * x1 - sin_x * x2
        imag = sin_x * x1 + cos_x * x2

        if interleaved:
            x_rot[:, :, :, 0::2] = real
            x_rot[:, :, :, 1::2] = imag
        else:
            x_rot = torch.cat((real, imag), dim=-1)

        return torch.cat((x_rot, x[:, :, :, rot_dim:]), dim=-1)

    def forward(self, x, cos, sin, pos, interleaved):
        return self.rotate_tensor(x, cos, sin, pos, interleaved)


# Triton-based implementation for CUDA
def rotary_embedding_cuda(*args, **kwargs):
    if apply_rotary_emb is None:
        raise ImportError("rotary_flash not found")
    return apply_rotary_emb(*args, **kwargs)


# Unified wrapper for rotary embeddings
def apply_rotary_embedding(x, cos, sin, pos, interleaved, device="cpu"):
    """Applies rotary embedding, using Triton for CUDA if available, otherwise fallback to PyTorch."""
    use_cuda_triton = device == "cuda" and platform.system() == "Linux"
    if use_cuda_triton:
        try:
            return rotary_embedding_cuda(x, cos, sin, seqlen_offsets=pos, interleaved=interleaved)
        except ImportError:
            print("WARNING: Triton-based rotary embedding not found. Falling back to PyTorch version.")

    # PyTorch implementation for CPU or as a fallback for CUDA
    rot = LlamaMSRotaryEmbedding().to(device)
    # Unsqueeze to match the expected shape in the PyTorch version
    cos_unsqueezed = cos.unsqueeze(0).unsqueeze(2)
    sin_unsqueezed = sin.unsqueeze(0).unsqueeze(2)
    return rot(x, cos_unsqueezed, sin_unsqueezed, pos, interleaved)


# #################################################################################################
#  ONNX Graph Creation
# #################################################################################################


def make_head_sink_initializer(head_sink, ort_type, num_heads):
    """Build a constant head_sink initializer (fp16/bf16) so GroupQueryAttention::PrePack runs.

    The 16-bit float bits are reinterpreted as uint16 and stored as raw bytes, which works for
    both float16 and bfloat16 without relying on numpy bfloat16 support.
    """
    raw = head_sink.detach().reshape(num_heads).cpu().contiguous().view(torch.uint16).numpy().tobytes()
    return helper.make_tensor(name="head_sink", data_type=ort_type, dims=[num_heads], vals=raw, raw=True)


def make_qk_norm_weights(head_size, device, torch_type, seed=7):
    """Generate deterministic per-head Q/K RMSNorm weights of shape (head_size,)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q_w = (1.0 + 0.1 * torch.randn(head_size, generator=gen, device=device, dtype=torch.float32)).to(torch_type)
    k_w = (1.0 + 0.1 * torch.randn(head_size, generator=gen, device=device, dtype=torch.float32)).to(torch_type)
    return q_w, k_w


def apply_qk_rmsnorm(x, weight, eps):
    """Reference per-head RMSNorm over the last (head_size) dim, computed in float32 then cast back.

    x_norm[c] = x[c] * rsqrt(mean(x^2) + eps) * weight[c]
    """
    dtype = x.dtype
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.to(torch.float32)).to(dtype)


def create_gqa_node_and_io(
    config: GQAConfig,
    ort_type,
    share_buffer=True,
    is_past=False,
    output_qk: int = 0,  # CUDA does not support output_qk for GQA
    head_sink_values=None,
):
    if is_past:
        if share_buffer:
            past_kv_seqlen = config.buffer_sequence_length
            present_kv_seqlen = config.buffer_sequence_length
        else:
            past_kv_seqlen = config.past_kv_sequence_length
            present_kv_seqlen = config.past_kv_sequence_length + config.kv_sequence_length
    else:  # Prompt
        past_kv_seqlen = config.buffer_sequence_length if share_buffer else 0
        present_kv_seqlen = config.buffer_sequence_length if share_buffer else config.kv_sequence_length

    if not config.kv_cache_type:
        config.kv_cache_type = "float16" if ort_type == TensorProto.FLOAT16 else "bfloat16"

    initializers = []

    # --- Node Definition ---
    outputs = [
        "output",
        "present_key",
        "present_value",
    ]

    if output_qk > 0:
        outputs.append("output_qk")

    # Ensure kv_cache_bit_width is set correctly based on cache type if not provided
    bit_width = config.kv_cache_bit_width
    if bit_width == 0:
        if config.kv_cache_type == "int4":
            bit_width = 4
        elif config.kv_cache_type == "int8":
            bit_width = 8

    inputs = [
        "query",
        "key" if not config.packed else "",
        "value" if not config.packed else "",
        "past_key" if is_past or share_buffer or config.k_quant_type != "NONE" else "",
        "past_value" if is_past or share_buffer or config.k_quant_type != "NONE" else "",
        "seqlens_k",
        "total_sequence_length",
        "cos_cache" if config.rotary else "",
        "sin_cache" if config.rotary else "",
        "position_ids" if config.has_position_ids else "",
        "attention_bias" if config.has_attention_bias else "",
        "head_sink" if config.has_head_sink else "",
        "k_scale" if config.k_quant_type != "NONE" else "",
        "k_scale"
        if config.share_kv_scale and config.k_quant_type != "NONE"
        else ("v_scale" if config.v_quant_type != "NONE" else ""),
        "q_norm_weight" if config.has_qk_norm else "",
        "k_norm_weight" if config.has_qk_norm else "",
        "query_seqlens" if config.has_query_seqlens else "",
    ]

    # Remove trailing empty strings
    while inputs and inputs[-1] == "":
        inputs.pop()

    quantization_attributes = (
        {
            "k_quant_type": config.k_quant_type,
            "v_quant_type": config.v_quant_type,
            "kv_cache_bit_width": bit_width,
        }
        if config.k_quant_type != "NONE"
        else {}
    )

    qk_norm_attributes = {"qk_norm_epsilon": config.qk_norm_epsilon} if config.has_qk_norm else {}

    windowed_cache_attributes = {"sliding_window_cache": 1} if config.sliding_window_cache else {}

    node = helper.make_node(
        op_type="GroupQueryAttention",
        inputs=inputs,
        outputs=outputs,
        name="GroupQueryAttention_0",
        num_heads=config.num_heads,
        kv_num_heads=config.kv_num_heads,
        local_window_size=config.local_window_size,
        do_rotary=config.rotary,
        rotary_interleaved=config.rotary_interleaved,
        softcap=config.softcap,
        causal=1 if config.causal else 0,
        smooth_softmax=1 if config.use_smooth_softmax else 0,
        qk_output=output_qk,
        **quantization_attributes,
        **qk_norm_attributes,
        **windowed_cache_attributes,
        domain="com.microsoft",
    )

    # --- Graph Inputs ---
    q_hidden_size = (
        (config.num_heads * config.head_size)
        if not config.packed
        else (config.num_heads * config.head_size + 2 * config.kv_num_heads * config.head_size)
    )
    graph_input = [
        helper.make_tensor_value_info("query", ort_type, [config.batch_size, config.q_sequence_length, q_hidden_size]),
        helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [config.batch_size]),
        helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, [1]),
    ]
    cache_ort_type = ONNX_TENSOR_TYPE_MAP[config.kv_cache_type]

    if not config.packed:
        graph_input.extend(
            [
                helper.make_tensor_value_info(
                    "key",
                    ort_type,
                    [config.batch_size, config.kv_sequence_length, config.kv_num_heads * config.head_size],
                ),
                helper.make_tensor_value_info(
                    "value",
                    ort_type,
                    [config.batch_size, config.kv_sequence_length, config.kv_num_heads * config.head_size],
                ),
            ]
        )

    if is_past or share_buffer or config.k_quant_type != "NONE":
        k_shape = [config.batch_size, config.kv_num_heads, past_kv_seqlen, config.head_size]
        if config.kv_cache_type == "int4":
            k_shape[-1] //= 2
        graph_input.extend(
            [
                helper.make_tensor_value_info("past_key", cache_ort_type, k_shape),
                helper.make_tensor_value_info("past_value", cache_ort_type, k_shape),
            ]
        )
        if config.k_quant_type != "NONE":
            # Scales are always float32
            graph_input.append(helper.make_tensor_value_info("k_scale", TensorProto.FLOAT, None))
        if config.v_quant_type != "NONE" and not config.share_kv_scale:
            graph_input.append(helper.make_tensor_value_info("v_scale", TensorProto.FLOAT, None))

    if config.rotary:
        rotary_dim = (math.floor(config.head_size / 16) * 16) // 2
        cache_seq_len = config.rope_cache_length or config.buffer_sequence_length
        graph_input.extend(
            [
                helper.make_tensor_value_info("cos_cache", ort_type, [cache_seq_len, rotary_dim]),
                helper.make_tensor_value_info("sin_cache", ort_type, [cache_seq_len, rotary_dim]),
            ]
        )

    if config.has_position_ids:
        graph_input.append(
            helper.make_tensor_value_info(
                "position_ids", TensorProto.INT64, [config.batch_size, config.q_sequence_length]
            )
        )
    if config.has_attention_bias:
        # Per the op spec the last dim is total_sequence_length (past + new), which the kernel
        # validates at runtime; declare it symbolic so one graph serves all cache states.
        bias_dim_0 = 1 if config.attention_bias_broadcast_dim_0 else config.batch_size
        bias_dim_1 = config.num_heads if config.attention_bias_per_head else 1
        graph_input.append(
            helper.make_tensor_value_info(
                "attention_bias", ort_type, [bias_dim_0, bias_dim_1, config.q_sequence_length, "total_sequence_length"]
            )
        )
    if config.has_head_sink:
        if config.head_sink_as_initializer and head_sink_values is not None:
            # Constant initializer (not a graph input) so ORT treats it as a constant and PrePack runs.
            initializers.append(make_head_sink_initializer(head_sink_values, ort_type, config.num_heads))
        else:
            graph_input.append(helper.make_tensor_value_info("head_sink", ort_type, [config.num_heads]))

    if config.has_qk_norm:
        graph_input.append(helper.make_tensor_value_info("q_norm_weight", ort_type, [config.head_size]))
        graph_input.append(helper.make_tensor_value_info("k_norm_weight", ort_type, [config.head_size]))

    if config.has_query_seqlens:
        graph_input.append(helper.make_tensor_value_info("query_seqlens", TensorProto.INT32, [config.batch_size]))

    # --- Graph Outputs ---
    output_k_shape = [config.batch_size, config.kv_num_heads, present_kv_seqlen, config.head_size]
    if config.kv_cache_type == "int4":
        output_k_shape[-1] //= 2

    graph_output = [
        helper.make_tensor_value_info(
            "output", ort_type, [config.batch_size, config.q_sequence_length, config.num_heads * config.head_size]
        ),
        helper.make_tensor_value_info("present_key", cache_ort_type, output_k_shape),
        helper.make_tensor_value_info("present_value", cache_ort_type, output_k_shape),
    ]

    if output_qk > 0:
        graph_output.append(
            helper.make_tensor_value_info(
                "output_qk",
                ort_type,
                [config.batch_size, config.num_heads, config.q_sequence_length, present_kv_seqlen],
            )
        )

    return node, graph_input, graph_output, initializers


def create_group_query_attention_graph_prompt(config: GQAConfig, ort_type, share_buffer=True):
    node, graph_input, graph_output, initializers = create_gqa_node_and_io(
        config, ort_type, share_buffer, is_past=False
    )
    graph = helper.make_graph([node], "GroupQueryAttention_Graph", graph_input, graph_output, initializer=initializers)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 26), helper.make_opsetid("com.microsoft", 1)]
    )
    return model.SerializeToString()


def create_group_query_attention_graph_past(config: GQAConfig, ort_type, share_buffer=True, head_sink_values=None):
    node, graph_input, graph_output, initializers = create_gqa_node_and_io(
        config, ort_type, share_buffer, is_past=True, head_sink_values=head_sink_values
    )
    graph = helper.make_graph([node], "GroupQueryAttention_Graph", graph_input, graph_output, initializer=initializers)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 26), helper.make_opsetid("com.microsoft", 1)]
    )
    return model.SerializeToString()


# #################################################################################################
#  ONNX Runtime Execution Functions
# #################################################################################################


def bind_tensor(io_binding, name, tensor, device, ort_type):
    # Helper to bind a tensor to ONNX Runtime based on its device and type
    if tensor is None:
        return
    # Assuming tensor is a torch tensor. This works for both CPU and GPU tensors.
    io_binding.bind_input(
        name,
        tensor.device.type,
        0,
        ort_type,
        tuple(tensor.shape),
        tensor.data_ptr(),
    )


def bind_output_tensor(io_binding, name, tensor, device, ort_type):
    if tensor is None:
        return
    io_binding.bind_output(
        name,
        tensor.device.type,
        0,
        ort_type,
        tuple(tensor.shape),
        tensor.data_ptr(),
    )


def gqa_prompt_func(
    q,
    k,
    v,
    config: GQAConfig,
    new_k,
    new_v,
    cos,
    sin,
    seqlens_k,
    position_ids,
    attention_bias,
    head_sink,
    k_scale,
    v_scale,
    ep,
    device,
    share_buffer=True,
    ort_type=TensorProto.FLOAT16,
    q_norm_weight=None,
    k_norm_weight=None,
):
    if not config.kv_cache_type:
        config.kv_cache_type = "float16" if ort_type == TensorProto.FLOAT16 else "bfloat16"

    onnx_model_str = create_group_query_attention_graph_prompt(
        config=config,
        ort_type=ort_type,
        share_buffer=share_buffer,
    )

    q = torch.reshape(q, (config.batch_size, config.q_sequence_length, -1))
    if new_k is not None:
        kv_hidden_size = config.kv_num_heads * config.head_size
        new_k = torch.reshape(new_k, (config.batch_size, config.kv_sequence_length, kv_hidden_size))
        new_v = torch.reshape(new_v, (config.batch_size, config.kv_sequence_length, kv_hidden_size))

    sess_options = SessionOptions()
    ort_session = InferenceSession(onnx_model_str, sess_options, providers=[resolve_cuda_plugin_ep(ep)])
    io_binding = ort_session.io_binding()

    # Determine input device for binding
    # We assume primary inputs are on the target device

    # 1. Bind 'query'
    bind_tensor(io_binding, "query", q, device, ort_type)

    # 2. Bind 'key', 'value' (from new_k, new_v)
    if new_k is not None:
        bind_tensor(io_binding, "key", new_k, device, ort_type)
        bind_tensor(io_binding, "value", new_v, device, ort_type)

    # 3. Bind 'past_key', 'past_value' (if share_buffer or quantized)
    if share_buffer or config.k_quant_type != "NONE":
        # cache_ort_type corresponds to config.kv_cache_type
        cache_ort_type = ort_type
        if config.kv_cache_type:
            cache_ort_type = ONNX_TENSOR_TYPE_MAP[config.kv_cache_type]

        # Use full buffer if sharing, otherwise empty tensor for prompt phase
        k_to_bind = k if share_buffer else k[:, :, :0, :].contiguous()
        v_to_bind = v if share_buffer else v[:, :, :0, :].contiguous()

        bind_tensor(io_binding, "past_key", k_to_bind, device, cache_ort_type)
        bind_tensor(io_binding, "past_value", v_to_bind, device, cache_ort_type)

    # Scales are bound below in section 6

    # 4. Bind scalars/1D tensors
    # seqlens_k is INT32
    bind_tensor(io_binding, "seqlens_k", seqlens_k.to(torch.int32), device, TensorProto.INT32)

    # total_sequence_length is INT32 [1]
    # Schema requires this to be on CPU (OrtMemTypeCPUInput)
    cpu_device = torch.device("cpu")
    tsl = torch.tensor([config.q_sequence_length], dtype=torch.int32, device=cpu_device)
    bind_tensor(io_binding, "total_sequence_length", tsl, cpu_device, TensorProto.INT32)

    # 5. Optional inputs
    if cos is not None:
        bind_tensor(io_binding, "cos_cache", cos, device, ort_type)
        bind_tensor(io_binding, "sin_cache", sin, device, ort_type)

    if config.has_position_ids and position_ids is not None:
        bind_tensor(io_binding, "position_ids", position_ids, device, TensorProto.INT64)

    if config.has_attention_bias and attention_bias is not None:
        bind_tensor(io_binding, "attention_bias", attention_bias, device, ort_type)

    if config.has_head_sink and head_sink is not None:
        bind_tensor(io_binding, "head_sink", head_sink, device, ort_type)

    if config.has_qk_norm and q_norm_weight is not None and k_norm_weight is not None:
        bind_tensor(io_binding, "q_norm_weight", q_norm_weight, device, ort_type)
        bind_tensor(io_binding, "k_norm_weight", k_norm_weight, device, ort_type)

    # 6. Quantization scales
    if k_scale is not None:
        k_scale_ort_type = TensorProto.FLOAT
        if k_scale.dtype != torch.float32:
            k_scale = k_scale.to(torch.float32)
        k_scale = k_scale.contiguous()
        bind_tensor(io_binding, "k_scale", k_scale, device, k_scale_ort_type)
    if v_scale is not None:
        v_scale_ort_type = TensorProto.FLOAT
        if v_scale.dtype != torch.float32:
            v_scale = v_scale.to(torch.float32)
        v_scale = v_scale.contiguous()
        if not config.share_kv_scale:
            bind_tensor(io_binding, "v_scale", v_scale, device, v_scale_ort_type)

    # 7. Bind Outputs
    # output shape calculation
    hidden_size = config.num_heads * config.head_size

    out_dtype = TORCH_DTYPE_MAP.get(config.kv_cache_type, torch.float16)
    if ort_type == TensorProto.BFLOAT16:
        out_dtype = torch.bfloat16
    elif ort_type == TensorProto.FLOAT16:
        out_dtype = torch.float16
    else:
        out_dtype = torch.float32

    out_torch = torch.zeros((config.batch_size, config.q_sequence_length, hidden_size), dtype=out_dtype, device=device)
    bind_output_tensor(io_binding, "output", out_torch, device, ort_type)

    # present_dims logic
    if share_buffer:
        present_seqlen = config.buffer_sequence_length
    else:
        present_seqlen = config.kv_sequence_length

    present_dims = [config.batch_size, config.kv_num_heads, present_seqlen, config.head_size]

    # Update present shape when kv cache has quantization (int4 packs 2 values)
    if config.kv_cache_bit_width == 4:
        present_dims[-1] //= 2

    # Determine dtype for cache tensors
    cache_dtype = out_dtype
    cache_ort_type = ort_type
    if config.kv_cache_type in ONNX_TENSOR_TYPE_MAP:
        cache_ort_type = ONNX_TENSOR_TYPE_MAP[config.kv_cache_type]

    if config.kv_cache_type in TORCH_DTYPE_MAP:
        cache_dtype = TORCH_DTYPE_MAP[config.kv_cache_type]

    if share_buffer:
        # We bind output to the input buffer 'k' / 'v' (in-place update)
        # Assuming k and v are large enough buffers provided as input
        io_binding.bind_output("present_key", device, 0, cache_ort_type, tuple(k.shape), k.data_ptr())
        io_binding.bind_output("present_value", device, 0, cache_ort_type, tuple(v.shape), v.data_ptr())
        present_k = k
        present_v = v
    else:
        present_k = torch.zeros(tuple(present_dims), dtype=cache_dtype, device=device)
        present_v = torch.zeros(tuple(present_dims), dtype=cache_dtype, device=device)
        bind_output_tensor(io_binding, "present_key", present_k, device, cache_ort_type)
        bind_output_tensor(io_binding, "present_value", present_v, device, cache_ort_type)

    io_binding.synchronize_inputs()
    ort_session.run_with_iobinding(io_binding)
    io_binding.synchronize_outputs()

    return out_torch, present_k, present_v


def gqa_past_func(
    q,
    k,
    v,
    config: GQAConfig,
    new_k,
    new_v,
    cos,
    sin,
    seqlens_k,
    position_ids,
    attention_bias,
    head_sink,
    k_scale,
    v_scale,
    ep,
    device,
    share_buffer=True,
    ort_type=TensorProto.FLOAT16,
    q_norm_weight=None,
    k_norm_weight=None,
):
    if not config.kv_cache_type:
        config.kv_cache_type = "float16" if ort_type == TensorProto.FLOAT16 else "bfloat16"

    head_sink_as_initializer = config.has_head_sink and config.head_sink_as_initializer and head_sink is not None
    onnx_model_str = create_group_query_attention_graph_past(
        config=config,
        ort_type=ort_type,
        share_buffer=share_buffer,
        head_sink_values=head_sink if head_sink_as_initializer else None,
    )

    q = torch.reshape(q, (config.batch_size, config.q_sequence_length, -1))
    if new_k is not None:
        kv_hidden_size = config.kv_num_heads * config.head_size
        new_k = torch.reshape(new_k, (config.batch_size, config.kv_sequence_length, kv_hidden_size))
        new_v = torch.reshape(new_v, (config.batch_size, config.kv_sequence_length, kv_hidden_size))

    sess_options = SessionOptions()
    # sess_options.log_severity_level = 0
    ort_session = InferenceSession(onnx_model_str, sess_options, providers=[resolve_cuda_plugin_ep(ep)])
    io_binding = ort_session.io_binding()

    # Common inputs
    total_seq_len = config.past_kv_sequence_length + config.kv_sequence_length

    # 1. Bind 'query'
    bind_tensor(io_binding, "query", q, device, ort_type)

    # 2. Bind 'key', 'value' (from new_k, new_v) --> wait, past func takes separate new_k/new_v inputs?
    # In past_func, new_k/new_v are the *new* tokens to accept.
    if new_k is not None:
        bind_tensor(io_binding, "key", new_k, device, ort_type)
        bind_tensor(io_binding, "value", new_v, device, ort_type)

    # 3. Bind 'past_key', 'past_value'
    # These are required inputs for past_func
    # cache_ort_type corresponds to config.kv_cache_type
    cache_ort_type = ONNX_TENSOR_TYPE_MAP[config.kv_cache_type]

    if share_buffer:
        # If sharing buffer, we bind 'past_key' to the large buffer 'k'
        bind_tensor(io_binding, "past_key", k, device, cache_ort_type)
        bind_tensor(io_binding, "past_value", v, device, cache_ort_type)
    else:
        # If not sharing buffer, 'k' and 'v' are the *past* states passed in.
        # We must slice the buffer to the valid past length expected by the graph.
        past_len = config.past_kv_sequence_length
        k_sliced = k[:, :, :past_len, :].contiguous()
        v_sliced = v[:, :, :past_len, :].contiguous()
        bind_tensor(io_binding, "past_key", k_sliced, device, cache_ort_type)
        bind_tensor(io_binding, "past_value", v_sliced, device, cache_ort_type)

    # 4. Scalars
    seqlens_k_int32 = seqlens_k.to(dtype=torch.int32, device=device)
    bind_tensor(io_binding, "seqlens_k", seqlens_k_int32, device, TensorProto.INT32)

    # GroupQueryAttention expects total_sequence_length as CPU input.
    cpu_device = torch.device("cpu")
    tsl = torch.tensor([total_seq_len], dtype=torch.int32, device=cpu_device)
    bind_tensor(io_binding, "total_sequence_length", tsl, cpu_device, TensorProto.INT32)

    # 5. Optional inputs
    if cos is not None:
        bind_tensor(io_binding, "cos_cache", cos, device, ort_type)
        bind_tensor(io_binding, "sin_cache", sin, device, ort_type)

    if config.has_position_ids and position_ids is not None:
        bind_tensor(io_binding, "position_ids", position_ids, device, TensorProto.INT64)

    if config.has_attention_bias and attention_bias is not None:
        bind_tensor(io_binding, "attention_bias", attention_bias, device, ort_type)

    if config.has_head_sink and head_sink is not None and not head_sink_as_initializer:
        bind_tensor(io_binding, "head_sink", head_sink, device, ort_type)

    if config.has_qk_norm and q_norm_weight is not None and k_norm_weight is not None:
        bind_tensor(io_binding, "q_norm_weight", q_norm_weight, device, ort_type)
        bind_tensor(io_binding, "k_norm_weight", k_norm_weight, device, ort_type)

    if config.has_query_seqlens:
        # Every query row is valid here; decode steps (q_sequence_length == 1) ignore the input.
        query_seqlens = torch.full((config.batch_size,), config.q_sequence_length, dtype=torch.int32, device=device)
        bind_tensor(io_binding, "query_seqlens", query_seqlens, device, TensorProto.INT32)

    # 6. Quantization
    if k_scale is not None:
        k_scale_ort_type = TensorProto.FLOAT
        if k_scale.dtype != torch.float32:
            k_scale = k_scale.to(torch.float32)
        k_scale = k_scale.contiguous()
        bind_tensor(io_binding, "k_scale", k_scale, device, k_scale_ort_type)

    if v_scale is not None and not config.share_kv_scale:
        v_scale_ort_type = TensorProto.FLOAT
        if v_scale.dtype != torch.float32:
            v_scale = v_scale.to(torch.float32)
        v_scale = v_scale.contiguous()
        # Even if share_kv_scale is True, the node might have two scale inputs named "k_scale" and "v_scale"
        # depending on the graph creation logic. We should bind "v_scale" if it's expected by the graph.
        # In create_gqa_node_and_io, if share_kv_scale is True, Input 13 is named "k_scale".
        # But if it's False, it's named "v_scale".
        if not config.share_kv_scale:
            bind_tensor(io_binding, "v_scale", v_scale, device, v_scale_ort_type)

    # 7. Outputs
    # output shape calculation
    hidden_size = config.num_heads * config.head_size

    out_dtype = TORCH_DTYPE_MAP.get(config.kv_cache_type, torch.float16)
    if ort_type == TensorProto.BFLOAT16:
        out_dtype = torch.bfloat16
    elif ort_type == TensorProto.FLOAT16:
        out_dtype = torch.float16
    else:
        out_dtype = torch.float32

    # Initialize to zeros
    out_torch = torch.zeros((config.batch_size, config.q_sequence_length, hidden_size), dtype=out_dtype, device=device)
    bind_output_tensor(io_binding, "output", out_torch, device, ort_type)

    # present_dims logic
    if share_buffer:
        present_seqlen = config.buffer_sequence_length
    else:
        present_seqlen = total_seq_len  # For past_func, total seq len is accumulated

    present_dims = [config.batch_size, config.kv_num_heads, present_seqlen, config.head_size]
    if config.kv_cache_bit_width == 4:
        present_dims[-1] //= 2

    cache_dtype = out_dtype
    cache_ort_type = ort_type
    if config.kv_cache_type in ONNX_TENSOR_TYPE_MAP:
        cache_ort_type = ONNX_TENSOR_TYPE_MAP[config.kv_cache_type]
        if config.kv_cache_type in TORCH_DTYPE_MAP:
            cache_dtype = TORCH_DTYPE_MAP[config.kv_cache_type]

    if share_buffer:
        # In-place update to k/v buffers
        io_binding.bind_output("present_key", device, 0, cache_ort_type, tuple(k.shape), k.data_ptr())
        io_binding.bind_output("present_value", device, 0, cache_ort_type, tuple(v.shape), v.data_ptr())
        present_k = k
        present_v = v
    else:
        present_k = torch.zeros(tuple(present_dims), dtype=cache_dtype, device=device)
        present_v = torch.zeros(tuple(present_dims), dtype=cache_dtype, device=device)
        bind_output_tensor(io_binding, "present_key", present_k, device, cache_ort_type)
        bind_output_tensor(io_binding, "present_value", present_v, device, cache_ort_type)

    io_binding.synchronize_inputs()
    ort_session.run_with_iobinding(io_binding)
    io_binding.synchronize_outputs()

    return out_torch, present_k, present_v


# #################################################################################################
#  Reference Attention Implementation
# #################################################################################################


def construct_local_mask(seqlen_q, seqlen_k, window_size, query_padding_mask, key_padding_mask, device):
    row_idx = rearrange(torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1")
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    sk = seqlen_k if key_padding_mask is None else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    sq = seqlen_q if query_padding_mask is None else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    if window_size[0] < 0:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        return torch.logical_or(
            col_idx > torch.minimum(row_idx + sk - sq + window_size[1], sk),
            col_idx <= row_idx + sk - sq - window_size[0],
        )


def smooth_softmax_ref(x, head_sink):
    b, n, s, _ = x.shape
    if head_sink is not None:
        sink = head_sink.reshape(1, n, 1, 1).expand(b, -1, s, -1)
    else:
        sink = torch.zeros(b, n, s, 1, dtype=x.dtype, device=x.device)

    y = torch.cat([x, sink], dim=-1)
    y = torch.softmax(y, dim=-1)
    return y[..., :-1]


def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    attention_bias=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    use_smooth_softmax=False,
    head_sink=None,
):
    if causal:
        window_size = (window_size[0], 0)

    dtype_og = q.dtype
    q, k, v = q.float(), k.float(), v.float()
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]

    # Repeat K/V heads for Grouped-Query Attention
    if k.shape[2] != q.shape[2]:
        k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    if v.shape[2] != q.shape[2]:
        v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])

    scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(q.shape[-1])

    if softcap > 0:
        scores = (scores / softcap).tanh() * softcap

    if key_padding_mask is not None:
        scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))

    local_mask = None
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q, seqlen_k, window_size, query_padding_mask, key_padding_mask, q.device
        )
        scores.masked_fill_(local_mask, float("-inf"))

    # Add custom attention bias if provided (for CPU tests)
    if attention_bias is not None:
        # The bias should only be applied to the relevant part of the scores matrix,
        # matching the sequence length of the bias tensor.
        scores[..., : attention_bias.shape[-1]] += attention_bias

    if use_smooth_softmax or (head_sink is not None):
        # Note that the sink directly joins softmax. No scaling and softcap is needed!
        attention = smooth_softmax_ref(scores, head_sink)
    else:
        attention = torch.softmax(scores, dim=-1)

    # Fill NaNs with 0
    if local_mask is not None:
        attention = attention.masked_fill(torch.all(local_mask, dim=-1, keepdim=True), 0.0)
    if query_padding_mask is not None:
        attention = attention.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)

    output = torch.einsum("bhts,bshd->bthd", attention, v)

    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)

    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


# #################################################################################################
# Parity Check (Core Test Logic)
# #################################################################################################
def get_static_scale(config: GQAConfig, device, torch_type, std):
    """Generates calibration data and computes the static quantization scale."""
    calibration_batch_size = 1
    calibration_sequence_length = 1024
    calibration_data_k = (
        torch.randn(
            calibration_batch_size,
            config.kv_num_heads,
            calibration_sequence_length,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )
    calibration_data_v = torch.randn_like(calibration_data_k) * std

    # TODO: handle config.share_kv_scale here.
    k_scale = compute_scale(calibration_data_k, config.k_quant_type, config.kv_cache_type)
    if config.share_kv_scale:
        v_scale = k_scale
    else:
        v_scale = compute_scale(calibration_data_v, config.v_quant_type, config.kv_cache_type)
    return k_scale, v_scale


def parity_check_gqa_prompt(
    config: GQAConfig,
    ep,
    device,
    torch_type,
    ort_type,
    causal,
    rtol,
    atol,
    std=0.2,
):
    config.causal = causal
    torch.manual_seed(0)
    q = (
        torch.randn(
            config.batch_size,
            config.q_sequence_length,
            config.num_heads,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )

    # Initialize the KV cache to zeros since no past context in prompt testing.
    cache_dtype = torch_type
    if config.kv_cache_type:
        cache_dtype = TORCH_DTYPE_MAP[config.kv_cache_type]

    k = torch.zeros(
        config.batch_size,
        config.kv_num_heads,
        config.buffer_sequence_length,
        config.head_size if config.kv_cache_bit_width != 4 else config.head_size // 2,
        device=device,
        dtype=cache_dtype,
    )
    v = torch.zeros_like(k)

    new_k = (
        torch.randn(
            config.batch_size,
            config.kv_sequence_length,
            config.kv_num_heads,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )
    new_v = torch.randn_like(new_k) * std

    k_scale, v_scale = get_static_scale(config, device, torch_type, std)
    if k_scale is not None:
        k_scale = k_scale.to(torch_type)
    if v_scale is not None:
        v_scale = v_scale.to(torch_type)

    head_sink = torch.rand(config.num_heads, dtype=torch_type, device=device) if config.has_head_sink else None
    window_size = (-1, -1)
    if config.local_window_size > 0:
        window_size = (config.local_window_size, 0)
    elif causal:
        window_size = (-1, 0)

    if config.kv_cache_bit_width == 4 or config.kv_cache_type == "int8" or config.kv_cache_type == "fp8":
        # k/v are already quantized (int8/fp8) in inputs
        k_ref_dequant = dequantize_tensor(k, k_scale, config.k_quant_type, config.kv_cache_type)
        v_ref_dequant = dequantize_tensor(v, v_scale, config.v_quant_type, config.kv_cache_type)
    else:
        k_ref_dequant = dequantize_tensor(
            quantize_tensor_with_scale(
                k,
                k_scale.to(torch.float32) if k_scale is not None else None,
                config.k_quant_type,
                config.kv_cache_type,
            ),
            k_scale.to(torch.float32) if k_scale is not None else None,
            config.k_quant_type,
            config.kv_cache_type,
        )
        v_ref_dequant = dequantize_tensor(
            quantize_tensor_with_scale(
                v,
                v_scale.to(torch.float32) if v_scale is not None else None,
                config.v_quant_type,
                config.kv_cache_type,
            ),
            v_scale.to(torch.float32) if v_scale is not None else None,
            config.v_quant_type,
            config.kv_cache_type,
        )
    k_cache_ref = k_ref_dequant.clone().transpose(1, 2)
    v_cache_ref = v_ref_dequant.clone().transpose(1, 2)
    cache_seqlens = torch.full((config.batch_size,), config.kv_sequence_length, device=device, dtype=torch.int32)
    rotary_seqlens = torch.zeros(config.batch_size, device=device, dtype=torch.long)

    cos, sin, q_ro, k_ro = None, None, q, new_k
    q_norm_weight, k_norm_weight = None, None
    if config.has_qk_norm:
        q_norm_weight, k_norm_weight = make_qk_norm_weights(config.head_size, device, torch_type)
        q_ro = apply_qk_rmsnorm(q, q_norm_weight, config.qk_norm_epsilon)
        k_ro = apply_qk_rmsnorm(new_k, k_norm_weight, config.qk_norm_epsilon)
    if config.rotary:
        rotary_dim = math.floor(config.head_size / 16) * 16
        angle = torch.rand(config.buffer_sequence_length, rotary_dim // 2, device=device) * 2 * math.pi
        cos = torch.cos(angle).to(dtype=torch_type)
        sin = torch.sin(angle).to(dtype=torch_type)
        q_ro = apply_rotary_embedding(q_ro.clone(), cos, sin, rotary_seqlens, config.rotary_interleaved, device)
        k_ro = apply_rotary_embedding(k_ro.clone(), cos, sin, rotary_seqlens, config.rotary_interleaved, device)

    position_ids, attention_bias = None, None
    if config.has_position_ids:
        position_ids = (
            torch.arange(config.q_sequence_length, device=device)
            .unsqueeze(0)
            .expand(config.batch_size, -1)
            .contiguous()
        )
    if config.has_attention_bias:
        # Random (non-zero) bias so that a kernel silently ignoring the input fails parity.
        attention_bias = (
            torch.randn(
                1 if config.attention_bias_broadcast_dim_0 else config.batch_size,
                config.num_heads if config.attention_bias_per_head else 1,
                config.q_sequence_length,
                config.kv_sequence_length,
                device=device,
                dtype=torch_type,
            )
            * 0.5
        )

    arange = rearrange(torch.arange(config.buffer_sequence_length, device=device), "s -> 1 s")
    kv_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
    update_mask = arange < kv_seqlens_expanded

    k_to_cache = k_ro
    v_to_cache = new_v
    if config.kv_cache_type != "none":
        k_scale_bsnh = k_scale
        v_scale_bsnh = v_scale
        if config.k_quant_type == "PER_CHANNEL" and k_scale is not None:
            k_scale_bsnh = k_scale.transpose(1, 2)  # (1, H, 1, D) -> (1, 1, H, D)
        if config.v_quant_type == "PER_CHANNEL" and v_scale is not None:
            v_scale_bsnh = v_scale.transpose(1, 2)  # (1, H, 1, D) -> (1, 1, H, D)

        k_to_cache = dequantize_tensor(
            quantize_tensor_with_scale(k_ro, k_scale_bsnh, config.k_quant_type, config.kv_cache_type),
            k_scale_bsnh,
            config.k_quant_type,
            config.kv_cache_type,
        ).to(torch_type)
        v_to_cache = dequantize_tensor(
            quantize_tensor_with_scale(new_v, v_scale_bsnh, config.v_quant_type, config.kv_cache_type),
            v_scale_bsnh,
            config.v_quant_type,
            config.kv_cache_type,
        ).to(torch_type)

    k_cache_ref[update_mask] = rearrange(k_to_cache, "b s ... -> (b s) ...").to(k_cache_ref.dtype)
    v_cache_ref[update_mask] = rearrange(v_to_cache, "b s ... -> (b s) ...").to(v_cache_ref.dtype)

    out_ref, _ = attention_ref(
        q=q_ro,
        k=k_ro,
        v=new_v,
        key_padding_mask=None,
        attention_bias=attention_bias,
        causal=causal,
        window_size=window_size,
        softcap=config.softcap,
        use_smooth_softmax=config.use_smooth_softmax,
        head_sink=head_sink,
    )
    out_ref_np = out_ref.to(torch.float32).detach().cpu().numpy()

    # --- ONNX Runtime Path ---
    q_ort, new_k_ort, new_v_ort = q, new_k, new_v
    if config.packed:
        q_ort = torch.cat([q, new_k, new_v], dim=2)
        new_k_ort, new_v_ort = None, None

    ort_seqlens = cache_seqlens - 1
    out, present_k, present_v = gqa_prompt_func(
        q=q_ort,
        k=k,
        v=v,
        config=config,
        new_k=new_k_ort,
        new_v=new_v_ort,
        cos=cos,
        sin=sin,
        seqlens_k=ort_seqlens,
        position_ids=position_ids,
        attention_bias=attention_bias,
        head_sink=head_sink,
        k_scale=k_scale,
        v_scale=v_scale,
        ep=ep,
        device=device,
        share_buffer=config.share_buffer,
        ort_type=ort_type,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
    )
    out = torch.reshape(out, (config.batch_size, config.q_sequence_length, config.num_heads, config.head_size))
    out_np = out.to(torch.float32).detach().cpu().numpy()

    # --- Comparison ---
    # Check for NaN in output
    nan_count = numpy.sum(numpy.isnan(out_np))
    if nan_count > 0:
        nan_indices = numpy.argwhere(numpy.isnan(out_np))
        print(f"DEBUG_NAN: Found {nan_count} NaN values in output!")
        print(f"DEBUG_NAN: First 5 NaN indices: {nan_indices[:5]}")
        # Also check where non-nan exists in reference
        ref_nan_count = numpy.sum(numpy.isnan(out_ref_np))
        print(f"DEBUG_NAN: Reference has {ref_nan_count} NaN values")

    # Compare KV cache
    # Use float32 for comparison to support bfloat16 and avoid numpy issues
    # Transpose reference back to BNSH to match ORT output
    k_cache_ref_np = k_cache_ref.transpose(1, 2).to(torch.float32).detach().cpu().numpy()
    v_cache_ref_np = v_cache_ref.transpose(1, 2).to(torch.float32).detach().cpu().numpy()
    present_k_np = present_k.to(torch.float32).detach().cpu().numpy()
    present_v_np = present_v.to(torch.float32).detach().cpu().numpy()

    if not config.share_buffer:
        k_cache_ref_np = k_cache_ref_np[:, :, : config.kv_sequence_length, :]
        v_cache_ref_np = v_cache_ref_np[:, :, : config.kv_sequence_length, :]

    if config.k_quant_type == "NONE":
        numpy.testing.assert_allclose(present_k_np, k_cache_ref_np, rtol=rtol, atol=atol)
        numpy.testing.assert_allclose(present_v_np, v_cache_ref_np, rtol=rtol, atol=atol)

    print_diff_statistics(torch.tensor(out_np - out_ref_np), "out")
    numpy.testing.assert_allclose(out_np, out_ref_np, rtol=rtol, atol=atol)

    # Compare quantized cache with proper masking per batch
    if config.k_quant_type != "NONE":
        # Convert numpy array to torch tensor with correct dtype
        if isinstance(present_k, torch.Tensor):
            present_k_torch = present_k.to(device)
            # If tensor is int8/uint8, it should be preserved.
        else:
            if config.kv_cache_type == "int4":
                # For int4, present_k is uint8 packed data
                present_k_torch = torch.from_numpy(present_k).to(device)
            elif config.kv_cache_type == "int8":
                # For int8, present_k is int8 data
                present_k_torch = torch.from_numpy(present_k.astype(numpy.int8)).to(device)
            elif config.kv_cache_type == "fp8":
                # For fp8, present_k is float8_e4m3fn data, returned as uint8/int8 by ORT python
                present_k_torch = torch.from_numpy(present_k).view(torch.float8_e4m3fn).to(device)
            else:
                present_k_torch = torch.from_numpy(present_k).to(device)

        present_k_dequant = (
            dequantize_tensor(present_k_torch, k_scale, config.k_quant_type, config.kv_cache_type)
            .detach()
            .cpu()
            .numpy()
        )

        # Mask the reference cache to only valid regions
        k_cache_ref_masked = k_cache_ref.transpose(1, 2).clone()
        arange = torch.arange(config.buffer_sequence_length, device=device).unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        cache_seqlens_expanded = cache_seqlens.unsqueeze(1).unsqueeze(1).unsqueeze(-1)
        mask = arange >= cache_seqlens_expanded
        k_cache_ref_masked[mask.expand_as(k_cache_ref_masked)] = 0
        k_cache_ref_dequant = k_cache_ref_masked.cpu().numpy()

        for b in range(config.batch_size):
            valid_len = cache_seqlens[b].item()
            print_diff_statistics(
                torch.tensor(present_k_dequant[b, :, :valid_len, :] - k_cache_ref_dequant[b, :, :valid_len, :]),
                f"present_k[{b}]",
            )
            numpy.testing.assert_allclose(
                present_k_dequant[b, :, :valid_len, :], k_cache_ref_dequant[b, :, :valid_len, :], rtol=rtol, atol=atol
            )

    if config.v_quant_type != "NONE":
        # Convert numpy array to torch tensor with correct dtype
        if isinstance(present_v, torch.Tensor):
            present_v_torch = present_v.to(device)
        else:
            if config.kv_cache_type == "int4":
                present_v_torch = torch.from_numpy(present_v).to(device)
            elif config.kv_cache_type == "int8":
                present_v_torch = torch.from_numpy(present_v.astype(numpy.int8)).to(device)
            elif config.kv_cache_type == "fp8":
                present_v_torch = torch.from_numpy(present_v).view(torch.float8_e4m3fn).to(device)
            else:
                present_v_torch = torch.from_numpy(present_v).to(device)

        present_v_dequant = (
            dequantize_tensor(present_v_torch, v_scale, config.v_quant_type, config.kv_cache_type)
            .detach()
            .cpu()
            .numpy()
        )

        # Mask the reference cache to only valid regions
        v_cache_ref_masked = v_cache_ref.transpose(1, 2).clone()
        arange = torch.arange(config.buffer_sequence_length, device=device).unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        cache_seqlens_expanded = cache_seqlens.unsqueeze(1).unsqueeze(1).unsqueeze(-1)
        mask = arange >= cache_seqlens_expanded
        v_cache_ref_masked[mask.expand_as(v_cache_ref_masked)] = 0
        v_cache_ref_dequant = v_cache_ref_masked.cpu().numpy()

        for b in range(config.batch_size):
            valid_len = cache_seqlens[b].item()
            print_diff_statistics(
                torch.tensor(present_v_dequant[b, :, :valid_len, :] - v_cache_ref_dequant[b, :, :valid_len, :]),
                f"present_v[{b}]",
            )
            numpy.testing.assert_allclose(
                present_v_dequant[b, :, :valid_len, :], v_cache_ref_dequant[b, :, :valid_len, :], rtol=rtol, atol=atol
            )


def parity_check_gqa_past(
    config: GQAConfig,
    ep,
    device,
    torch_type,
    ort_type,
    causal,
    rtol,
    atol,
    std=0.2,
):
    config.causal = causal
    if ort_type == TensorProto.FLOAT16:
        torch_type = torch.float16
    elif ort_type == TensorProto.BFLOAT16:
        torch_type = torch.bfloat16
    else:
        torch_type = torch.float32
    torch.manual_seed(0)
    # --- Test Data Generation ---
    q = (
        torch.randn(
            config.batch_size,
            config.q_sequence_length,
            config.num_heads,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )
    k = (
        torch.randn(
            config.batch_size,
            config.kv_num_heads,
            config.buffer_sequence_length,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )
    v = torch.randn_like(k) * std

    # Random past sequence lengths. This tests paddings in decoding.
    # Use a separate generator to ensure deterministic behavior independent of prior RNG state.
    cache_seqlens_gen = torch.Generator(device=device).manual_seed(42)
    cache_seqlens = torch.randint(
        1,
        config.past_kv_sequence_length + 1,
        (config.batch_size,),
        device=device,
        dtype=torch.long,
        generator=cache_seqlens_gen,
    )

    for i in range(config.batch_size):
        past_len = cache_seqlens[i].item()
        k[i, :, past_len:, :] = 0
        v[i, :, past_len:, :] = 0

    new_k = (
        torch.randn(
            config.batch_size,
            config.kv_sequence_length,
            config.kv_num_heads,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )
    new_v = torch.randn_like(new_k) * std
    head_sink = torch.rand(config.num_heads, dtype=torch_type, device=device) if config.has_head_sink else None
    window_size = (-1, -1)
    if config.local_window_size > 0:
        window_size = (config.local_window_size, 0)
    elif causal:
        window_size = (-1, 0)

    k_scale, v_scale = get_static_scale(config, device, torch_type, std)
    if k_scale is not None:
        k_scale = k_scale.to(torch_type)
    if v_scale is not None:
        v_scale = v_scale.to(torch_type)

    # --- PyTorch Reference Path ---
    # Transpose BNSH cache to BSNH format for reference implementation

    k_ref_dequant = dequantize_tensor(
        quantize_tensor_with_scale(k, k_scale, config.k_quant_type, config.kv_cache_type),
        k_scale,
        config.k_quant_type,
        config.kv_cache_type,
    )
    v_ref_dequant = dequantize_tensor(
        quantize_tensor_with_scale(v, v_scale, config.v_quant_type, config.kv_cache_type),
        v_scale,
        config.v_quant_type,
        config.kv_cache_type,
    )
    k_cache_ref = k_ref_dequant.clone().transpose(1, 2)
    v_cache_ref = v_ref_dequant.clone().transpose(1, 2)

    cos, sin, q_ro, k_ro = None, None, q, new_k
    q_norm_weight, k_norm_weight = None, None
    if config.has_qk_norm:
        q_norm_weight, k_norm_weight = make_qk_norm_weights(config.head_size, device, torch_type)
        q_ro = apply_qk_rmsnorm(q, q_norm_weight, config.qk_norm_epsilon)
        k_ro = apply_qk_rmsnorm(new_k, k_norm_weight, config.qk_norm_epsilon)
    if config.rotary:
        rotary_dim = math.floor(config.head_size / 16) * 16
        angle = torch.rand(config.buffer_sequence_length, rotary_dim // 2, device=device) * 2 * math.pi
        cos = torch.cos(angle).to(dtype=torch_type)
        sin = torch.sin(angle).to(dtype=torch_type)
        q_ro = apply_rotary_embedding(q_ro.clone(), cos, sin, cache_seqlens, config.rotary_interleaved, device)
        k_ro = apply_rotary_embedding(k_ro.clone(), cos, sin, cache_seqlens, config.rotary_interleaved, device)

    position_ids, attention_bias = None, None
    total_seq_len = config.past_kv_sequence_length + config.kv_sequence_length
    if config.has_position_ids:
        position_ids = (cache_seqlens.unsqueeze(1) + torch.arange(config.q_sequence_length, device=device)).long()
    if config.has_attention_bias:
        # Random (non-zero) bias so that a kernel silently ignoring the input fails parity.
        # Positions beyond each batch's valid length get a large negative finite value
        # (matching the CPU test convention; avoids inf-inf NaN when composed with masking).
        # A batch-broadcast bias (dim 0 == 1) cannot carry per-batch tails; it relies on
        # the kernel's seqlens_k cutoff and the reference mask never reading those
        # positions — which the dim0-broadcast past cases below verify holds.
        attention_bias = (
            torch.randn(
                1 if config.attention_bias_broadcast_dim_0 else config.batch_size,
                config.num_heads if config.attention_bias_per_head else 1,
                config.q_sequence_length,
                total_seq_len,
                device=device,
                dtype=torch_type,
            )
            * 0.5
        )
        if not config.attention_bias_broadcast_dim_0:
            for b in range(config.batch_size):
                end_pos = cache_seqlens[b] + config.q_sequence_length
                attention_bias[b, :, :, end_pos:] = -10000.0

    arange = rearrange(torch.arange(config.buffer_sequence_length, device=device), "s -> 1 s")
    cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
    update_mask = torch.logical_and(
        cache_seqlens_expanded <= arange, arange < cache_seqlens_expanded + config.kv_sequence_length
    )

    k_to_cache = k_ro
    v_to_cache = new_v
    if config.kv_cache_type != "none":
        k_scale_bsnh = k_scale
        v_scale_bsnh = v_scale
        if config.k_quant_type == "PER_CHANNEL" and k_scale is not None:
            k_scale_bsnh = k_scale.transpose(1, 2)  # (1, H, 1, D) -> (1, 1, H, D)
        if config.v_quant_type == "PER_CHANNEL" and v_scale is not None:
            v_scale_bsnh = v_scale.transpose(1, 2)  # (1, H, 1, D) -> (1, 1, H, D)

        k_to_cache = dequantize_tensor(
            quantize_tensor_with_scale(k_ro, k_scale_bsnh, config.k_quant_type, config.kv_cache_type),
            k_scale_bsnh,
            config.k_quant_type,
            config.kv_cache_type,
        ).to(torch_type)
        v_to_cache = dequantize_tensor(
            quantize_tensor_with_scale(new_v, v_scale_bsnh, config.v_quant_type, config.kv_cache_type),
            v_scale_bsnh,
            config.v_quant_type,
            config.kv_cache_type,
        ).to(torch_type)

    k_cache_ref[update_mask] = rearrange(k_to_cache, "b s ... -> (b s) ...").to(k_cache_ref.dtype)
    v_cache_ref[update_mask] = rearrange(v_to_cache, "b s ... -> (b s) ...").to(v_cache_ref.dtype)
    key_padding_mask = arange < cache_seqlens_expanded + config.kv_sequence_length

    out_ref, _ = attention_ref(
        q=q_ro,
        k=k_cache_ref,
        v=v_cache_ref,
        key_padding_mask=key_padding_mask,
        attention_bias=attention_bias,
        causal=causal,
        window_size=window_size,
        softcap=config.softcap,
        use_smooth_softmax=config.use_smooth_softmax,
        head_sink=head_sink,
    )
    out_ref_np = out_ref.to(torch.float32).detach().cpu().numpy()

    # --- ONNX Runtime Path ---

    q_ort, new_k_ort, new_v_ort = q, new_k, new_v
    if config.packed:
        q_ort = torch.cat([q, new_k, new_v], dim=2)
        new_k_ort, new_v_ort = None, None

    # Quantize k and v for ORT when using quantized KV cache
    # Quantize k and v for ORT when using quantized KV cache
    k_ort = k
    v_ort = v
    if config.kv_cache_type in ["int8", "int4", "fp8"]:
        # NOTE: Quantize returns tensor with kv_cache_type (int8, int4, or fp8)
        k_ort = quantize_tensor_with_scale(k, k_scale, config.k_quant_type, config.kv_cache_type)
        v_ort = quantize_tensor_with_scale(v, v_scale, config.v_quant_type, config.kv_cache_type)

        # Ensure they are contiguous for binding
        k_ort = k_ort.contiguous()
        v_ort = v_ort.contiguous()

    ort_seqlens = cache_seqlens + config.kv_sequence_length - 1

    out, present_k, present_v = gqa_past_func(
        q=q_ort,
        k=k_ort,
        v=v_ort,
        config=config,
        new_k=new_k_ort,
        new_v=new_v_ort,
        cos=cos,
        sin=sin,
        seqlens_k=ort_seqlens.int(),
        position_ids=position_ids,
        attention_bias=attention_bias,
        head_sink=head_sink,
        k_scale=k_scale,
        v_scale=v_scale,
        ep=ep,
        device=device,
        share_buffer=config.share_buffer,
        ort_type=ort_type,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
    )
    out = torch.reshape(out, (config.batch_size, config.q_sequence_length, config.num_heads, config.head_size))
    out_np = out.to(torch.float32).detach().cpu().numpy()

    if enable_debug_print:
        print(f"[DEBUG] out_np non-zeros: {numpy.count_nonzero(out_np)} / {out_np.size}")
        print(f"[DEBUG] out_ref_np non-zeros: {numpy.count_nonzero(out_ref_np)} / {out_ref_np.size}")

    if numpy.count_nonzero(out_ref_np) > 0 and numpy.count_nonzero(out_np) == 0:
        raise RuntimeError("Output is all zeros")

    print_diff_statistics(torch.tensor(out_np - out_ref_np), "out")
    numpy.testing.assert_allclose(out_np, out_ref_np, rtol=rtol, atol=atol)

    # --- Comparison ---
    compare_kv = (config.k_quant_type == "NONE" and config.v_quant_type == "NONE") or (config.kv_cache_type == "fp8")
    if compare_kv:
        # Compare KV cache
        # Transpose reference back to BNSH to match ORT output
        k_cache_ref_np = k_cache_ref.transpose(1, 2).to(torch.float32).detach().cpu().numpy()
        v_cache_ref_np = v_cache_ref.transpose(1, 2).to(torch.float32).detach().cpu().numpy()

        if isinstance(present_k, torch.Tensor):
            present_k_torch = present_k.to(device)
            present_v_torch = present_v.to(device)
        else:
            present_k_torch = torch.from_numpy(present_k).to(device)
            present_v_torch = torch.from_numpy(present_v).to(device)

        if config.kv_cache_type == "fp8":
            # FP8 cache needs dequantization for comparison with float reference
            present_k_dequant = dequantize_tensor(present_k_torch, k_scale, config.k_quant_type, config.kv_cache_type)
            present_v_dequant = dequantize_tensor(present_v_torch, v_scale, config.v_quant_type, config.kv_cache_type)
            present_k_np = present_k_dequant.to(torch.float32).detach().cpu().numpy()
            present_v_np = present_v_dequant.to(torch.float32).detach().cpu().numpy()
        else:
            present_k_np = present_k_torch.to(torch.float32).detach().cpu().numpy()
            present_v_np = present_v_torch.to(torch.float32).detach().cpu().numpy()

        numpy.testing.assert_allclose(present_k_np, k_cache_ref_np, rtol=rtol, atol=atol)
        numpy.testing.assert_allclose(present_v_np, v_cache_ref_np, rtol=rtol, atol=atol)

    # Compare quantized cache with proper masking per batch
    if config.k_quant_type != "NONE":
        if isinstance(present_k, torch.Tensor):
            present_k_torch = present_k.to(device)
        else:
            if config.kv_cache_type == "int4":
                present_k_torch = torch.from_numpy(present_k).to(device)
            elif config.kv_cache_type == "int8":
                present_k_torch = torch.from_numpy(present_k.astype(numpy.int8)).to(device)
            elif config.kv_cache_type == "fp8":
                present_k_torch = torch.from_numpy(present_k).view(torch.float8_e4m3fn).to(device)
            else:
                present_k_torch = torch.from_numpy(present_k).to(device)

        present_k_dequant = (
            dequantize_tensor(present_k_torch, k_scale, config.k_quant_type, config.kv_cache_type)
            .detach()
            .cpu()
            .numpy()
        )

        # Mask the reference cache to only valid regions
        k_cache_ref_masked = k_cache_ref.transpose(1, 2).clone()
        total_seqlens = cache_seqlens + config.q_sequence_length
        arange = torch.arange(config.buffer_sequence_length, device=device).unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        total_seqlens_expanded = total_seqlens.unsqueeze(1).unsqueeze(1).unsqueeze(-1)
        mask = arange >= total_seqlens_expanded
        k_cache_ref_masked[mask.expand_as(k_cache_ref_masked)] = 0
        k_cache_ref_dequant = k_cache_ref_masked.cpu().numpy()

        for b in range(config.batch_size):
            valid_len = (cache_seqlens[b] + config.q_sequence_length).item()
            print_diff_statistics(
                torch.tensor(present_k_dequant[b, :, :valid_len, :] - k_cache_ref_dequant[b, :, :valid_len, :]),
                f"present_k[{b}]",
            )
            numpy.testing.assert_allclose(
                present_k_dequant[b, :, :valid_len, :],
                k_cache_ref_dequant[b, :, :valid_len, :],
                rtol=rtol,
                atol=atol,
            )

    if config.v_quant_type != "NONE":
        if isinstance(present_v, torch.Tensor):
            present_v_torch = present_v.to(device)
        else:
            if config.kv_cache_type == "int4":
                present_v_torch = torch.from_numpy(present_v).to(device)
            elif config.kv_cache_type == "int8":
                present_v_torch = torch.from_numpy(present_v.astype(numpy.int8)).to(device)
            elif config.kv_cache_type == "fp8":
                present_v_torch = torch.from_numpy(present_v).view(torch.float8_e4m3fn).to(device)
            else:
                present_v_torch = torch.from_numpy(present_v).to(device)

        present_v_dequant = (
            dequantize_tensor(present_v_torch, v_scale, config.v_quant_type, config.kv_cache_type)
            .detach()
            .cpu()
            .numpy()
        )

        # Mask the reference cache to only valid regions
        v_cache_ref_masked = v_cache_ref.transpose(1, 2).clone()
        total_seqlens = cache_seqlens + config.q_sequence_length
        arange = torch.arange(config.buffer_sequence_length, device=device).unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        total_seqlens_expanded = total_seqlens.unsqueeze(1).unsqueeze(1).unsqueeze(-1)
        mask = arange >= total_seqlens_expanded
        v_cache_ref_masked[mask.expand_as(v_cache_ref_masked)] = 0
        v_cache_ref_dequant = v_cache_ref_masked.cpu().numpy()

        for b in range(config.batch_size):
            valid_len = (cache_seqlens[b] + config.q_sequence_length).item()
            print_diff_statistics(
                torch.tensor(present_v_dequant[b, :, :valid_len, :] - v_cache_ref_dequant[b, :, :valid_len, :]),
                f"present_v[{b}]",
            )
            numpy.testing.assert_allclose(
                present_v_dequant[b, :, :valid_len, :],
                v_cache_ref_dequant[b, :, :valid_len, :],
                rtol=rtol,
                atol=atol,
            )


def parity_test_gqa_padding_prompt():
    device = "cuda"
    torch_type = torch.float16
    ort_type = TensorProto.FLOAT16

    # config
    config = GQAConfig(
        batch_size=2,
        q_sequence_length=16,
        kv_sequence_length=16,
        num_heads=8,
        kv_num_heads=2,
        head_size=128,
        buffer_sequence_length=16,
        share_buffer=True,
        packed=False,
        rotary=True,
    )

    # Inputs
    torch.manual_seed(0)
    std = 0.02
    q = (
        torch.randn(
            config.batch_size,
            config.q_sequence_length,
            config.num_heads,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )
    k = (
        torch.randn(
            config.batch_size,
            config.kv_num_heads,
            config.kv_sequence_length,
            config.head_size,
            device=device,
            dtype=torch_type,
        )
        * std
    )
    v = torch.randn_like(k) * std

    new_k = k.transpose(1, 2).contiguous()
    new_v = v.transpose(1, 2).contiguous()

    seqlens_k = torch.tensor([9, 15], dtype=torch.int32, device=device)

    # Generate Rotary Embeddings
    rotary_dim = config.head_size
    max_seq_len = config.buffer_sequence_length
    cos = torch.randn(1, max_seq_len, 1, rotary_dim // 2, device=device, dtype=torch_type)
    sin = torch.randn(1, max_seq_len, 1, rotary_dim // 2, device=device, dtype=torch_type)

    # Apply Rotary to inputs for Reference
    rotary_op = LlamaMSRotaryEmbedding()
    pos = torch.zeros(config.batch_size, device=device, dtype=torch.long)

    # In ORT, we pass raw Q/K and ORT applies rotary.
    # For REF, we must apply rotary manually.
    # But wait, ORT only rotates 'q' and 'k' inside the attention kernel.
    # Wait, if `share_buffer=True`, `past_key` is used.
    # In prompt mode, `new_k` is appended to `past_key`.
    # ORT will apply rotary to Q.
    # Does ORT apply rotary to K? Yes, if `do_rotary` is true.
    # So we rotate Q and K for REF.

    q_ref = rotary_op.rotate_tensor(q, cos, sin, pos, False)
    k_ref = rotary_op.rotate_tensor(new_k, cos, sin, pos, False)
    v_ref = new_v

    # Run ONNX Runtime
    out_ort, present_key_ort, present_value_ort = gqa_prompt_func(
        q=q,
        k=k,
        v=v,
        config=config,
        new_k=new_k,
        new_v=new_v,
        cos=cos.squeeze(2).squeeze(0),
        sin=sin.squeeze(2).squeeze(0),
        seqlens_k=seqlens_k,
        position_ids=None,
        attention_bias=None,
        head_sink=None,
        k_scale=None,
        v_scale=None,
        ep="CUDAExecutionProvider",
        device=device,
        share_buffer=config.share_buffer,
        ort_type=ort_type,
    )

    # Compare present_key and present_value with reference
    # ORT present_key is BNSH format: [batch, kv_num_heads, seq, head_size]
    # k_ref is BSNH format: [batch, seq, kv_num_heads, head_size]
    # Transpose k_ref to BNSH for comparison
    k_ref_bnsh = k_ref.transpose(1, 2)  # BSNH -> BNSH
    v_ref_bnsh = v_ref.transpose(1, 2)  # BSNH -> BNSH

    # Compare only valid positions (positions 0..9 for Batch 0, 0..15 for Batch 1)
    torch.testing.assert_close(present_key_ort[0, :, :10, :], k_ref_bnsh[0, :, :10, :], rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(present_key_ort[1, :, :16, :], k_ref_bnsh[1, :, :16, :], rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(present_value_ort[0, :, :10, :], v_ref_bnsh[0, :, :10, :], rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(present_value_ort[1, :, :16, :], v_ref_bnsh[1, :, :16, :], rtol=1e-3, atol=1e-3)

    # Run Reference
    # key_padding_mask is a "Validity Mask" where True=Valid, False=Invalid
    key_padding_mask = torch.zeros((config.batch_size, config.q_sequence_length), dtype=torch.bool, device=device)

    # Batch 0: Valid 0..9 (length 10)
    key_padding_mask[0, :10] = True

    # Batch 1: Valid 0..15 (length 16)
    key_padding_mask[1, :16] = True

    out_ref, _ = attention_ref(
        q_ref, k_ref, v_ref, key_padding_mask=key_padding_mask, query_padding_mask=key_padding_mask, causal=True
    )

    # Compare
    # Batch 0: 10..15 are padding
    out_ort[0, 10:] = 0
    out_ref[0, 10:] = 0

    # Reshape ref to match ORT
    out_ref = out_ref.reshape(config.batch_size, config.q_sequence_length, -1)

    # Debugging
    diff = (out_ort - out_ref).abs()
    max_diff = diff.max()
    # Check Batch 0
    b0_diff = diff[0].max()
    # Check Batch 1
    b1_diff = diff[1].max()

    if not torch.allclose(out_ort, out_ref, rtol=1e-2, atol=1e-2):
        msg = f"Mismatch! Max Diff: {max_diff}, Batch 0 Max: {b0_diff}, Batch 1 Max: {b1_diff}\n"
        raise AssertionError(msg)

    torch.testing.assert_close(out_ort, out_ref, rtol=1e-2, atol=1e-2)


# #################################################################################################
#  Test Utilities
# #################################################################################################


def print_diff_statistics(diff_tensor: torch.Tensor, prefix: str = ""):
    """
    Print percentile statistics (75%, 95%, 99%) for a difference tensor.
    This helps assess parity quality beyond just max difference.

    Args:
        diff_tensor: Tensor containing absolute differences between expected and actual outputs.
        prefix: Optional prefix string for the output message.
    """
    if not enable_debug_print:
        return

    diff_flat = diff_tensor.flatten().float()
    if diff_flat.numel() == 0:
        print(f"{prefix}Diff statistics: empty tensor")
        return

    # Compute percentiles
    sorted_diff, _ = torch.sort(diff_flat)
    n = sorted_diff.numel()

    p75_idx = min(int(n * 0.75), n - 1)
    p90_idx = min(int(n * 0.90), n - 1)
    p95_idx = min(int(n * 0.95), n - 1)
    p99_idx = min(int(n * 0.99), n - 1)
    p999_idx = min(int(n * 0.999), n - 1)

    p75 = sorted_diff[p75_idx].item()
    p90 = sorted_diff[p90_idx].item()
    p95 = sorted_diff[p95_idx].item()
    p99 = sorted_diff[p99_idx].item()
    p999 = sorted_diff[p999_idx].item()
    max_val = sorted_diff[-1].item()
    mean_val = diff_flat.mean().item()

    print(
        f"{prefix} Diff stats - mean: {mean_val:.6f}, p75: {p75:.6f}, p90: {p90:.6f}, p95: {p95:.6f}, p99: {p99:.6f}, p999: {p999:.6f}, max: {max_val:.6f}"
    )


# #################################################################################################
#  Test Case Generators
# #################################################################################################


def get_cuda_rotary_options():
    return [(False, False), (True, False), (True, True)]


def get_cpu_rotary_options():
    return [(False, False), (True, False), (True, True)]


def get_softmax_options(allow_head_sink: bool = True):
    options = [(False, False), (False, True), (True, False)]
    if not allow_head_sink:
        options = [opt for opt in options if not opt[1]]
    return options


def gqa_cuda_prompt_test_cases(allow_head_sink: bool = True, allow_local: bool = True):
    batches = [3, 1, 5]
    seqs = [(35, 35), (1, 1), (64, 64), (128, 128), (240, 240), (2000, 2000)]
    heads = [(6, 3), (3, 1), (32, 8)]
    h_sizes = [128] if quick_build else [128, 32, 64, 80, 160, 256]
    smmoth_softmax__head_sink = get_softmax_options(allow_head_sink)

    rotary_opts = list(get_cuda_rotary_options())
    packed_opts = [False, True]
    share_buffer_opts = [True, False]
    softcap_opts = [0.0, 50.0]

    # Use new strategy for both modes: iterate over key code path parameters
    # The difference between modes is the number of head_sizes tested
    # Pipeline mode: h_sizes[:1] = [128] -> 12 combinations (fast)
    # Comprehensive mode: all h_sizes -> 40+ combinations (thorough)
    h_sizes_to_test = h_sizes[:1] if pipeline_mode else h_sizes

    combo_index = 0
    for h in h_sizes_to_test:
        for packed in packed_opts:
            for rotary, rotary_interleaved in rotary_opts:
                # Skip invalid: rotary requires head_size divisible by 16
                if rotary and h % 16 > 0:
                    continue

                for share_buffer in share_buffer_opts:
                    # Rotate secondary parameters
                    b = batches[combo_index % len(batches)]
                    sq, skv = seqs[combo_index % len(seqs)]
                    n, n2 = heads[combo_index % len(heads)]
                    lws_opts = [-1, max(1, skv // 2)] if allow_local else [-1]
                    lws = lws_opts[combo_index % len(lws_opts)]
                    softcap = softcap_opts[combo_index % len(softcap_opts)]
                    use_smooth_softmax, has_head_sink = smmoth_softmax__head_sink[
                        combo_index % len(smmoth_softmax__head_sink)
                    ]
                    has_position_ids = False if pipeline_mode else combo_index % 2 == 0

                    combo_index += 1

                    if softcap > 0 and (use_smooth_softmax or has_head_sink):
                        continue

                    config = GQAConfig(
                        batch_size=b,
                        q_sequence_length=sq,
                        kv_sequence_length=skv,
                        past_kv_sequence_length=0,
                        buffer_sequence_length=sq + skv + 8,
                        num_heads=n,
                        kv_num_heads=n2,
                        head_size=h,
                        local_window_size=lws,
                        rotary=rotary,
                        rotary_interleaved=rotary_interleaved,
                        packed=packed,
                        share_buffer=share_buffer,
                        softcap=softcap,
                        use_smooth_softmax=use_smooth_softmax,
                        has_head_sink=has_head_sink,
                        has_position_ids=has_position_ids,
                    )
                    name = f"b{b}_sq{sq}_skv{skv}_nh{n}_{n2}_h{h}_w{lws}_rot{rotary}{rotary_interleaved}_pkd{packed}_sb{share_buffer}_sc{softcap}_sm{use_smooth_softmax}_{has_head_sink}_pid{has_position_ids}"
                    yield name, config


def gqa_cuda_past_test_cases(
    allow_head_sink: bool = True, allow_local: bool = True, enforce_share_buffer: bool = False
):
    batches = [2, 1, 3]
    # s: new sequence length, s2: past sequence length``
    seqs = [(1, 1), (1, 128), (1, 2048), (1, 5000)]
    subsequent_prompt_seqs = [(3, 256)]
    heads = [(32, 8), (6, 3), (9, 9)]
    h_sizes = [128] if quick_build else [128, 40, 64, 80, 256]
    smmoth_softmax__head_sink = get_softmax_options(allow_head_sink)

    rotary_opts = list(get_cuda_rotary_options())
    packed_opts = [False, True]
    # For past test: pipeline tests share_buffer=True only, comprehensive tests both
    share_buffer_opts = [True] if pipeline_mode or enforce_share_buffer else [True, False]
    softcap_opts = [0.0, 50.0]

    # Use new strategy for both modes: iterate over key code path parameters
    # The difference between modes is the number of head_sizes tested
    # Pipeline mode: h_sizes[:1] = [128] -> 6 combinations (share_buffer=[True] only)
    # Comprehensive mode: all h_sizes -> 36+ combinations
    h_sizes_to_test = h_sizes[:1] if pipeline_mode else h_sizes
    all_seqs = seqs + subsequent_prompt_seqs

    combo_index = 0
    for h in h_sizes_to_test:
        for packed in packed_opts:
            for rotary, rotary_interleaved in rotary_opts:
                # Skip invalid: rotary requires head_size divisible by 16
                if rotary and h % 16 > 0:
                    continue

                for share_buffer in share_buffer_opts:
                    # Rotate secondary parameters
                    b = batches[combo_index % len(batches)]
                    s, s2 = all_seqs[combo_index % len(all_seqs)]

                    # Skip subsequent prompt for batch > 1
                    if s > 1 and b > 1:
                        b = 1  # Force batch=1 for subsequent prompt

                    n, n2 = heads[combo_index % len(heads)]
                    lws_opts = [-1, max(1, s2 // 2)] if allow_local else [-1]
                    lws = lws_opts[combo_index % len(lws_opts)]
                    softcap = softcap_opts[combo_index % len(softcap_opts)]
                    use_smooth_softmax, has_head_sink = smmoth_softmax__head_sink[
                        combo_index % len(smmoth_softmax__head_sink)
                    ]
                    has_position_ids = False if pipeline_mode else s > 1

                    combo_index += 1

                    if softcap > 0 and (use_smooth_softmax or has_head_sink):
                        continue

                    config = GQAConfig(
                        batch_size=b,
                        q_sequence_length=s,
                        kv_sequence_length=s,
                        past_kv_sequence_length=s2,
                        buffer_sequence_length=s + s2 + 8,
                        num_heads=n,
                        kv_num_heads=n2,
                        head_size=h,
                        local_window_size=lws,
                        rotary=rotary,
                        rotary_interleaved=rotary_interleaved,
                        packed=packed,
                        share_buffer=share_buffer,
                        softcap=softcap,
                        use_smooth_softmax=use_smooth_softmax,
                        has_head_sink=has_head_sink,
                        has_position_ids=has_position_ids,
                    )
                    name = f"b{b}_s{s}_{s2}_nh{n}_{n2}_h{h}_w{lws}_rot{rotary}{rotary_interleaved}_pkd{packed}_sb{share_buffer}_sc{softcap}_sm{use_smooth_softmax}_{has_head_sink}_pid{has_position_ids}"
                    yield name, config


def gqa_cuda_attention_bias_test_cases(is_past: bool):
    """Focused cases for the attention_bias input. Dispatch must route these away from
    the bias-incapable fused paths (flash/XQA/cuDNN), so no kernel-pinning env vars are
    needed. Covers packed/unpacked QKV, shared/separate KV buffer, rotary, odd head
    sizes (unfused supports any head_size) and a subsequent multi-token prompt."""
    if is_past:
        # (batch, new_seq, past_seq, num_heads, kv_num_heads, head_size, packed, share_buffer,
        #  rotary, per_head_bias)
        cases = [
            (2, 1, 128, 32, 8, 128, False, True, False, False),
            (1, 1, 2048, 6, 3, 128, True, True, True, False),
            (3, 1, 500, 9, 9, 80, False, False, False, False),
            (1, 3, 256, 6, 3, 128, True, True, False, False),  # subsequent prompt
            (2, 1, 128, 6, 3, 40, False, True, False, False),  # odd head size
            (2, 1, 128, 32, 8, 128, False, True, False, True),  # per-head bias (dim 1 == num_heads)
        ]
        cases = [(*c, False) for c in cases] + [
            (3, 1, 500, 9, 9, 80, False, False, False, False, True),  # batch-broadcast bias (dim 0 == 1)
            (2, 1, 128, 6, 3, 40, False, True, False, False, True),  # batch-broadcast, shared buffer
        ]
        for b, s, s2, n, n2, h, packed, share_buffer, rotary, per_head, bcast0 in cases:
            # The past-parity harness compares the full present buffer; without buffer
            # sharing the op emits exactly past+new, so the buffer must match that size.
            config = GQAConfig(
                batch_size=b,
                q_sequence_length=s,
                kv_sequence_length=s,
                past_kv_sequence_length=s2,
                buffer_sequence_length=s + s2 + (8 if share_buffer else 0),
                num_heads=n,
                kv_num_heads=n2,
                head_size=h,
                rotary=rotary,
                packed=packed,
                share_buffer=share_buffer,
                has_attention_bias=True,
                attention_bias_per_head=per_head,
                attention_bias_broadcast_dim_0=bcast0,
            )
            name = (
                f"bias_b{b}_s{s}_{s2}_nh{n}_{n2}_h{h}_pkd{packed}_sb{share_buffer}_rot{rotary}_ph{per_head}_bc0{bcast0}"
            )
            yield name, config
    else:
        # (batch, seq, num_heads, kv_num_heads, head_size, packed, share_buffer, rotary,
        #  bias_broadcast_dim_0, per_head_bias)
        cases = [
            (2, 127, 6, 3, 128, False, True, False, False, False),
            (1, 500, 32, 8, 128, True, True, True, False, False),
            (3, 64, 9, 9, 80, False, False, False, False, False),
            (2, 127, 6, 3, 40, True, True, False, False, False),  # odd head size
            (3, 64, 9, 9, 80, False, False, False, True, False),  # batch-broadcast bias (dim 0 == 1)
            (2, 127, 6, 3, 128, False, True, False, False, True),  # per-head bias (dim 1 == num_heads)
        ]
        for b, sq, n, n2, h, packed, share_buffer, rotary, bcast0, per_head in cases:
            config = GQAConfig(
                batch_size=b,
                q_sequence_length=sq,
                kv_sequence_length=sq,
                past_kv_sequence_length=0,
                buffer_sequence_length=sq + 8,
                num_heads=n,
                kv_num_heads=n2,
                head_size=h,
                rotary=rotary,
                packed=packed,
                share_buffer=share_buffer,
                has_attention_bias=True,
                attention_bias_broadcast_dim_0=bcast0,
                attention_bias_per_head=per_head,
            )
            name = f"bias_b{b}_sq{sq}_nh{n}_{n2}_h{h}_pkd{packed}_sb{share_buffer}_rot{rotary}_bc0{bcast0}_ph{per_head}"
            yield name, config


def gqa_cuda_quantized_test_cases(is_past: bool):
    base_cases = (
        gqa_cuda_past_test_cases(allow_local=True, enforce_share_buffer=True)
        if is_past
        else gqa_cuda_prompt_test_cases(allow_local=True)
    )

    kv_types = ["int8"]
    if has_int4_kv_cache:
        kv_types.append("int4")
    if has_fp8_kv_cache:
        kv_types.append("fp8")

    for name, config in base_cases:
        for kv_type in kv_types:
            for quant_mode in ["PER_TENSOR", "PER_CHANNEL"]:
                share_scales_options = [False]
                if quant_mode == "PER_TENSOR" and kv_type == "int8":
                    share_scales_options = [True]

                for share_scales in share_scales_options:
                    q_config = deepcopy(config)
                    q_config.k_quant_type = quant_mode
                    q_config.v_quant_type = quant_mode
                    q_config.kv_cache_type = kv_type
                    q_config.share_kv_scale = share_scales

                    if kv_type == "int4":
                        if q_config.head_size % 2 != 0:
                            continue
                        q_config.kv_cache_bit_width = 4
                    elif kv_type == "int8":
                        q_config.kv_cache_bit_width = 8
                    elif kv_type == "fp8":
                        q_config.kv_cache_bit_width = 8

                    q_name = f"{name}_quant_{kv_type}_{quant_mode}"
                    if share_scales:
                        q_name += "_shared"
                    yield q_name, q_config


# #################################################################################################
#  Unit Test Classes
# #################################################################################################


def has_cuda_provider():
    return get_cuda_provider_name() is not None


def has_cuda_device(min_capability: int = 80):
    if not has_cuda_provider() or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor >= min_capability


def has_flash_attention(bf16=False):
    if not has_cuda_device(80):
        return False
    if bf16:
        return torch.cuda.is_bf16_supported()
    return True


def has_xqa():
    # The XQA decode kernels require Ampere (SM 8.0) or newer.
    return has_cuda_device(80)


def has_fp8_xqa():
    # FP8 XQA kernels require Hopper (SM 8.9) or newer.
    return has_cuda_device(89)


rtol = {
    "fp16": 5e-3,
    "bf16": 5e-2,
    "int8_fp16": 5e-2,
    "int4_fp16": 5e-2,
    "int8_bf16": 5e-2,
    "int4_bf16": 5e-2,
    "fp8_fp16": 5e-2,
    "fp8_bf16": 5e-2,
}
atol = {
    "fp16": 5e-3,
    "bf16": 1e-2,
    "int8_fp16": 1e-1,
    "int4_fp16": 1e-1,
    "int8_bf16": 2e-1,
    "int4_bf16": 2e-1,
    "fp8_fp16": 1e-1,
    "fp8_bf16": 2e-1,
}


def has_quantized_kv_cache():
    return version.parse(ort_version) >= version.parse("1.25.0")


@unittest.skipIf(not has_flash_attention(), "Flash Attention is not available, skipping tests.")
class TestFlashGQA(unittest.TestCase):
    def tearDown(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_cuda_prompt_test_cases())
    def test_gqa_prompt_flash_attention(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    def test_gqa_prompt_feature_interactions(self):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=4,
            kv_sequence_length=4,
            buffer_sequence_length=12,
            num_heads=4,
            kv_num_heads=2,
            head_size=64,
            rotary=True,
            rotary_interleaved=True,
            softcap=2.0,
            has_attention_bias=True,
            attention_bias_per_head=True,
            has_qk_norm=True,
            share_buffer=True,
        )

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    def test_gqa_prompt_bidirectional_attention_bias_broadcast(self):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=4,
            kv_sequence_length=4,
            buffer_sequence_length=12,
            num_heads=4,
            kv_num_heads=2,
            head_size=64,
            rotary=True,
            has_attention_bias=True,
            attention_bias_broadcast_dim_0=True,
            attention_bias_per_head=False,
            share_buffer=True,
        )

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=False,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    def test_gqa_decode_rotary_head_sink_softcap_qk_norm_batch(self):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=63,
            buffer_sequence_length=72,
            num_heads=8,
            kv_num_heads=2,
            head_size=64,
            rotary=True,
            softcap=2.0,
            has_head_sink=True,
            has_qk_norm=True,
            share_buffer=True,
        )

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    def test_gqa_decode_bidirectional(self):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=2,
            kv_sequence_length=2,
            past_kv_sequence_length=4,
            buffer_sequence_length=8,
            num_heads=4,
            kv_num_heads=2,
            head_size=64,
            share_buffer=True,
        )

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=False,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    @unittest.skipUnless(has_quantized_kv_cache(), "Quantized KV cache is not available")
    def test_gqa_decode_rotary_quantized_head_sink_batch(self):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=63,
            buffer_sequence_length=72,
            num_heads=8,
            kv_num_heads=2,
            head_size=64,
            rotary=True,
            has_head_sink=True,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_CHANNEL",
            kv_cache_type="int8",
            kv_cache_bit_width=8,
            share_buffer=True,
        )

        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch.float16,
            ort_type=TensorProto.FLOAT16,
            causal=True,
            rtol=rtol["int8_fp16"],
            atol=atol["int8_fp16"],
        )

    @parameterized.expand(gqa_cuda_past_test_cases())
    def test_gqa_past_flash_attention(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )


@unittest.skipIf(not has_cuda_device(53), "Quantized bidirectional GQA requires a CUDA GPU, skipping tests.")
@unittest.skipUnless(has_quantized_kv_cache(), "Quantized KV cache is not available")
class TestQuantizedBidirectionalGQA(unittest.TestCase):
    @staticmethod
    def _config():
        return GQAConfig(
            batch_size=1,
            q_sequence_length=2,
            kv_sequence_length=2,
            past_kv_sequence_length=4,
            buffer_sequence_length=8,
            num_heads=4,
            kv_num_heads=2,
            head_size=64,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_TENSOR",
            kv_cache_type="int8",
            kv_cache_bit_width=8,
            share_buffer=True,
        )

    @unittest.skipIf(not has_flash_attention(), "Flash Attention is not available")
    def test_gqa_past_flash_attention(self):
        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=self._config(),
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=False,
                rtol=rtol["int8_fp16"],
                atol=atol["int8_fp16"],
            )

    def test_gqa_past_without_supported_backend(self):
        with (
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "1"),
            self.assertRaisesRegex(Exception, "No available GroupQueryAttention kernel supports"),
        ):
            parity_check_gqa_past(
                config=self._config(),
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=False,
                rtol=rtol["int8_fp16"],
                atol=atol["int8_fp16"],
            )


@unittest.skipIf(not has_flash_attention(bf16=True), "Flash Attention is not available, skipping tests.")
class TestFlashGQABF16(unittest.TestCase):
    def tearDown(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_cuda_prompt_test_cases())
    def test_gqa_prompt_flash_attention_bf16(self, name, config):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BFloat16 not supported on this device")

        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        config.kv_cache_type = "bfloat16"
        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.bfloat16,
                ort_type=TensorProto.BFLOAT16,
                causal=True,
                rtol=rtol["bf16"],
                atol=atol["bf16"],
            )

    @parameterized.expand(gqa_cuda_past_test_cases())
    def test_gqa_past_flash_attention_bf16(self, name, config):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BFloat16 not supported on this device")

        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        config.kv_cache_type = "bfloat16"
        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.bfloat16,
                ort_type=TensorProto.BFLOAT16,
                causal=True,
                rtol=rtol["bf16"],
                atol=atol["bf16"],
            )


def gqa_qk_norm_test_cases(is_past: bool):
    """Configs exercising the fused per-head Q/K RMSNorm (QK-Norm) prologue before RoPE."""
    head_sizes = [64, 128]
    head_groups = [(8, 2), (4, 4)]
    rotary_opts = [(False, False), (True, False), (True, True)]
    packed_opts = [False, True]
    idx = 0
    for h in head_sizes:
        for n, n2 in head_groups:
            for rotary, interleaved in rotary_opts:
                if rotary and h % 16 != 0:
                    continue
                packed = packed_opts[idx % len(packed_opts)]
                idx += 1
                if is_past:
                    b, s, s2 = 2, 1, 127
                    config = GQAConfig(
                        batch_size=b,
                        q_sequence_length=s,
                        kv_sequence_length=s,
                        past_kv_sequence_length=s2,
                        buffer_sequence_length=s + s2 + 8,
                        num_heads=n,
                        kv_num_heads=n2,
                        head_size=h,
                        rotary=rotary,
                        rotary_interleaved=interleaved,
                        packed=packed,
                        share_buffer=True,
                        has_qk_norm=True,
                    )
                else:
                    b, s = 2, 64
                    config = GQAConfig(
                        batch_size=b,
                        q_sequence_length=s,
                        kv_sequence_length=s,
                        buffer_sequence_length=s + 8,
                        num_heads=n,
                        kv_num_heads=n2,
                        head_size=h,
                        rotary=rotary,
                        rotary_interleaved=interleaved,
                        packed=packed,
                        share_buffer=True,
                        has_qk_norm=True,
                    )
                name = f"{'past' if is_past else 'prompt'}_b{b}_nh{n}_{n2}_h{h}_rot{rotary}{interleaved}_pkd{packed}"
                yield name, config


@unittest.skipIf(not has_cuda_device(80), "CUDA GQA QK-Norm requires Ampere or higher GPU, skipping tests.")
class TestGQAQKNorm(unittest.TestCase):
    def tearDown(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_qk_norm_test_cases(is_past=False))
    def test_gqa_qk_norm_prompt(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    @parameterized.expand(gqa_qk_norm_test_cases(is_past=True))
    def test_gqa_qk_norm_past(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    def test_gqa_qk_norm_past_xqa(self):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=127,
            buffer_sequence_length=136,
            num_heads=32,
            kv_num_heads=8,
            head_size=128,
            rotary=True,
            rotary_interleaved=False,
            packed=False,
            share_buffer=True,
            has_qk_norm=True,
        )

        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch.float16,
            ort_type=TensorProto.FLOAT16,
            causal=True,
            rtol=rtol["fp16"],
            atol=atol["fp16"],
        )

    def test_gqa_qk_norm_past_shared_kv(self):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=0,
            past_kv_sequence_length=127,
            buffer_sequence_length=135,
            num_heads=8,
            kv_num_heads=2,
            head_size=64,
            rotary=False,
            packed=False,
            share_buffer=True,
            has_qk_norm=True,
        )

        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch.float16,
            ort_type=TensorProto.FLOAT16,
            causal=True,
            rtol=rtol["fp16"],
            atol=atol["fp16"],
        )

    def test_gqa_qk_norm_past_xqa_bf16(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BFloat16 not supported on this device")

        config = GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=127,
            buffer_sequence_length=136,
            num_heads=32,
            kv_num_heads=8,
            head_size=128,
            rotary=True,
            rotary_interleaved=False,
            packed=False,
            share_buffer=True,
            has_qk_norm=True,
        )
        config.kv_cache_type = "bfloat16"

        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch.bfloat16,
            ort_type=TensorProto.BFLOAT16,
            causal=True,
            rtol=rtol["bf16"],
            atol=atol["bf16"],
        )

    @parameterized.expand(gqa_qk_norm_test_cases(is_past=True))
    def test_gqa_qk_norm_past_bf16(self, name, config):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BFloat16 not supported on this device")

        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        config.kv_cache_type = "bfloat16"
        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.bfloat16,
                ort_type=TensorProto.BFLOAT16,
                causal=True,
                rtol=rtol["bf16"],
                atol=atol["bf16"],
            )


@unittest.skipIf(not has_flash_attention(), "Flash Attention is not available, skipping tests.")
@unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV Cache is not available, skipping tests.")
class TestFlashGQABF16QuantizedKV(unittest.TestCase):
    def manual_seed(self):
        # Reset random seeds before each test to ensure test isolation
        torch.manual_seed(0)
        random.seed(69)
        numpy.random.seed(42)

    def setUp(self):
        self.manual_seed()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def tearDown(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_cuda_quantized_test_cases(is_past=False))
    def test_gqa_quantized_prompt_bf16(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        self.manual_seed()

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.bfloat16,
                ort_type=TensorProto.BFLOAT16,
                causal=True,
                rtol=rtol[f"{config.kv_cache_type}_bf16"],
                atol=atol[f"{config.kv_cache_type}_bf16"],
            )

    @parameterized.expand(gqa_cuda_quantized_test_cases(is_past=True))
    def test_gqa_quantized_past_bf16(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        self.manual_seed()

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.bfloat16,
                ort_type=TensorProto.BFLOAT16,
                causal=True,
                rtol=rtol[f"{config.kv_cache_type}_bf16"],
                atol=atol[f"{config.kv_cache_type}_bf16"],
            )


@unittest.skipIf(not has_cuda_device(53), "Memory Efficient Attention is not available, skipping tests.")
class TestMemoryEfficientGQA(unittest.TestCase):
    @parameterized.expand(gqa_cuda_prompt_test_cases(allow_head_sink=False))
    def test_gqa_prompt_memory_efficient(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "1"):
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    @parameterized.expand(gqa_cuda_past_test_cases(allow_head_sink=False))
    def test_gqa_past_memory_efficient(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "1"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )


@unittest.skipIf(not has_cuda_device(80), "BF16 requires Ampere or higher GPU, skipping tests.")
class TestBF16MemoryEfficientGQA(unittest.TestCase):
    @parameterized.expand(gqa_cuda_past_test_cases(allow_head_sink=False))
    def test_gqa_past_memory_efficient_bf16(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "1"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.bfloat16,
                ort_type=TensorProto.BFLOAT16,
                causal=True,
                rtol=rtol["bf16"],
                atol=atol["bf16"],
            )


@unittest.skipIf(not has_cuda_device(53), "attention_bias CUDA parity tests require a CUDA GPU, skipping tests.")
class TestGQAAttentionBias(unittest.TestCase):
    """Parity for the optional attention_bias input (CUDA). No kernel-pinning env vars:
    bias-aware dispatch itself must route to a bias-capable path."""

    @parameterized.expand(gqa_cuda_attention_bias_test_cases(is_past=False))
    def test_gqa_prompt_attention_bias(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        parity_check_gqa_prompt(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch.float16,
            ort_type=TensorProto.FLOAT16,
            causal=True,
            rtol=rtol["fp16"],
            atol=atol["fp16"],
        )

    @parameterized.expand(gqa_cuda_attention_bias_test_cases(is_past=True))
    def test_gqa_past_attention_bias(self, name, config):
        if enable_debug_print:
            print("-" * 20)
            print(f"test_case: {name}\n{config}")

        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch.float16,
            ort_type=TensorProto.FLOAT16,
            causal=True,
            rtol=rtol["fp16"],
            atol=atol["fp16"],
        )

    def test_windowed_cache_attention_bias_is_rejected(self):
        config = GQAConfig(
            batch_size=1,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=128,
            buffer_sequence_length=129,
            num_heads=8,
            kv_num_heads=2,
            head_size=64,
            local_window_size=128,
            share_buffer=True,
            sliding_window_cache=1,
            has_attention_bias=True,
            attention_bias_per_head=True,
        )

        with self.assertRaisesRegex(Exception, "attention_bias with sliding_window_cache"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )


@unittest.skipIf(not has_flash_attention(), "Flash Attention is not available, skipping tests.")
class TestFlashGQAPaddingPrompt(unittest.TestCase):
    def test_gqa_padding_prompt_flash_attention(self):
        if enable_debug_print:
            print("-" * 20)
            print("test_case: test_gqa_padding_prompt_flash_attention")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_test_gqa_padding_prompt()


@unittest.skipIf(not has_cuda_device(53), "Memory Efficient Attention is not available, skipping tests.")
class TestMemoryEfficientGQAPaddingPrompt(unittest.TestCase):
    def test_gqa_padding_prompt_memory_efficient_attention(self):
        if enable_debug_print:
            print("-" * 20)
            print("test_case: test_gqa_padding_prompt_memory_efficient_attention")

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "1"):
            parity_test_gqa_padding_prompt()


# #################################################################################################
# Fused Kernel Parity Tests (ORT_DISABLE_FUSED_KV and ORT_DISABLE_FLASH_DECODE)
# #################################################################################################


def fused_kernel_test_cases():
    """Test cases specifically for fused vs unfused kernel parity."""
    configs = [
        # Decoding with RoPE and shared buffer
        GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=1,
            num_heads=16,
            kv_num_heads=4,
            head_size=128,
            past_kv_sequence_length=128,
            buffer_sequence_length=256,
            rotary=True,
            packed=False,
            share_buffer=True,
        ),
        # Packed QKV decoding with RoPE
        GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=1,
            num_heads=8,
            kv_num_heads=2,
            head_size=128,
            past_kv_sequence_length=64,
            buffer_sequence_length=128,
            rotary=True,
            packed=True,
            share_buffer=True,
        ),
        # Subsequent prompt with RoPE
        GQAConfig(
            batch_size=1,
            q_sequence_length=4,
            kv_sequence_length=4,
            num_heads=8,
            kv_num_heads=4,
            head_size=128,
            past_kv_sequence_length=32,
            buffer_sequence_length=64,
            rotary=True,
            packed=False,
            share_buffer=True,
        ),
    ]
    for i, config in enumerate(configs):
        yield f"fused_config_{i}", config


@unittest.skipIf(not has_flash_attention(), "Flash Attention is not available, skipping tests.")
class TestFlashDecodeMultiTokenParity(unittest.TestCase):
    def test_shared_buffer_multitoken_decode_matches_flash_attention(self):
        device = "cuda"
        torch_type = torch.float16
        ort_type = TensorProto.FLOAT16

        config = GQAConfig(
            batch_size=1,
            q_sequence_length=4,
            kv_sequence_length=4,
            num_heads=16,
            kv_num_heads=2,
            head_size=128,
            past_kv_sequence_length=64,
            buffer_sequence_length=128,
            rotary=False,
            packed=False,
            share_buffer=True,
            softcap=0.0,
        )

        torch.manual_seed(123)
        std = 0.1
        q = (
            torch.randn(
                config.batch_size,
                config.q_sequence_length,
                config.num_heads,
                config.head_size,
                device=device,
                dtype=torch_type,
            )
            * std
        )
        k = (
            torch.randn(
                config.batch_size,
                config.kv_num_heads,
                config.buffer_sequence_length,
                config.head_size,
                device=device,
                dtype=torch_type,
            )
            * std
        )
        v = torch.randn_like(k) * std

        past_len = config.past_kv_sequence_length
        k[:, :, past_len:, :] = 0
        v[:, :, past_len:, :] = 0

        new_k = (
            torch.randn(
                config.batch_size,
                config.kv_sequence_length,
                config.kv_num_heads,
                config.head_size,
                device=device,
                dtype=torch_type,
            )
            * std
        )
        new_v = torch.randn_like(new_k) * std

        seqlens_k = torch.tensor([past_len + config.kv_sequence_length - 1], dtype=torch.int32, device=device)

        def run_once(disable_flash_decode: bool):
            with (
                scoped_env_var("ORT_ENABLE_XQA", "0"),
                scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
                scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
                scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1" if disable_flash_decode else "0"),
            ):
                out, present_k, present_v = gqa_past_func(
                    q=q,
                    k=k.clone(),
                    v=v.clone(),
                    config=config,
                    new_k=new_k,
                    new_v=new_v,
                    cos=None,
                    sin=None,
                    seqlens_k=seqlens_k,
                    position_ids=None,
                    attention_bias=None,
                    head_sink=None,
                    k_scale=None,
                    v_scale=None,
                    ep="CUDAExecutionProvider",
                    device=device,
                    share_buffer=True,
                    ort_type=ort_type,
                )
            return out, present_k, present_v

        out_fast, pk_fast, pv_fast = run_once(disable_flash_decode=False)
        out_ref, pk_ref, pv_ref = run_once(disable_flash_decode=True)

        numpy.testing.assert_allclose(
            out_fast.to(torch.float32).detach().cpu().numpy(),
            out_ref.to(torch.float32).detach().cpu().numpy(),
            rtol=2e-3,
            atol=2e-3,
        )

        valid_len = past_len + config.kv_sequence_length
        numpy.testing.assert_allclose(
            pk_fast[:, :, :valid_len, :].to(torch.float32).detach().cpu().numpy(),
            pk_ref[:, :, :valid_len, :].to(torch.float32).detach().cpu().numpy(),
            rtol=2e-3,
            atol=2e-3,
        )
        numpy.testing.assert_allclose(
            pv_fast[:, :, :valid_len, :].to(torch.float32).detach().cpu().numpy(),
            pv_ref[:, :, :valid_len, :].to(torch.float32).detach().cpu().numpy(),
            rtol=2e-3,
            atol=2e-3,
        )


def gqa_xqa_test_cases():
    # Decoding config (seq_len=1, share_buffer=True)
    # Testing different group sizes and query types
    for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
        for group_size in [4, 8, 16, 32]:
            for past_kv_sequence_length in [1, 4]:
                for rotary in [False, True]:
                    for packed in [False, True]:
                        for head_size in [256, 128, 64]:
                            kv_num_heads = 4
                            num_heads = kv_num_heads * group_size
                            config = GQAConfig(
                                batch_size=2,
                                q_sequence_length=1,
                                kv_sequence_length=1,
                                num_heads=num_heads,
                                kv_num_heads=kv_num_heads,
                                head_size=head_size,
                                past_kv_sequence_length=past_kv_sequence_length,
                                buffer_sequence_length=past_kv_sequence_length + 128,
                                rotary=rotary,
                                packed=packed,
                                share_buffer=True,
                                k_quant_type="PER_TENSOR",
                                v_quant_type="PER_TENSOR",
                                kv_cache_type="int8",
                                share_kv_scale=True,
                            )
                            type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                            rot_str = "rot" if rotary else "norot"
                            pkd_str = "pkd" if packed else "sep"
                            name = f"{type_str}_g_{group_size}_h{head_size}_past{past_kv_sequence_length}_{rot_str}_{pkd_str}"
                            yield name, config, torch_type, ort_type


@unittest.skipIf(not has_flash_attention(), "Flash Attention is not available, skipping tests.")
@unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV Cache is not available, skipping tests.")
class TestXQAQuantizedParity(unittest.TestCase):
    """Tests that verify fused kernels produce the same results as unfused kernels."""

    def setUp(self):
        # Force XQA on so the test is hermetic even if ORT_ENABLE_XQA=0 is set in the environment.
        self._prev_enable_xqa = os.environ.get("ORT_ENABLE_XQA")
        os.environ["ORT_ENABLE_XQA"] = "1"

    def tearDown(self):
        """Clear CUDA cache after each test to prevent memory corruption in batch runs."""
        if self._prev_enable_xqa is None:
            os.environ.pop("ORT_ENABLE_XQA", None)
        else:
            os.environ["ORT_ENABLE_XQA"] = self._prev_enable_xqa
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_xqa_test_cases())
    def test_xqa_quantized_parity(self, name, config, torch_type, ort_type):
        """Test XQA per-tensor INT8 quantized parity."""
        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch_type,
            ort_type=ort_type,
            causal=True,
            rtol=rtol["int8_bf16"] if torch_type == torch.bfloat16 else rtol["int8_fp16"],
            atol=atol["int8_bf16"] if torch_type == torch.bfloat16 else atol["int8_fp16"],
            std=0.1,
        )


def gqa_xqa_head_sink_test_cases():
    # Non-quantized global decode with a head_sink (attention sink) input.
    # These configs exercise the XQA attention-sink path added for GPT-OSS style models:
    # seq_len=1, shared KV buffer, no softcap, no local window, head_size in {64, 128},
    # and group_size in {1, 2, 4, 5, 8, 16, 32}.
    for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
        for group_size in [1, 4, 5, 8]:
            for head_size in [64, 128]:
                for rotary in [False, True]:
                    kv_num_heads = 4
                    num_heads = kv_num_heads * group_size
                    config = GQAConfig(
                        batch_size=2,
                        q_sequence_length=1,
                        kv_sequence_length=1,
                        num_heads=num_heads,
                        kv_num_heads=kv_num_heads,
                        head_size=head_size,
                        past_kv_sequence_length=4,
                        buffer_sequence_length=4 + 128,
                        rotary=rotary,
                        packed=False,
                        share_buffer=True,
                        has_head_sink=True,
                    )
                    type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                    rot_str = "rot" if rotary else "norot"
                    name = f"{type_str}_g{group_size}_h{head_size}_{rot_str}"
                    yield name, config, torch_type, ort_type


def gqa_xqa_head_sink_prepack_test_cases():
    # Same XQA attention-sink decode path as gqa_xqa_head_sink_test_cases(), but head_sink is baked
    # into the model as a constant initializer. This exercises GroupQueryAttention::PrePack, which
    # converts the constant head_sink once into the cached FP32 XQA buffer (use_prepacked_xqa_head_sink),
    # instead of the per-launch conversion scratch path used for runtime head_sink inputs.
    for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
        for group_size in [1, 4]:
            for rotary in [False, True]:
                kv_num_heads = 4
                num_heads = kv_num_heads * group_size
                config = GQAConfig(
                    batch_size=2,
                    q_sequence_length=1,
                    kv_sequence_length=1,
                    num_heads=num_heads,
                    kv_num_heads=kv_num_heads,
                    head_size=128,
                    past_kv_sequence_length=4,
                    buffer_sequence_length=4 + 128,
                    rotary=rotary,
                    packed=False,
                    share_buffer=True,
                    has_head_sink=True,
                    head_sink_as_initializer=True,
                )
                type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                rot_str = "rot" if rotary else "norot"
                name = f"{type_str}_g{group_size}_h128_{rot_str}_prepack"
                yield name, config, torch_type, ort_type


@unittest.skipIf(not has_xqa(), "XQA is not available, skipping tests.")
@unittest.skipIf(not has_flash_attention(), "Flash Attention is not available, skipping tests.")
class TestXQAHeadSinkParity(unittest.TestCase):
    """Verify the non-quantized XQA attention-sink (head_sink) decode path matches the reference."""

    def setUp(self):
        # XQA is enabled by default for fp16/bf16 (ORT_ENABLE_XQA defaults to 1).
        # Pop any override so we exercise the real default behavior.
        self._prev_enable_xqa = os.environ.pop("ORT_ENABLE_XQA", None)

    def tearDown(self):
        # Restore the environment so other tests run with the default XQA setting.
        if self._prev_enable_xqa is None:
            os.environ.pop("ORT_ENABLE_XQA", None)
        else:
            os.environ["ORT_ENABLE_XQA"] = self._prev_enable_xqa
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_xqa_head_sink_test_cases())
    def test_xqa_head_sink_parity(self, name, config, torch_type, ort_type):
        """Test XQA non-quantized parity with a head_sink (attention sink) input."""
        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch_type,
            ort_type=ort_type,
            causal=True,
            rtol=rtol["bf16"] if torch_type == torch.bfloat16 else rtol["fp16"],
            atol=atol["bf16"] if torch_type == torch.bfloat16 else atol["fp16"],
            std=0.1,
        )

    @parameterized.expand(gqa_xqa_head_sink_prepack_test_cases())
    def test_xqa_head_sink_prepack_parity(self, name, config, torch_type, ort_type):
        """Test XQA parity when head_sink is a constant initializer (exercises PrePack)."""
        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch_type,
            ort_type=ort_type,
            causal=True,
            rtol=rtol["bf16"] if torch_type == torch.bfloat16 else rtol["fp16"],
            atol=atol["bf16"] if torch_type == torch.bfloat16 else atol["fp16"],
            std=0.1,
        )


def gqa_xqa_sliding_window_test_cases():
    # Non-quantized sliding-window (local attention) decode through the XQA kernel.
    #
    # The XQA decode path now supports local_window_size > 0 on the non-quantized fp16/bf16
    # path (GPT-OSS style sliding-window layers). XQA selection requires: decode (q_seq=1),
    # a shared KV buffer, softcap==0, head_size in {64, 128, 256} and 64 % group_size == 0.
    #
    # Two window/past relationships are covered:
    #   past > window  -> the sliding mask drops the oldest keys (the new code path).
    #   past <= window -> the window spans the whole cache (parity with global attention).
    #   past + 1 == window -> the exact guard boundary (cacheSeqLen == slidingWinSize) that locks
    #                         down the kernel's `>` vs `>=` window comparison.
    # has_head_sink toggles the GPT-OSS attention-sink input, which composes with the window
    # in-kernel; both with and without a sink are exercised.
    for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
        for head_size in [64, 128]:
            for group_size in [4, 8]:
                for past_kv_sequence_length, local_window_size in [(512, 128), (64, 128), (127, 128)]:
                    for has_head_sink in [False, True]:
                        kv_num_heads = 4
                        num_heads = kv_num_heads * group_size
                        config = GQAConfig(
                            batch_size=2,
                            q_sequence_length=1,
                            kv_sequence_length=1,
                            num_heads=num_heads,
                            kv_num_heads=kv_num_heads,
                            head_size=head_size,
                            past_kv_sequence_length=past_kv_sequence_length,
                            buffer_sequence_length=past_kv_sequence_length + 128,
                            local_window_size=local_window_size,
                            rotary=True,
                            rotary_interleaved=False,
                            packed=False,
                            share_buffer=True,
                            has_head_sink=has_head_sink,
                        )
                        type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                        sink_str = "sink" if has_head_sink else "nosink"
                        win_str = f"past{past_kv_sequence_length}_win{local_window_size}"
                        name = f"{type_str}_g{group_size}_h{head_size}_{win_str}_{sink_str}"
                        yield name, config, torch_type, ort_type


@unittest.skipIf(not has_xqa(), "XQA is not available, skipping tests.")
class TestXQASlidingWindowParity(unittest.TestCase):
    """Verify the non-quantized XQA sliding-window (local attention) decode path matches the reference."""

    def setUp(self):
        # Force XQA on so the test is hermetic even if ORT_ENABLE_XQA=0 is set in the environment.
        self._prev_enable_xqa = os.environ.get("ORT_ENABLE_XQA")
        os.environ["ORT_ENABLE_XQA"] = "1"

    def tearDown(self):
        """Clear CUDA cache after each test to prevent memory corruption in batch runs."""
        if self._prev_enable_xqa is None:
            os.environ.pop("ORT_ENABLE_XQA", None)
        else:
            os.environ["ORT_ENABLE_XQA"] = self._prev_enable_xqa
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_xqa_sliding_window_test_cases())
    def test_xqa_sliding_window_parity(self, name, config, torch_type, ort_type):
        """Test XQA non-quantized parity with a sliding (local) attention window."""

        def run_parity_check():
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=rtol["bf16"] if torch_type == torch.bfloat16 else rtol["fp16"],
                atol=atol["bf16"] if torch_type == torch.bfloat16 else atol["fp16"],
                std=0.1,
            )

        # XQA is enabled by default for fp16/bf16, so no head_sink input is required to select it.
        self.assertEqual("XQA", get_sdpa_kernel_from_debug_info(run_parity_check))


def gqa_xqa_quantized_sliding_window_test_cases():
    # Quantized (INT8 / FP8) sliding-window (local attention) decode through the XQA kernel.
    #
    # The XQA decode path now supports local_window_size > 0 on the quantized KV-cache paths as
    # well. Quantized XQA selection requires: decode (q_seq=1), a shared KV buffer, supported
    # head_size and group_size combinations for the active kernel configuration. Attention sinks
    # are covered separately by
    # gqa_xqa_quantized_head_sink_test_cases(), so no head_sink here.
    #
    # Two window/past relationships are covered:
    #   past > window  -> the sliding mask drops the oldest keys (the new code path).
    #   past <= window -> the window spans the whole cache (parity with global attention).
    #   past + 1 == window -> the exact guard boundary (cacheSeqLen == slidingWinSize).
    kv_cache_types = ["int8"]
    if has_fp8_kv_cache and has_fp8_xqa():
        kv_cache_types.append("fp8")
    for kv_cache_type in kv_cache_types:
        for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
            for head_size in [64, 128]:
                for group_size in [4, 8]:
                    for past_kv_sequence_length, local_window_size in [(512, 128), (64, 128), (127, 128)]:
                        kv_num_heads = 4
                        num_heads = kv_num_heads * group_size
                        config = GQAConfig(
                            batch_size=2,
                            q_sequence_length=1,
                            kv_sequence_length=1,
                            num_heads=num_heads,
                            kv_num_heads=kv_num_heads,
                            head_size=head_size,
                            past_kv_sequence_length=past_kv_sequence_length,
                            buffer_sequence_length=past_kv_sequence_length + 128,
                            local_window_size=local_window_size,
                            rotary=True,
                            rotary_interleaved=False,
                            packed=False,
                            share_buffer=True,
                            k_quant_type="PER_TENSOR",
                            v_quant_type="PER_TENSOR",
                            kv_cache_type=kv_cache_type,
                            share_kv_scale=True,
                        )
                        type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                        win_str = f"past{past_kv_sequence_length}_win{local_window_size}"
                        name = f"{kv_cache_type}_{type_str}_g{group_size}_h{head_size}_{win_str}"
                        yield name, config, torch_type, ort_type


@unittest.skipIf(not has_xqa(), "XQA is not available, skipping tests.")
@unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV Cache is not available, skipping tests.")
class TestXQAQuantizedSlidingWindowParity(unittest.TestCase):
    """Verify the quantized (INT8/FP8) XQA sliding-window (local attention) decode path matches the reference."""

    def setUp(self):
        # Force XQA on so the test is hermetic even if ORT_ENABLE_XQA=0 is set in the environment.
        self._prev_enable_xqa = os.environ.get("ORT_ENABLE_XQA")
        os.environ["ORT_ENABLE_XQA"] = "1"

    def tearDown(self):
        """Clear CUDA cache after each test to prevent memory corruption in batch runs."""
        if self._prev_enable_xqa is None:
            os.environ.pop("ORT_ENABLE_XQA", None)
        else:
            os.environ["ORT_ENABLE_XQA"] = self._prev_enable_xqa
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_xqa_quantized_sliding_window_test_cases())
    def test_xqa_quantized_sliding_window_parity(self, name, config, torch_type, ort_type):
        """Test XQA quantized parity with a sliding (local) attention window."""
        type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
        rtol_key = f"{config.kv_cache_type}_{type_str}"

        def run_parity_check():
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=rtol[rtol_key],
                atol=atol[rtol_key],
                std=0.1,
            )

        # XQA is enabled by default for fp16/bf16, so the quantized sliding-window path is selected.
        self.assertEqual("XQA", get_sdpa_kernel_from_debug_info(run_parity_check))


def gqa_xqa_quantized_head_sink_test_cases():
    # Quantized (INT8 / FP8) decode with an attention sink (head_sink / smooth softmax) through
    # the XQA kernel -- the GPT-OSS style configuration.
    #
    # The sink term is folded into the softmax row sum by the same kernel code used on the
    # non-quantized path, and the KV dequant scale is applied to the QK scores before the row
    # max/sum are computed, so the sink and the scores live in the same dequantized domain.
    #
    # Coverage:
    #   local_window_size == -1 -> global attention with a sink.
    #   local_window_size > 0 with past > window -> sliding window composed with a sink.
    #   past_kv_sequence_length 512 also forces the multi-block (Flash Decoding) reduction, where
    #   the sink is added to the merged row sum instead of the per-CTA row sum.
    #   head_sink_as_initializer toggles the PrePack'd FP32 sink buffer vs. the per-launch
    #   conversion scratch path.
    kv_cache_types = ["int8"]
    if has_fp8_kv_cache:
        kv_cache_types.append("fp8")
    for kv_cache_type in kv_cache_types:
        for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
            for head_size in [64, 128]:
                for group_size in [4, 8]:
                    for past_kv_sequence_length, local_window_size in [(4, -1), (512, -1), (512, 128)]:
                        for head_sink_as_initializer in [False, True]:
                            kv_num_heads = 4
                            num_heads = kv_num_heads * group_size
                            config = GQAConfig(
                                batch_size=2,
                                q_sequence_length=1,
                                kv_sequence_length=1,
                                num_heads=num_heads,
                                kv_num_heads=kv_num_heads,
                                head_size=head_size,
                                past_kv_sequence_length=past_kv_sequence_length,
                                buffer_sequence_length=past_kv_sequence_length + 128,
                                local_window_size=local_window_size,
                                rotary=True,
                                rotary_interleaved=False,
                                packed=False,
                                share_buffer=True,
                                has_head_sink=True,
                                head_sink_as_initializer=head_sink_as_initializer,
                                k_quant_type="PER_TENSOR",
                                v_quant_type="PER_TENSOR",
                                kv_cache_type=kv_cache_type,
                                share_kv_scale=True,
                            )
                            type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                            win_str = f"past{past_kv_sequence_length}_win{local_window_size}"
                            pack_str = "prepack" if head_sink_as_initializer else "runtime"
                            name = f"{kv_cache_type}_{type_str}_g{group_size}_h{head_size}_{win_str}_{pack_str}"
                            yield name, config, torch_type, ort_type


@unittest.skipIf(not has_xqa(), "XQA is not available, skipping tests.")
@unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV Cache is not available, skipping tests.")
class TestXQAQuantizedHeadSinkParity(unittest.TestCase):
    """Verify the quantized (INT8/FP8) XQA attention-sink decode path matches the reference."""

    def setUp(self):
        # Force XQA on so the test is hermetic even if ORT_ENABLE_XQA=0 is set in the environment.
        self._prev_enable_xqa = os.environ.get("ORT_ENABLE_XQA")
        os.environ["ORT_ENABLE_XQA"] = "1"

    def tearDown(self):
        """Clear CUDA cache after each test to prevent memory corruption in batch runs."""
        if self._prev_enable_xqa is None:
            os.environ.pop("ORT_ENABLE_XQA", None)
        else:
            os.environ["ORT_ENABLE_XQA"] = self._prev_enable_xqa
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_xqa_quantized_head_sink_test_cases())
    def test_xqa_quantized_head_sink_parity(self, name, config, torch_type, ort_type):
        """Test XQA quantized parity with an attention sink (head_sink) input."""
        type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
        rtol_key = f"{config.kv_cache_type}_{type_str}"

        def run_parity_check():
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=rtol[rtol_key],
                atol=atol[rtol_key],
                std=0.1,
            )

        # Guard against silently falling back: the quantized + sink combination must reach XQA.
        self.assertEqual("XQA", get_sdpa_kernel_from_debug_info(run_parity_check))


def gqa_xqa_separate_kv_scale_test_cases():
    # Quantized (INT8 / FP8) decode where K and V use *different* per-tensor scales.
    #
    # The XQA kernel keeps the two scales apart: k_scale is folded into qkScale (applied to Q*K.T
    # before the softmax row max/sum) and v_scale into voScale (applied to the P*V accumulator).
    # These tests guard both the numerics and the dispatch decision -- XQA used to require the two
    # scale inputs to be the same tensor, which silently disqualified any model that calibrates K
    # and V independently.
    #
    # Coverage includes global attention, sliding window, the multi-block (Flash Decoding)
    # reduction (past 512), and attention sinks, since each of those paths touches the rescales.
    kv_cache_types = ["int8"]
    if has_fp8_kv_cache:
        kv_cache_types.append("fp8")
    for kv_cache_type in kv_cache_types:
        for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
            for head_size in [64, 128, 256]:
                for group_size in [4, 8]:
                    for past_kv_sequence_length, local_window_size in [(4, -1), (512, -1), (512, 128)]:
                        for has_head_sink in [False, True]:
                            kv_num_heads = 4
                            num_heads = kv_num_heads * group_size
                            config = GQAConfig(
                                batch_size=2,
                                q_sequence_length=1,
                                kv_sequence_length=1,
                                num_heads=num_heads,
                                kv_num_heads=kv_num_heads,
                                head_size=head_size,
                                past_kv_sequence_length=past_kv_sequence_length,
                                buffer_sequence_length=past_kv_sequence_length + 128,
                                local_window_size=local_window_size,
                                rotary=True,
                                rotary_interleaved=False,
                                packed=False,
                                share_buffer=True,
                                has_head_sink=has_head_sink,
                                head_sink_as_initializer=True,
                                k_quant_type="PER_TENSOR",
                                v_quant_type="PER_TENSOR",
                                kv_cache_type=kv_cache_type,
                                share_kv_scale=False,
                            )
                            type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                            win_str = f"past{past_kv_sequence_length}_win{local_window_size}"
                            sink_str = "sink" if has_head_sink else "nosink"
                            name = f"{kv_cache_type}_{type_str}_g{group_size}_h{head_size}_{win_str}_{sink_str}"
                            yield name, config, torch_type, ort_type


@unittest.skipIf(not has_xqa(), "XQA is not available, skipping tests.")
@unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV Cache is not available, skipping tests.")
class TestXQASeparateKVScaleParity(unittest.TestCase):
    """Verify XQA handles independent K and V dequantization scales."""

    def setUp(self):
        # Force XQA on so the test is hermetic even if ORT_ENABLE_XQA=0 is set in the environment.
        self._prev_enable_xqa = os.environ.get("ORT_ENABLE_XQA")
        os.environ["ORT_ENABLE_XQA"] = "1"

    def tearDown(self):
        """Clear CUDA cache after each test to prevent memory corruption in batch runs."""
        if self._prev_enable_xqa is None:
            os.environ.pop("ORT_ENABLE_XQA", None)
        else:
            os.environ["ORT_ENABLE_XQA"] = self._prev_enable_xqa
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_xqa_separate_kv_scale_test_cases())
    def test_xqa_separate_kv_scale_parity(self, name, config, torch_type, ort_type):
        """Test XQA quantized parity when k_scale and v_scale are distinct tensors."""
        type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
        rtol_key = f"{config.kv_cache_type}_{type_str}"

        def run_parity_check():
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=rtol[rtol_key],
                atol=atol[rtol_key],
                std=0.1,
            )

        # Distinct k_scale/v_scale tensors must not disqualify the op from XQA.
        self.assertEqual("XQA", get_sdpa_kernel_from_debug_info(run_parity_check))


def gqa_xqa_per_channel_scale_test_cases():
    # Quantized (INT8 / FP8) decode with PER_CHANNEL k/v scales on the XQA path.
    #
    # XQA only understands a scalar dequant scale, so per-channel scales are folded out of the
    # kernel: k_scale into Q (the channel dim is contracted by Q*K.T) and v_scale into the
    # attention output (the channel dim is free in P*V). Both foldings are exact because
    # dequantization is linear, so these tests are ordinary parity tests -- but they also guard
    # the dispatch decision, since per-channel used to fall back to
    # "dequantize the whole cache, then run flash attention" on every decode step.
    #
    # Coverage: global attention, sliding window, the multi-block (Flash Decoding) reduction
    # (past 512), attention sinks, and rotary on/off (rotary decides whether the folded Q lands in
    # the RoPE scratch buffer or in a scratch buffer allocated only for the folding).
    kv_cache_types = ["int8"]
    if has_fp8_kv_cache:
        kv_cache_types.append("fp8")
    for kv_cache_type in kv_cache_types:
        for torch_type, ort_type in [(torch.float16, TensorProto.FLOAT16), (torch.bfloat16, TensorProto.BFLOAT16)]:
            for head_size in [64, 128]:
                for group_size in [4, 8]:
                    for past_kv_sequence_length, local_window_size in [(4, -1), (512, -1), (512, 128)]:
                        for has_head_sink, rotary in [(False, True), (True, True), (True, False)]:
                            kv_num_heads = 4
                            num_heads = kv_num_heads * group_size
                            config = GQAConfig(
                                batch_size=2,
                                q_sequence_length=1,
                                kv_sequence_length=1,
                                num_heads=num_heads,
                                kv_num_heads=kv_num_heads,
                                head_size=head_size,
                                past_kv_sequence_length=past_kv_sequence_length,
                                buffer_sequence_length=past_kv_sequence_length + 128,
                                local_window_size=local_window_size,
                                rotary=rotary,
                                rotary_interleaved=False,
                                packed=False,
                                share_buffer=True,
                                has_head_sink=has_head_sink,
                                head_sink_as_initializer=True,
                                k_quant_type="PER_CHANNEL",
                                v_quant_type="PER_CHANNEL",
                                kv_cache_type=kv_cache_type,
                                share_kv_scale=False,
                            )
                            type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
                            win_str = f"past{past_kv_sequence_length}_win{local_window_size}"
                            sink_str = "sink" if has_head_sink else "nosink"
                            rot_str = "rot" if rotary else "norot"
                            name = (
                                f"{kv_cache_type}_{type_str}_g{group_size}_h{head_size}_{win_str}_{sink_str}_{rot_str}"
                            )
                            yield name, config, torch_type, ort_type


@unittest.skipIf(not has_xqa(), "XQA is not available, skipping tests.")
@unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV Cache is not available, skipping tests.")
class TestXQAPerChannelScaleParity(unittest.TestCase):
    """Verify XQA serves PER_CHANNEL quantized KV caches by folding the scales into Q / the output."""

    def setUp(self):
        # Force XQA on so the test is hermetic even if ORT_ENABLE_XQA=0 is set in the environment.
        self._prev_enable_xqa = os.environ.get("ORT_ENABLE_XQA")
        os.environ["ORT_ENABLE_XQA"] = "1"

    def tearDown(self):
        """Clear CUDA cache after each test to prevent memory corruption in batch runs."""
        if self._prev_enable_xqa is None:
            os.environ.pop("ORT_ENABLE_XQA", None)
        else:
            os.environ["ORT_ENABLE_XQA"] = self._prev_enable_xqa
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        gc.collect()

    @parameterized.expand(gqa_xqa_per_channel_scale_test_cases())
    def test_xqa_per_channel_scale_parity(self, name, config, torch_type, ort_type):
        """Test XQA quantized parity with per-channel k/v dequantization scales."""
        type_str = "bf16" if torch_type == torch.bfloat16 else "fp16"
        rtol_key = f"{config.kv_cache_type}_{type_str}"

        def run_parity_check():
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=rtol[rtol_key],
                atol=atol[rtol_key],
                std=0.1,
            )

        # Per-channel scales must reach XQA instead of the dequantize-the-whole-cache fallback.
        self.assertEqual("XQA", get_sdpa_kernel_from_debug_info(run_parity_check))


@unittest.skipIf(not has_flash_attention(), "Flash Attention is not available, skipping tests.")
@unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV Cache is not available, skipping tests.")
class TestGQARegressions(unittest.TestCase):
    """Specific regression tests for historical bugs."""

    def test_gqa_cuda_rejects_zero_local_window_size(self):
        if not has_cuda_provider():
            self.skipTest("CUDA required")

        config = GQAConfig(
            batch_size=1,
            num_heads=4,
            kv_num_heads=4,
            head_size=64,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=0,
            buffer_sequence_length=1,
            local_window_size=0,
            share_buffer=True,
        )
        onnx_model_str = create_group_query_attention_graph_prompt(config, TensorProto.FLOAT16)

        with self.assertRaisesRegex(Exception, "local_window_size must be -1 or greater than 0"):
            InferenceSession(
                onnx_model_str,
                SessionOptions(),
                providers=[resolve_cuda_plugin_ep("CUDAExecutionProvider")],
            )

    @unittest.skipIf(not has_flash_attention(), "Flash Attention is not available.")
    def test_flash_splitkv_head_sink_and_smooth_softmax_parity(self):
        """Regression test: split-KV FlashAttention must apply head_sink / smooth_softmax once across splits."""
        if not has_cuda_provider():
            self.skipTest("CUDA required")
        if not has_sdpa_kernel("FLASH_ATTENTION"):
            self.skipTest("Flash Attention kernel not available")

        batch_size, num_heads, kv_num_heads, head_size, cap = 1, 4, 2, 128, 2048

        def run_splitkv_case(past_len, use_sink, use_smooth):
            total_live = past_len + 1
            config = GQAConfig(
                batch_size=batch_size,
                num_heads=num_heads,
                kv_num_heads=kv_num_heads,
                head_size=head_size,
                q_sequence_length=1,
                kv_sequence_length=1,
                past_kv_sequence_length=past_len,
                buffer_sequence_length=cap,
                use_smooth_softmax=use_smooth,
                has_head_sink=use_sink,
                share_buffer=True,
            )
            model_bytes = create_group_query_attention_graph_past(
                config, ort_type=TensorProto.FLOAT16, share_buffer=True
            )
            q_np = numpy.zeros((batch_size, 1, num_heads * head_size), dtype=numpy.float16)
            k_np = numpy.zeros((batch_size, 1, kv_num_heads * head_size), dtype=numpy.float16)
            v_np = numpy.ones((batch_size, 1, kv_num_heads * head_size), dtype=numpy.float16)
            pk_np = numpy.zeros((batch_size, kv_num_heads, cap, head_size), dtype=numpy.float16)
            pv_np = numpy.ones((batch_size, kv_num_heads, cap, head_size), dtype=numpy.float16)
            feeds = {
                "query": q_np,
                "key": k_np,
                "value": v_np,
                "past_key": pk_np,
                "past_value": pv_np,
                "seqlens_k": numpy.array([past_len], dtype=numpy.int32),
                "total_sequence_length": numpy.array([cap], dtype=numpy.int32),
            }
            if use_sink:
                sink_val = numpy.float16(math.log(float(total_live)))
                feeds["head_sink"] = numpy.full((num_heads,), sink_val, dtype=numpy.float16)
                # Real logits are 0 -> real mass = total_live, sink mass = exp(sink_val) ~= total_live -> out ~= 0.5.
                expected_val = float(total_live) / (float(total_live) + math.exp(float(sink_val)))
            else:
                # smooth_softmax has effective sink = 0 (sink mass = 1). Choose Q/K so every real logit ~= -log(total_live),
                # giving real mass ~= 1 and expected output ~= 0.5 (vs <= 1/(1+num_splits) under split double-counting).
                q_np.reshape(batch_size, 1, num_heads, head_size)[..., 0] = numpy.float16(1.0)
                k_val = numpy.float16(-math.log(float(total_live)) * math.sqrt(float(head_size)))
                k_np.reshape(batch_size, 1, kv_num_heads, head_size)[..., 0] = k_val
                pk_np[:, :, :past_len, 0] = k_val
                real_logit = float(k_val) / math.sqrt(float(head_size))
                real_mass = float(total_live) * math.exp(real_logit)
                expected_val = real_mass / (real_mass + 1.0)

            with (
                scoped_env_var("ORT_ENABLE_XQA", "0"),
                scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
                scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
                scoped_env_var("ORT_DISABLE_FLASH_DECODE", "0"),
                scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"),
            ):
                sess = InferenceSession(model_bytes, providers=["CUDAExecutionProvider"])
                with CaptureStdout() as captured:
                    out = sess.run(None, feeds)[0]
                debug_text = captured.output.decode(errors="replace")

            self.assertIn("SdpaKernel=FLASH_ATTENTION", debug_text)
            splits_match = re.search(r"NumSplits=(\d+)", debug_text)
            self.assertIsNotNone(splits_match, f"Expected NumSplits in debug info: {debug_text}")
            self.assertGreater(int(splits_match.group(1)), 1)
            numpy.testing.assert_allclose(
                out.astype(numpy.float32),
                numpy.full_like(out, expected_val, dtype=numpy.float32),
                rtol=1e-2,
                atol=1e-2,
            )

        # Multi-tile live KV (total_live=1024 -> 8 live tiles at kBlockN=128) and single-tile live KV (39 -> empty splits).
        for past_len in (1023, 38):
            for use_sink, use_smooth in ((True, True), (False, True)):
                run_splitkv_case(past_len, use_sink, use_smooth)

        # BF16 large-logit multi-split head_sink regression:
        # When lse_max = 2^24, logf(2.0) + lse_max rounds to lse_max in FP32, so computing split combine
        # weights as expf(lse - lse_logsum) would evaluate expf(0) = 1.0 and discard the sink entirely.
        # Computing expf(lse - lse_max) * (1 / lse_sum) preserves the exact 0.5 weight.
        bf16_node = helper.make_node(
            "GroupQueryAttention",
            inputs=[
                "query",
                "key",
                "value",
                "past_key",
                "past_value",
                "seqlens_k",
                "total_sequence_length",
                "",
                "",
                "",
                "",
                "head_sink",
            ],
            outputs=["output", "present_key", "present_value"],
            name="GroupQueryAttention_BF16LargeLogitSink",
            domain="com.microsoft",
            num_heads=num_heads,
            kv_num_heads=kv_num_heads,
            scale=1.0,
            causal=1,
            smooth_softmax=1,
        )
        bf16_graph = helper.make_graph(
            [bf16_node],
            "GQA_BF16_LargeLogitSink",
            [
                helper.make_tensor_value_info("query", TensorProto.BFLOAT16, [batch_size, 1, num_heads * head_size]),
                helper.make_tensor_value_info("key", TensorProto.BFLOAT16, [batch_size, 1, kv_num_heads * head_size]),
                helper.make_tensor_value_info("value", TensorProto.BFLOAT16, [batch_size, 1, kv_num_heads * head_size]),
                helper.make_tensor_value_info(
                    "past_key", TensorProto.BFLOAT16, [batch_size, kv_num_heads, cap, head_size]
                ),
                helper.make_tensor_value_info(
                    "past_value", TensorProto.BFLOAT16, [batch_size, kv_num_heads, cap, head_size]
                ),
                helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [batch_size]),
                helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("head_sink", TensorProto.BFLOAT16, [num_heads]),
            ],
            [
                helper.make_tensor_value_info("output", TensorProto.BFLOAT16, [batch_size, 1, num_heads * head_size]),
                helper.make_tensor_value_info(
                    "present_key", TensorProto.BFLOAT16, [batch_size, kv_num_heads, cap, head_size]
                ),
                helper.make_tensor_value_info(
                    "present_value", TensorProto.BFLOAT16, [batch_size, kv_num_heads, cap, head_size]
                ),
            ],
        )
        bf16_model = helper.make_model(
            bf16_graph, opset_imports=[helper.make_opsetid("", 26), helper.make_opsetid("com.microsoft", 1)]
        )
        with (
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "0"),
            scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"),
        ):
            bf16_sess = InferenceSession(bf16_model.SerializeToString(), providers=["CUDAExecutionProvider"])
            q_bf16 = torch.zeros((batch_size, 1, num_heads * head_size), dtype=torch.bfloat16, device="cuda")
            k_bf16 = torch.zeros((batch_size, 1, kv_num_heads * head_size), dtype=torch.bfloat16, device="cuda")
            q_bf16.view(batch_size, 1, num_heads, head_size)[..., 0] = 4096.0
            k_bf16.view(batch_size, 1, kv_num_heads, head_size)[..., 0] = 4096.0
            v_bf16 = torch.ones((batch_size, 1, kv_num_heads * head_size), dtype=torch.bfloat16, device="cuda")
            pk_bf16 = torch.zeros((batch_size, kv_num_heads, cap, head_size), dtype=torch.bfloat16, device="cuda")
            pv_bf16 = torch.zeros((batch_size, kv_num_heads, cap, head_size), dtype=torch.bfloat16, device="cuda")
            seq_bf16 = torch.tensor([0], dtype=torch.int32, device="cuda")
            total_bf16 = torch.tensor([cap], dtype=torch.int32, device="cpu")
            sink_bf16 = torch.full((num_heads,), float(2**24), dtype=torch.bfloat16, device="cuda")
            out_bf16 = torch.full(
                (batch_size, 1, num_heads * head_size), float("nan"), dtype=torch.bfloat16, device="cuda"
            )

            io = bf16_sess.io_binding()
            bind_tensor(io, "query", q_bf16, "cuda", TensorProto.BFLOAT16)
            bind_tensor(io, "key", k_bf16, "cuda", TensorProto.BFLOAT16)
            bind_tensor(io, "value", v_bf16, "cuda", TensorProto.BFLOAT16)
            bind_tensor(io, "past_key", pk_bf16, "cuda", TensorProto.BFLOAT16)
            bind_tensor(io, "past_value", pv_bf16, "cuda", TensorProto.BFLOAT16)
            bind_tensor(io, "seqlens_k", seq_bf16, "cuda", TensorProto.INT32)
            bind_tensor(io, "total_sequence_length", total_bf16, "cpu", TensorProto.INT32)
            bind_tensor(io, "head_sink", sink_bf16, "cuda", TensorProto.BFLOAT16)
            bind_output_tensor(io, "output", out_bf16, "cuda", TensorProto.BFLOAT16)
            bind_output_tensor(io, "present_key", pk_bf16, "cuda", TensorProto.BFLOAT16)
            bind_output_tensor(io, "present_value", pv_bf16, "cuda", TensorProto.BFLOAT16)

            io.synchronize_inputs()
            with CaptureStdout() as captured:
                bf16_sess.run_with_iobinding(io)
            io.synchronize_outputs()
            bf16_debug = captured.output.decode(errors="replace")

        self.assertIn("SdpaKernel=FLASH_ATTENTION", bf16_debug)
        bf16_splits = re.search(r"NumSplits=(\d+)", bf16_debug)
        self.assertIsNotNone(bf16_splits, f"Expected NumSplits in debug info: {bf16_debug}")
        self.assertGreater(int(bf16_splits.group(1)), 1)
        numpy.testing.assert_allclose(
            out_bf16.float().cpu().numpy(),
            numpy.full((batch_size, 1, num_heads * head_size), 0.5, dtype=numpy.float32),
            rtol=1e-2,
            atol=1e-2,
        )

    @unittest.skipIf(not has_flash_attention(), "Flash Attention is not available.")
    @unittest.skipIf(
        quick_build, "Quick build only has hdim128 flash attention kernels; head_size=160/224 need hdim192/256."
    )
    def test_flash_splitkv_non_aligned_head_size_parity(self):
        """Regression test: split-KV FlashAttention for head_size=160/224 uses dispatched kHeadDim accumulator pitch."""
        if not has_cuda_provider():
            self.skipTest("CUDA required")
        if not has_sdpa_kernel("FLASH_ATTENTION"):
            self.skipTest("Flash Attention kernel not available")

        with (
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "0"),
        ):
            for head_size in (160, 224):
                # win=128 is strictly smaller than the sampled live length (226) while still spanning multiple kBlockN=64 tiles.
                for use_sink, win in ((False, -1), (True, -1), (False, 128)):
                    config = GQAConfig(
                        batch_size=1,
                        num_heads=16,
                        kv_num_heads=2,
                        head_size=head_size,
                        q_sequence_length=1,
                        kv_sequence_length=1,
                        past_kv_sequence_length=1023,
                        buffer_sequence_length=1024,
                        local_window_size=win,
                        has_head_sink=use_sink,
                        share_buffer=True,
                    )
                    parity_check_gqa_past(
                        config=config,
                        ep="CUDAExecutionProvider",
                        device="cuda",
                        torch_type=torch.float16,
                        ort_type=TensorProto.FLOAT16,
                        causal=True,
                        rtol=1e-2,
                        atol=1e-2,
                    )

    @unittest.skipIf(not has_flash_attention(), "Flash Attention is not available.")
    def test_mixed_kv_quant_granularity_decode_append(self):
        """Regression test: UnpackRoPEAppend must index k_scale and v_scale independently when granularities differ."""
        if not has_cuda_provider():
            self.skipTest("CUDA required")
        if not has_sdpa_kernel("FLASH_ATTENTION"):
            self.skipTest("Flash Attention kernel not available")

        # 1. End-to-end parity across both mixed granularities.
        for k_qt, v_qt in [("PER_CHANNEL", "PER_TENSOR"), ("PER_TENSOR", "PER_CHANNEL")]:
            config = GQAConfig(
                batch_size=1,
                num_heads=8,
                kv_num_heads=2,
                head_size=128,
                q_sequence_length=1,
                kv_sequence_length=1,
                past_kv_sequence_length=63,
                buffer_sequence_length=64,
                rotary=True,
                k_quant_type=k_qt,
                v_quant_type=v_qt,
                kv_cache_type="int8",
                kv_cache_bit_width=8,
                share_buffer=True,
                share_kv_scale=False,
            )
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=5e-2,
                atol=5e-2,
            )

        # 2. Directly inspect the newly appended quantized present_key and present_value rows
        # using strongly distinct per-channel scales (head 0 vs head 1, dim-varying) so any
        # swapped per-channel/per-tensor scale indexing fails immediately.
        # head_size=128 keeps this valid under ORT_QUICK_BUILD while group_size=2 still
        # disqualifies quantized XQA and exercises DequantizeFlashAttentionFallback + UnpackRoPEAppend.
        rng = numpy.random.default_rng(2026)
        batch_size, seq_len, past_len, cap, num_heads, kv_num_heads, head_size = 1, 1, 7, 16, 4, 2, 128
        q_np = (rng.standard_normal((batch_size, seq_len, num_heads * head_size)) * 0.5).astype(numpy.float16)
        k_np = (rng.standard_normal((batch_size, seq_len, kv_num_heads * head_size)) * 1.5).astype(numpy.float16)
        v_np = (rng.standard_normal((batch_size, seq_len, kv_num_heads * head_size)) * 1.5).astype(numpy.float16)
        per_chan = numpy.linspace(0.02, 0.20, kv_num_heads * head_size, dtype=numpy.float32).reshape(
            1, kv_num_heads, 1, head_size
        )
        per_tens = numpy.array([0.05], dtype=numpy.float32)

        for k_qt, v_qt, ks, vs in [
            ("PER_TENSOR", "PER_CHANNEL", per_tens, per_chan),
            ("PER_CHANNEL", "PER_TENSOR", per_chan, per_tens),
        ]:
            config = GQAConfig(
                batch_size=batch_size,
                num_heads=num_heads,
                kv_num_heads=kv_num_heads,
                head_size=head_size,
                q_sequence_length=seq_len,
                kv_sequence_length=seq_len,
                past_kv_sequence_length=past_len,
                buffer_sequence_length=cap,
                rotary=False,
                k_quant_type=k_qt,
                v_quant_type=v_qt,
                kv_cache_type="int8",
                kv_cache_bit_width=8,
                share_buffer=True,
                share_kv_scale=False,
            )
            model_bytes = create_group_query_attention_graph_past(
                config,
                ort_type=TensorProto.FLOAT16,
                share_buffer=True,
            )
            sess = InferenceSession(model_bytes, providers=["CUDAExecutionProvider"])
            pk = numpy.zeros((batch_size, kv_num_heads, cap, head_size), dtype=numpy.int8)
            pv = numpy.zeros((batch_size, kv_num_heads, cap, head_size), dtype=numpy.int8)
            outs = sess.run(
                None,
                {
                    "query": q_np,
                    "key": k_np,
                    "value": v_np,
                    "past_key": pk,
                    "past_value": pv,
                    "seqlens_k": numpy.array([past_len], dtype=numpy.int32),
                    "total_sequence_length": numpy.array([past_len + 1], dtype=numpy.int32),
                    "k_scale": ks,
                    "v_scale": vs,
                },
            )
            present_k_row = outs[1][0, :, past_len, :]
            present_v_row = outs[2][0, :, past_len, :]
            k_scale_ref = ks.reshape(kv_num_heads, head_size) if k_qt == "PER_CHANNEL" else ks
            v_scale_ref = vs.reshape(kv_num_heads, head_size) if v_qt == "PER_CHANNEL" else vs
            k_ref = numpy.clip(
                numpy.rint(k_np.reshape(kv_num_heads, head_size).astype(numpy.float32) / k_scale_ref), -128, 127
            ).astype(numpy.int8)
            v_ref = numpy.clip(
                numpy.rint(v_np.reshape(kv_num_heads, head_size).astype(numpy.float32) / v_scale_ref), -128, 127
            ).astype(numpy.int8)
            self.assertLessEqual(int(numpy.max(numpy.abs(present_k_row.astype(int) - k_ref.astype(int)))), 1)
            self.assertLessEqual(int(numpy.max(numpy.abs(present_v_row.astype(int) - v_ref.astype(int)))), 1)

        # 3. Undersized and wrong-axis (equal-element-count) PER_CHANNEL scale shapes must be rejected.
        bad_bs = 2
        bad_cfg = GQAConfig(
            batch_size=bad_bs,
            num_heads=num_heads,
            kv_num_heads=kv_num_heads,
            head_size=head_size,
            q_sequence_length=seq_len,
            kv_sequence_length=seq_len,
            past_kv_sequence_length=past_len,
            buffer_sequence_length=cap,
            rotary=False,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_CHANNEL",
            kv_cache_type="int8",
            kv_cache_bit_width=8,
            share_buffer=True,
            share_kv_scale=False,
        )
        bad_model_bytes = create_group_query_attention_graph_past(
            bad_cfg, ort_type=TensorProto.FLOAT16, share_buffer=True
        )
        bad_sess = InferenceSession(bad_model_bytes, providers=["CUDAExecutionProvider"])
        bad_base_feeds = {
            "query": numpy.zeros((bad_bs, seq_len, num_heads * head_size), dtype=numpy.float16),
            "key": numpy.zeros((bad_bs, seq_len, kv_num_heads * head_size), dtype=numpy.float16),
            "value": numpy.zeros((bad_bs, seq_len, kv_num_heads * head_size), dtype=numpy.float16),
            "past_key": numpy.zeros((bad_bs, kv_num_heads, cap, head_size), dtype=numpy.int8),
            "past_value": numpy.zeros((bad_bs, kv_num_heads, cap, head_size), dtype=numpy.int8),
            "seqlens_k": numpy.full((bad_bs,), past_len, dtype=numpy.int32),
            "total_sequence_length": numpy.array([past_len + 1], dtype=numpy.int32),
            "k_scale": per_tens,
        }
        for bad_v_shape in (
            (head_size,),  # undersized
            (bad_bs, 1, 1, head_size),  # equal element count, wrong (batch) axis
            (1, 1, kv_num_heads, head_size),  # equal element count, wrong (seq) axis
            (head_size, kv_num_heads),  # equal element count, transposed
        ):
            with self.assertRaisesRegex(Exception, "v_scale with PER_CHANNEL quantization must have shape"):
                bad_sess.run(None, {**bad_base_feeds, "v_scale": numpy.ones(bad_v_shape, dtype=numpy.float32)})

        # 4. Mismatched KV quantization mode vs cache storage type must be rejected (no GPU null-pointer dereference).
        def build_quant_mode_model(cache_ort_type, k_qt, v_qt, include_k_scale, include_v_scale):
            node_inputs = [
                "query",
                "key",
                "value",
                "past_key",
                "past_value",
                "seqlens_k",
                "total_sequence_length",
                "",
                "",
                "",
                "",
                "",
                "k_scale" if include_k_scale else "",
                "v_scale" if include_v_scale else "",
            ]
            while node_inputs and node_inputs[-1] == "":
                node_inputs.pop()
            attrs = {
                "num_heads": num_heads,
                "kv_num_heads": kv_num_heads,
                "k_quant_type": k_qt,
                "v_quant_type": v_qt,
                "causal": 1,
            }
            if cache_ort_type == TensorProto.INT8:
                attrs["kv_cache_bit_width"] = 8
            node = helper.make_node(
                "GroupQueryAttention",
                inputs=node_inputs,
                outputs=["output", "present_key", "present_value"],
                name="GroupQueryAttention_QuantModeValidation",
                domain="com.microsoft",
                **attrs,
            )
            graph_inputs = [
                helper.make_tensor_value_info(
                    "query", TensorProto.FLOAT16, [batch_size, seq_len, num_heads * head_size]
                ),
                helper.make_tensor_value_info(
                    "key", TensorProto.FLOAT16, [batch_size, seq_len, kv_num_heads * head_size]
                ),
                helper.make_tensor_value_info(
                    "value", TensorProto.FLOAT16, [batch_size, seq_len, kv_num_heads * head_size]
                ),
                helper.make_tensor_value_info("past_key", cache_ort_type, [batch_size, kv_num_heads, cap, head_size]),
                helper.make_tensor_value_info("past_value", cache_ort_type, [batch_size, kv_num_heads, cap, head_size]),
                helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [batch_size]),
                helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, [1]),
            ]
            if include_k_scale:
                graph_inputs.append(helper.make_tensor_value_info("k_scale", TensorProto.FLOAT, None))
            if include_v_scale:
                graph_inputs.append(helper.make_tensor_value_info("v_scale", TensorProto.FLOAT, None))
            graph_outputs = [
                helper.make_tensor_value_info(
                    "output", TensorProto.FLOAT16, [batch_size, seq_len, num_heads * head_size]
                ),
                helper.make_tensor_value_info(
                    "present_key", cache_ort_type, [batch_size, kv_num_heads, cap, head_size]
                ),
                helper.make_tensor_value_info(
                    "present_value", cache_ort_type, [batch_size, kv_num_heads, cap, head_size]
                ),
            ]
            graph = helper.make_graph([node], "GQA_QuantModeValidation", graph_inputs, graph_outputs)
            return helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 26), helper.make_opsetid("com.microsoft", 1)]
            ).SerializeToString()

        mismatch_cases = [
            (TensorProto.INT8, numpy.int8, "PER_CHANNEL", "NONE", per_chan, None, "quantized KV cache requires both"),
            (TensorProto.INT8, numpy.int8, "NONE", "PER_CHANNEL", None, per_chan, "quantized KV cache requires both"),
            (TensorProto.INT8, numpy.int8, "NONE", "NONE", None, None, "quantized KV cache requires both"),
            (
                TensorProto.FLOAT16,
                numpy.float16,
                "PER_TENSOR",
                "PER_TENSOR",
                per_tens,
                per_tens,
                "unquantized KV cache requires both",
            ),
        ]
        for cache_ort_type, cache_np_dtype, k_qt, v_qt, ks_val, vs_val, err_pat in mismatch_cases:
            m_bytes = build_quant_mode_model(cache_ort_type, k_qt, v_qt, ks_val is not None, vs_val is not None)
            m_sess = InferenceSession(m_bytes, providers=["CUDAExecutionProvider"])
            m_feeds = {
                "query": q_np,
                "key": k_np,
                "value": v_np,
                "past_key": numpy.zeros((batch_size, kv_num_heads, cap, head_size), dtype=cache_np_dtype),
                "past_value": numpy.zeros((batch_size, kv_num_heads, cap, head_size), dtype=cache_np_dtype),
                "seqlens_k": numpy.array([past_len], dtype=numpy.int32),
                "total_sequence_length": numpy.array([past_len + 1], dtype=numpy.int32),
            }
            if ks_val is not None:
                m_feeds["k_scale"] = ks_val
            if vs_val is not None:
                m_feeds["v_scale"] = vs_val
            with self.assertRaisesRegex(Exception, err_pat):
                m_sess.run(None, m_feeds)

    @unittest.skipIf(not has_flash_attention(), "Flash Attention is not available.")
    def test_flash_grouped_decode_parity(self):
        """Parity tests for zero-transpose grouped-head FlashAttention decode (seqlenq_ngroups_swapped)."""
        if not has_cuda_provider():
            self.skipTest("CUDA required")
        if not has_sdpa_kernel("FLASH_ATTENTION"):
            self.skipTest("Flash Attention kernel not available")

        def assert_head_contrast(out_arr, bs, h_q, h_kv, dim):
            grouped = out_arr.astype(numpy.float32).reshape(bs, 1, h_kv, h_q // h_kv, dim)
            bcast = numpy.broadcast_to(grouped[:, :, :, :1, :], grouped.shape)
            reversed_heads = grouped[:, :, :, ::-1, :]
            self.assertGreater(
                float(numpy.max(numpy.abs(grouped - bcast))),
                0.1,
                "Test inputs lack sufficient contrast to distinguish within-group head broadcast.",
            )
            self.assertGreater(
                float(numpy.max(numpy.abs(grouped - reversed_heads))),
                0.1,
                "Test inputs lack sufficient contrast to distinguish within-group head reversal.",
            )

        with (
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "0"),
            scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"),
        ):
            cases = [
                # (batch, num_heads, kv_heads, head_size, past_len, packed, rotary, interleaved, softcap, qk_norm, smooth, dtype)
                # Single-split grouped decode (ctx=64, num_splits=1)
                (1, 12, 2, 128, 63, False, True, False, 0.0, False, False, torch.float16),
                # Multi-split grouped decode across packed/unpacked, softcap, QK-norm, smooth_softmax (D=128 stays active on quick_build)
                (1, 12, 2, 128, 1023, False, True, False, 0.0, False, False, torch.float16),
                (2, 16, 4, 128, 511, False, True, False, 30.0, True, False, torch.bfloat16),
                (1, 8, 2, 128, 2047, True, True, False, 0.0, False, True, torch.float16),
            ]
            if not quick_build:
                cases.extend(
                    [
                        (2, 12, 4, 96, 511, True, True, True, 0.0, False, False, torch.float16),
                        (1, 16, 2, 160, 1023, False, False, False, 0.0, False, False, torch.float16),
                        (1, 16, 2, 224, 1023, False, False, False, 0.0, False, False, torch.float16),
                        (1, 8, 2, 64, 2047, True, True, False, 0.0, False, True, torch.float16),
                    ]
                )
            for (
                batch_size,
                num_heads,
                kv_num_heads,
                head_size,
                past_len,
                packed,
                rotary,
                interleaved,
                softcap,
                qk_norm,
                smooth,
                torch_type,
            ) in cases:
                ort_type = TensorProto.BFLOAT16 if torch_type == torch.bfloat16 else TensorProto.FLOAT16
                config = GQAConfig(
                    batch_size=batch_size,
                    num_heads=num_heads,
                    kv_num_heads=kv_num_heads,
                    head_size=head_size,
                    q_sequence_length=1,
                    kv_sequence_length=1,
                    past_kv_sequence_length=past_len,
                    buffer_sequence_length=past_len + 1,
                    packed=packed,
                    rotary=rotary,
                    rotary_interleaved=interleaved,
                    softcap=softcap,
                    has_qk_norm=qk_norm,
                    use_smooth_softmax=smooth,
                    share_buffer=True,
                )
                with CaptureStdout() as captured:
                    parity_check_gqa_past(
                        config=config,
                        ep="CUDAExecutionProvider",
                        device="cuda",
                        torch_type=torch_type,
                        ort_type=ort_type,
                        causal=True,
                        rtol=2e-2 if torch_type == torch.bfloat16 else 1e-2,
                        atol=2e-2 if torch_type == torch.bfloat16 else 1e-2,
                        std=1.0,
                    )
                debug_text = captured.output.decode(errors="replace")
                self.assertIn("SdpaKernel=FLASH_ATTENTION", debug_text)
                self.assertIn("GroupedFlashDecode=1", debug_text)

            # Single-token decode with query_seqlens must bypass grouped decode and match reference.
            # Use unit-std (high-contrast) inputs so distinct heads attend to distinct keys/values.
            rng = numpy.random.default_rng(777)
            batch_size, num_heads, kv_num_heads, head_size, past_len, cap = 2, 8, 2, 128, 255, 256
            q_np = rng.standard_normal((batch_size, 1, num_heads * head_size)).astype(numpy.float16)
            k_np = rng.standard_normal((batch_size, 1, kv_num_heads * head_size)).astype(numpy.float16)
            v_np = rng.standard_normal((batch_size, 1, kv_num_heads * head_size)).astype(numpy.float16)
            pk_np = rng.standard_normal((batch_size, kv_num_heads, cap, head_size)).astype(numpy.float16)
            pv_np = rng.standard_normal((batch_size, kv_num_heads, cap, head_size)).astype(numpy.float16)
            seqlens_k = numpy.array([past_len, past_len - 10], dtype=numpy.int32)
            total_seq = numpy.array([cap], dtype=numpy.int32)
            q_seqlens = numpy.array([1, 1], dtype=numpy.int32)
            q_cfg_base = GQAConfig(
                batch_size=batch_size,
                num_heads=num_heads,
                kv_num_heads=kv_num_heads,
                head_size=head_size,
                q_sequence_length=1,
                kv_sequence_length=1,
                past_kv_sequence_length=past_len,
                buffer_sequence_length=cap,
                share_buffer=True,
            )
            q_cfg_qs = GQAConfig(
                batch_size=batch_size,
                num_heads=num_heads,
                kv_num_heads=kv_num_heads,
                head_size=head_size,
                q_sequence_length=1,
                kv_sequence_length=1,
                past_kv_sequence_length=past_len,
                buffer_sequence_length=cap,
                share_buffer=True,
                has_query_seqlens=True,
            )
            sess_base = InferenceSession(
                create_group_query_attention_graph_past(q_cfg_base, TensorProto.FLOAT16, share_buffer=True),
                providers=["CUDAExecutionProvider"],
            )
            sess_qs = InferenceSession(
                create_group_query_attention_graph_past(q_cfg_qs, TensorProto.FLOAT16, share_buffer=True),
                providers=["CUDAExecutionProvider"],
            )
            with CaptureStdout() as cap_base:
                out_base = sess_base.run(
                    None,
                    {
                        "query": q_np,
                        "key": k_np,
                        "value": v_np,
                        "past_key": pk_np.copy(),
                        "past_value": pv_np.copy(),
                        "seqlens_k": seqlens_k,
                        "total_sequence_length": total_seq,
                    },
                )[0]
            base_debug = cap_base.output.decode(errors="replace")
            self.assertIn("SdpaKernel=FLASH_ATTENTION", base_debug)
            self.assertIn("GroupedFlashDecode=1", base_debug)
            assert_head_contrast(out_base, batch_size, num_heads, kv_num_heads, head_size)

            with CaptureStdout() as cap_qs:
                out_qs = sess_qs.run(
                    None,
                    {
                        "query": q_np,
                        "key": k_np,
                        "value": v_np,
                        "past_key": pk_np.copy(),
                        "past_value": pv_np.copy(),
                        "seqlens_k": seqlens_k,
                        "total_sequence_length": total_seq,
                        "query_seqlens": q_seqlens,
                    },
                )[0]
            qs_debug = cap_qs.output.decode(errors="replace")
            self.assertIn("SdpaKernel=FLASH_ATTENTION", qs_debug)
            self.assertIn("GroupedFlashDecode=0", qs_debug)
            numpy.testing.assert_allclose(out_qs, out_base, rtol=1e-2, atol=1e-2)

            # Global-attention idle/active query_seqlens=[0, 1] check: batch 0's sentinel output
            # and KV cache must remain untouched while batch 1 matches active single-token decode.
            q_idle_t = torch.from_numpy(q_np.copy()).cuda()
            k_idle_t = torch.from_numpy(k_np.copy()).cuda()
            v_idle_t = torch.from_numpy(v_np.copy()).cuda()
            pk_idle_t = torch.from_numpy(pk_np.copy()).cuda()
            pv_idle_t = torch.from_numpy(pv_np.copy()).cuda()
            seq_idle_t = torch.from_numpy(seqlens_k.copy()).cuda()
            qseq_idle_t = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
            out_idle_t = torch.full((batch_size, 1, num_heads * head_size), 17.0, dtype=torch.float16, device="cuda")
            pk_idle_before = pk_idle_t[0].clone()
            pv_idle_before = pv_idle_t[0].clone()
            io_idle = sess_qs.io_binding()
            io_idle.bind_input("query", "cuda", 0, numpy.float16, q_idle_t.shape, q_idle_t.data_ptr())
            io_idle.bind_input("key", "cuda", 0, numpy.float16, k_idle_t.shape, k_idle_t.data_ptr())
            io_idle.bind_input("value", "cuda", 0, numpy.float16, v_idle_t.shape, v_idle_t.data_ptr())
            io_idle.bind_input("past_key", "cuda", 0, numpy.float16, pk_idle_t.shape, pk_idle_t.data_ptr())
            io_idle.bind_input("past_value", "cuda", 0, numpy.float16, pv_idle_t.shape, pv_idle_t.data_ptr())
            io_idle.bind_input("seqlens_k", "cuda", 0, numpy.int32, seq_idle_t.shape, seq_idle_t.data_ptr())
            io_idle.bind_cpu_input("total_sequence_length", total_seq)
            io_idle.bind_input("query_seqlens", "cuda", 0, numpy.int32, qseq_idle_t.shape, qseq_idle_t.data_ptr())
            io_idle.bind_output("output", "cuda", 0, numpy.float16, out_idle_t.shape, out_idle_t.data_ptr())
            io_idle.bind_output("present_key", "cuda", 0, numpy.float16, pk_idle_t.shape, pk_idle_t.data_ptr())
            io_idle.bind_output("present_value", "cuda", 0, numpy.float16, pv_idle_t.shape, pv_idle_t.data_ptr())
            io_idle.synchronize_inputs()
            with CaptureStdout() as cap_idle:
                sess_qs.run_with_iobinding(io_idle)
            io_idle.synchronize_outputs()
            idle_debug = cap_idle.output.decode(errors="replace")
            self.assertIn("SdpaKernel=FLASH_ATTENTION", idle_debug)
            self.assertIn("GroupedFlashDecode=0", idle_debug)
            self.assertTrue(torch.all(out_idle_t[0] == 17.0))
            torch.testing.assert_close(pk_idle_t[0], pk_idle_before, rtol=0, atol=0)
            torch.testing.assert_close(pv_idle_t[0], pv_idle_before, rtol=0, atol=0)
            numpy.testing.assert_allclose(out_idle_t[1].cpu().numpy(), out_base[1], rtol=1e-2, atol=1e-2)
            numpy.testing.assert_array_equal(
                pk_idle_t[1, :, int(seqlens_k[1]), :].cpu().numpy(),
                k_np[1, 0].reshape(kv_num_heads, head_size),
            )
            numpy.testing.assert_array_equal(
                pv_idle_t[1, :, int(seqlens_k[1]), :].cpu().numpy(),
                v_np[1, 0].reshape(kv_num_heads, head_size),
            )

            # CUDA Graph capture + replay with grouped decode: mutate bound inputs and seqlens_k in place
            # after capture, poison out_t with NaNs, and verify replay matches a fresh eager run.
            cg_model = create_group_query_attention_graph_past(q_cfg_base, TensorProto.FLOAT16, share_buffer=True)
            cg_sess = InferenceSession(
                cg_model,
                providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})],
            )
            q_t = torch.from_numpy(q_np.copy()).cuda()
            k_t = torch.from_numpy(k_np.copy()).cuda()
            v_t = torch.from_numpy(v_np.copy()).cuda()
            pk_t = torch.from_numpy(pk_np.copy()).cuda()
            pv_t = torch.from_numpy(pv_np.copy()).cuda()
            seq_t = torch.from_numpy(seqlens_k.copy()).cuda()
            out_t = torch.full((batch_size, 1, num_heads * head_size), float("nan"), dtype=torch.float16, device="cuda")
            io = cg_sess.io_binding()
            io.bind_input("query", "cuda", 0, numpy.float16, q_t.shape, q_t.data_ptr())
            io.bind_input("key", "cuda", 0, numpy.float16, k_t.shape, k_t.data_ptr())
            io.bind_input("value", "cuda", 0, numpy.float16, v_t.shape, v_t.data_ptr())
            io.bind_input("past_key", "cuda", 0, numpy.float16, pk_t.shape, pk_t.data_ptr())
            io.bind_input("past_value", "cuda", 0, numpy.float16, pv_t.shape, pv_t.data_ptr())
            io.bind_input("seqlens_k", "cuda", 0, numpy.int32, seq_t.shape, seq_t.data_ptr())
            io.bind_cpu_input("total_sequence_length", total_seq)
            io.bind_output("output", "cuda", 0, numpy.float16, out_t.shape, out_t.data_ptr())
            io.bind_output("present_key", "cuda", 0, numpy.float16, pk_t.shape, pk_t.data_ptr())
            io.bind_output("present_value", "cuda", 0, numpy.float16, pv_t.shape, pv_t.data_ptr())

            # Calls 1-3: warm-up runs (default min_num_runs_before_cuda_graph_capture=2) + graph capture.
            cg_warmup_debug = []
            for _ in range(3):
                pk_t.copy_(torch.from_numpy(pk_np))
                pv_t.copy_(torch.from_numpy(pv_np))
                out_t.fill_(float("nan"))
                io.synchronize_inputs()
                with CaptureStdout() as cap_cg:
                    cg_sess.run_with_iobinding(io)
                io.synchronize_outputs()
                cg_warmup_debug.append(cap_cg.output.decode(errors="replace"))
            combined_warmup_debug = "\n".join(cg_warmup_debug)
            cg_warmup_kernels = re.findall(r"SdpaKernel=([A-Z_]+)", combined_warmup_debug)
            self.assertGreaterEqual(len(cg_warmup_kernels), 1)
            self.assertEqual(set(cg_warmup_kernels), {"FLASH_ATTENTION"})
            self.assertIn("GroupedFlashDecode=1", combined_warmup_debug)
            numpy.testing.assert_allclose(out_t.cpu().numpy(), out_base, rtol=1e-2, atol=1e-2)

            # Mutate all bound device inputs and seqlens_k in place and poison out_t with NaNs.
            q_np2 = rng.standard_normal((batch_size, 1, num_heads * head_size)).astype(numpy.float16)
            k_np2 = rng.standard_normal((batch_size, 1, kv_num_heads * head_size)).astype(numpy.float16)
            v_np2 = rng.standard_normal((batch_size, 1, kv_num_heads * head_size)).astype(numpy.float16)
            pk_np2 = rng.standard_normal((batch_size, kv_num_heads, cap, head_size)).astype(numpy.float16)
            pv_np2 = rng.standard_normal((batch_size, kv_num_heads, cap, head_size)).astype(numpy.float16)
            seqlens_k2 = numpy.array([past_len - 17, past_len - 3], dtype=numpy.int32)
            q_t.copy_(torch.from_numpy(q_np2))
            k_t.copy_(torch.from_numpy(k_np2))
            v_t.copy_(torch.from_numpy(v_np2))
            pk_t.copy_(torch.from_numpy(pk_np2))
            pv_t.copy_(torch.from_numpy(pv_np2))
            seq_t.copy_(torch.from_numpy(seqlens_k2))
            out_t.fill_(float("nan"))

            # Call 4: CUDA Graph replay (must log zero kernel launches and overwrite NaN output).
            io.synchronize_inputs()
            with CaptureStdout() as cap_cg_replay:
                cg_sess.run_with_iobinding(io)
            io.synchronize_outputs()
            cg_replay_debug = cap_cg_replay.output.decode(errors="replace")
            self.assertEqual(re.findall(r"SdpaKernel=([A-Z_]+)", cg_replay_debug), [])

            out_base2 = sess_base.run(
                None,
                {
                    "query": q_np2,
                    "key": k_np2,
                    "value": v_np2,
                    "past_key": pk_np2.copy(),
                    "past_value": pv_np2.copy(),
                    "seqlens_k": seqlens_k2,
                    "total_sequence_length": total_seq,
                },
            )[0]
            assert_head_contrast(out_base2, batch_size, num_heads, kv_num_heads, head_size)
            self.assertGreater(
                float(numpy.max(numpy.abs(out_base2.astype(numpy.float32) - out_base.astype(numpy.float32)))),
                0.1,
            )
            numpy.testing.assert_allclose(out_t.cpu().numpy(), out_base2, rtol=1e-2, atol=1e-2)

    @unittest.skipIf(not has_flash_attention(), "Flash Attention is not available.")
    def test_prompt_memset_skip_preserves_zero_padded_present(self):
        """Regression test: skipping CopyPastToPresent memset on full-overwrite prompt still zeroes padded KV tail."""
        if not has_cuda_provider():
            self.skipTest("CUDA required")
        if not has_sdpa_kernel("FLASH_ATTENTION"):
            self.skipTest("Flash Attention kernel not available")

        rng = numpy.random.default_rng(404)
        batch_size, seq_len, num_heads, kv_num_heads, head_size = 2, 32, 8, 2, 128
        node = helper.make_node(
            "GroupQueryAttention",
            inputs=["query", "key", "value", "", "", "seqlens_k", "total_sequence_length"],
            outputs=["output", "present_key", "present_value"],
            domain="com.microsoft",
            num_heads=num_heads,
            kv_num_heads=kv_num_heads,
        )
        graph = helper.make_graph(
            [node],
            "GQA_Prompt_NoPast",
            [
                helper.make_tensor_value_info(
                    "query", TensorProto.FLOAT16, [batch_size, seq_len, num_heads * head_size]
                ),
                helper.make_tensor_value_info(
                    "key", TensorProto.FLOAT16, [batch_size, seq_len, kv_num_heads * head_size]
                ),
                helper.make_tensor_value_info(
                    "value", TensorProto.FLOAT16, [batch_size, seq_len, kv_num_heads * head_size]
                ),
                helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [batch_size]),
                helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, [1]),
            ],
            [
                helper.make_tensor_value_info(
                    "output", TensorProto.FLOAT16, [batch_size, seq_len, num_heads * head_size]
                ),
                helper.make_tensor_value_info(
                    "present_key", TensorProto.FLOAT16, [batch_size, kv_num_heads, seq_len, head_size]
                ),
                helper.make_tensor_value_info(
                    "present_value", TensorProto.FLOAT16, [batch_size, kv_num_heads, seq_len, head_size]
                ),
            ],
        )
        model_bytes = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        ).SerializeToString()
        with (
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "0"),
        ):
            sess = InferenceSession(model_bytes, providers=["CUDAExecutionProvider"])
            q_np = rng.standard_normal((batch_size, seq_len, num_heads * head_size)).astype(numpy.float16)
            k_np = rng.standard_normal((batch_size, seq_len, kv_num_heads * head_size)).astype(numpy.float16)
            v_np = rng.standard_normal((batch_size, seq_len, kv_num_heads * head_size)).astype(numpy.float16)
            # Pre-poison output buffers on GPU to prove UnpackRoPEAppend explicitly zeroes padded rows [16:32] of batch 0.
            out_t = torch.full((batch_size, seq_len, num_heads * head_size), 7.0, dtype=torch.float16, device="cuda")
            pk_t = torch.full((batch_size, kv_num_heads, seq_len, head_size), 7.0, dtype=torch.float16, device="cuda")
            pv_t = torch.full((batch_size, kv_num_heads, seq_len, head_size), 7.0, dtype=torch.float16, device="cuda")
            q_t = torch.from_numpy(q_np).cuda()
            k_t = torch.from_numpy(k_np).cuda()
            v_t = torch.from_numpy(v_np).cuda()
            seq_t = torch.tensor([15, 31], dtype=torch.int32, device="cuda")
            io = sess.io_binding()
            io.bind_input("query", "cuda", 0, numpy.float16, q_t.shape, q_t.data_ptr())
            io.bind_input("key", "cuda", 0, numpy.float16, k_t.shape, k_t.data_ptr())
            io.bind_input("value", "cuda", 0, numpy.float16, v_t.shape, v_t.data_ptr())
            io.bind_input("seqlens_k", "cuda", 0, numpy.int32, seq_t.shape, seq_t.data_ptr())
            io.bind_cpu_input("total_sequence_length", numpy.array([seq_len], dtype=numpy.int32))
            io.bind_output("output", "cuda", 0, numpy.float16, out_t.shape, out_t.data_ptr())
            io.bind_output("present_key", "cuda", 0, numpy.float16, pk_t.shape, pk_t.data_ptr())
            io.bind_output("present_value", "cuda", 0, numpy.float16, pv_t.shape, pv_t.data_ptr())
            io.synchronize_inputs()
            sess.run_with_iobinding(io)
            io.synchronize_outputs()
            pk_cpu = pk_t.cpu().numpy()
            pv_cpu = pv_t.cpu().numpy()
            numpy.testing.assert_array_equal(pk_cpu[0, :, 16:, :], 0.0)
            numpy.testing.assert_array_equal(pv_cpu[0, :, 16:, :], 0.0)

    def test_gqa_rope_separate_qkv_bug(self):
        """
        Regression test for separate QKV + RoPE + FlashAttention bug.
        The bug caused q_out to be nullptr when unpacking separate QKV with only Q rotation (standard GQA),
        leading to unrotated Q being used in Attention.
        """
        if not has_cuda_provider():
            self.skipTest("CUDA required")

        # Config that triggers the path: Prompt phase, Separate QKV inputs, RoPE enabled
        config = GQAConfig(
            batch_size=1,
            num_heads=4,
            kv_num_heads=4,
            head_size=128,
            q_sequence_length=16,
            kv_sequence_length=16,
            past_kv_sequence_length=0,
            buffer_sequence_length=16,
            rotary=True,
            rotary_interleaved=False,
            share_buffer=True,
        )

        torch_type = torch.float16
        ort_type = TensorProto.FLOAT16
        device = "cuda"

        parity_check_gqa_prompt(
            config=config,
            ep="CUDAExecutionProvider",
            device=device,
            torch_type=torch_type,
            ort_type=ort_type,
            causal=True,
            rtol=1e-3,
            atol=1e-3,
            std=1.0,
        )

    def test_gqa_int8_large_seq_batch4(self):
        """
        Regression test for batch_size=4 + max_seq_len=8192 + int8 KV cache crash.
        This reproduces a CUDA illegal memory access due to scratch size under-allocation.
        """
        if not has_cuda_provider():
            self.skipTest("CUDA required")

        # Config that triggers the crash: batch=4, large max_seq_len, int8 kv
        config = GQAConfig(
            batch_size=4,
            num_heads=32,
            kv_num_heads=8,
            head_size=128,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=8191,
            buffer_sequence_length=8192,
            rotary=True,
            rotary_interleaved=False,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_TENSOR",
            kv_cache_type="int8",
            share_buffer=True,
            share_kv_scale=True,
        )

        torch_type = torch.float16
        ort_type = TensorProto.FLOAT16
        device = "cuda"

        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device=device,
            torch_type=torch_type,
            ort_type=ort_type,
            causal=True,
            rtol=5e-2,
            atol=5e-2,
        )

    def test_gqa_local_window_large_context_decode(self):
        """
        Regression test for FlashDecode split planning with a local attention window.

        Mirrors a gpt-oss-style decode step: a large past KV context combined with a small
        sliding (local) window. The split-K planning is clamped to the local window length,
        so only the windowed portion of the KV cache participates in the decode. This verifies
        that the narrowed split planning still produces correct results.
        """
        if not has_flash_attention():
            self.skipTest("Flash Attention is not available")

        # Decode (q_sequence_length=1) with a large past context but a small local window.
        config = GQAConfig(
            batch_size=2,
            num_heads=64,
            kv_num_heads=8,
            head_size=64,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=4096,
            buffer_sequence_length=4096 + 8,
            local_window_size=128,
            rotary=True,
            rotary_interleaved=False,
            share_buffer=True,
        )

        torch_type = torch.float16
        ort_type = TensorProto.FLOAT16
        device = "cuda"

        with scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"):
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device=device,
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=rtol["fp16"],
                atol=atol["fp16"],
            )

    @unittest.skipIf(not has_cuda_device(89) or not has_fp8_kv_cache, "FP8 KV cache is not available, skipping tests.")
    def test_gqa_fp8_kv_cache(self):
        """
        Test GQA with FP8 E4M3 quantized KV cache.
        Requires SM89+ (Ada Lovelace or newer) and USE_FP8_KV_CACHE build flag.
        """
        config = GQAConfig(
            batch_size=2,
            num_heads=32,
            kv_num_heads=8,
            head_size=128,
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=127,
            buffer_sequence_length=128,
            rotary=True,
            rotary_interleaved=False,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_TENSOR",
            kv_cache_type="fp8",
            share_buffer=True,
            share_kv_scale=True,
        )

        torch_type = torch.float16
        ort_type = TensorProto.FLOAT16
        device = "cuda"

        try:
            parity_check_gqa_past(
                config=config,
                ep="CUDAExecutionProvider",
                device=device,
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=5e-2,
                atol=5e-2,
            )
        except Exception as e:
            # FP8 may not be built, skip if kernel not registered
            if "Float8E4M3FN" in str(e) or "fp8" in str(e).lower():
                self.skipTest(f"FP8 KV cache not available: {e}")
            raise

    @unittest.skipIf(not has_cuda_device(89) or not has_fp8_kv_cache, "FP8 KV cache is not available, skipping tests.")
    def test_gqa_fp8_prompt(self):
        """
        Test GQA Prompt phase with FP8 E4M3 quantized KV cache.
        """
        config = GQAConfig(
            batch_size=2,
            num_heads=32,
            kv_num_heads=8,
            head_size=128,
            q_sequence_length=128,
            kv_sequence_length=128,
            past_kv_sequence_length=0,
            buffer_sequence_length=128,
            rotary=True,
            rotary_interleaved=False,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_TENSOR",
            kv_cache_type="fp8",
            share_buffer=True,
            share_kv_scale=True,
            kv_cache_bit_width=8,
        )

        torch_type = torch.float16
        ort_type = TensorProto.FLOAT16
        device = "cuda"

        try:
            parity_check_gqa_prompt(
                config=config,
                ep="CUDAExecutionProvider",
                device=device,
                torch_type=torch_type,
                ort_type=ort_type,
                causal=True,
                rtol=5e-2,
                atol=5e-2,
            )
        except Exception as e:
            if "Float8E4M3FN" in str(e) or "fp8" in str(e).lower():
                self.skipTest(f"FP8 KV cache not available: {e}")
            raise

    @unittest.skipIf(not has_cuda_device(89) or not has_fp8_kv_cache, "FP8 KV cache is not available, skipping tests.")
    @unittest.skipIf(quick_build, "Quick build only has hdim128 flash attention kernels; head_size=48 needs hdim64.")
    def test_gqa_fp8_fallback_unsupported_head_size(self):
        """
        Test GQA with FP8 KV cache on a head size not supported by XQA.
        This forces fallback to the generic generic kernel (if available) or ensures graceful failure/correctness.
        """
        config = GQAConfig(
            batch_size=2,
            num_heads=32,
            kv_num_heads=8,
            head_size=48,  # Valid head size (multiple of 16) but not supported by XQA (supports 64, 128, 256)
            q_sequence_length=1,
            kv_sequence_length=1,
            past_kv_sequence_length=64,
            buffer_sequence_length=128,
            rotary=True,
            rotary_interleaved=False,
            k_quant_type="PER_TENSOR",
            v_quant_type="PER_TENSOR",
            kv_cache_type="fp8",
            share_buffer=True,
            share_kv_scale=True,
        )

        torch_type = torch.float16
        ort_type = TensorProto.FLOAT16
        device = "cuda"

        parity_check_gqa_past(
            config=config,
            ep="CUDAExecutionProvider",
            device=device,
            torch_type=torch_type,
            ort_type=ort_type,
            causal=True,
            rtol=5e-2,
            atol=5e-2,
        )

    # ------------------------------------------------------------------------
    # Gemma 4 global attention layers (issue #28195): num_attention_heads=8,
    # num_key_value_heads=4, head_dim=512. The unfused CUDA runner produced
    # NaN at head_dim=512, scale=1.0 because raw Q*K^T overflowed fp16 even
    # though cuBLAS accumulated in FP32 (output C was fp16). The new GQA
    # unfused kernel writes QK to an FP32 scratch and fixes this.
    # ------------------------------------------------------------------------
    def _run_gemma4_gqa(
        self,
        torch_type,
        ort_type,
        q_sequence_length,
        past_kv_sequence_length,
        is_prompt,
        local_window_size=-1,
        softcap=0.0,
    ):
        if not has_cuda_provider():
            self.skipTest("CUDA required")
        if torch_type == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            self.skipTest("BFloat16 not supported on this device")

        # Force the unfused path: disable Flash (doesn't support head_size>256)
        # and Memory-Efficient Attention (cutlass FMHA caps at head_size 256 too).
        os.environ["ORT_DISABLE_FLASH_ATTENTION"] = "1"
        os.environ["ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION"] = "1"
        self.addCleanup(os.environ.pop, "ORT_DISABLE_FLASH_ATTENTION", None)
        self.addCleanup(os.environ.pop, "ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", None)

        config = GQAConfig(
            batch_size=1,
            num_heads=8,
            kv_num_heads=4,
            head_size=512,
            q_sequence_length=q_sequence_length,
            kv_sequence_length=q_sequence_length,
            past_kv_sequence_length=past_kv_sequence_length,
            buffer_sequence_length=q_sequence_length + past_kv_sequence_length + 8,
            local_window_size=local_window_size,
            rotary=False,
            rotary_interleaved=False,
            packed=False,
            share_buffer=True,
            softcap=softcap,
            use_smooth_softmax=False,
            has_head_sink=False,
            has_position_ids=False,
        )

        dtype_key = "fp16" if ort_type == TensorProto.FLOAT16 else "bf16"
        check = parity_check_gqa_prompt if is_prompt else parity_check_gqa_past
        check(
            config=config,
            ep="CUDAExecutionProvider",
            device="cuda",
            torch_type=torch_type,
            ort_type=ort_type,
            causal=True,
            rtol=rtol[dtype_key],
            atol=atol[dtype_key],
        )

    def test_gqa_gemma4_global_prompt_fp16(self):
        """#28195 exact repro: fp16 prompt with head_dim=512, Gemma 4 head config."""
        self._run_gemma4_gqa(
            torch.float16, TensorProto.FLOAT16, q_sequence_length=16, past_kv_sequence_length=0, is_prompt=True
        )

    def test_gqa_gemma4_global_decode_fp16(self):
        """#28195: fp16 decode with past KV at head_dim=512."""
        self._run_gemma4_gqa(
            torch.float16, TensorProto.FLOAT16, q_sequence_length=1, past_kv_sequence_length=64, is_prompt=False
        )

    def test_gqa_gemma4_global_decode_fp16_long(self):
        """Gemma 4 global attention with longer past at head_dim=512."""
        self._run_gemma4_gqa(
            torch.float16, TensorProto.FLOAT16, q_sequence_length=1, past_kv_sequence_length=2048, is_prompt=False
        )

    def test_gqa_gemma4_global_prompt_bf16(self):
        """Gemma 4 global attention in bf16 prompt phase at head_dim=512."""
        self._run_gemma4_gqa(
            torch.bfloat16, TensorProto.BFLOAT16, q_sequence_length=16, past_kv_sequence_length=0, is_prompt=True
        )

    def test_gqa_gemma4_global_decode_bf16(self):
        """Gemma 4 global attention in bf16 decode phase at head_dim=512."""
        self._run_gemma4_gqa(
            torch.bfloat16, TensorProto.BFLOAT16, q_sequence_length=1, past_kv_sequence_length=64, is_prompt=False
        )

    def test_gqa_gemma4_global_prompt_fp16_softcap(self):
        """Gemma 4 global attention with softcap (Gemma family uses logit softcap)."""
        self._run_gemma4_gqa(
            torch.float16,
            TensorProto.FLOAT16,
            q_sequence_length=16,
            past_kv_sequence_length=0,
            is_prompt=True,
            softcap=50.0,
        )

    def test_gqa_gemma4_local_window_decode_fp16(self):
        """
        Gemma 4 has mixed global + sliding-window (local) attention layers. This
        exercises the unfused kernel's sliding-window mask at head_dim=512.
        """
        self._run_gemma4_gqa(
            torch.float16,
            TensorProto.FLOAT16,
            q_sequence_length=1,
            past_kv_sequence_length=256,
            is_prompt=False,
            local_window_size=128,
        )


# #################################################################################################
#  Windowed (cache-relative) KV cache: sliding_window_cache=1
# #################################################################################################


def _windowed_make_session(config: GQAConfig, ort_type, providers=None):
    onnx_model_str = create_group_query_attention_graph_past(config, ort_type=ort_type, share_buffer=True)
    if providers is None:
        providers = [resolve_cuda_plugin_ep("CUDAExecutionProvider")]
    return InferenceSession(onnx_model_str, SessionOptions(), providers=providers)


def _windowed_resident_count(total_length: int, capacity: int, window: int) -> int:
    """`L(T)` from the operator spec: the number of KV positions resident after a step."""
    if total_length <= capacity:
        return total_length
    gap = capacity - window + 1
    overflow = total_length - capacity
    return total_length - gap * ((overflow + gap - 1) // gap)


def _windowed_run_steps(
    base_config: GQAConfig,
    buffer_sequence_length: int,
    sliding_window_cache: int,
    step_lengths,
    q_all,
    k_all,
    v_all,
    cos,
    sin,
    device,
    ort_type,
    torch_type,
    head_sink=None,
    attention_bias_all=None,
    position_ids_all=None,
    k_scale=None,
    v_scale=None,
    providers=None,
    use_capacity_bound=False,
):
    """Drives a GroupQueryAttention node token-chunk by token-chunk over a shared past/present buffer.

    `q_all`/`k_all`/`v_all` hold the whole sequence in BSNH layout, so the same inputs can be replayed
    against a full-length cache and against a windowed one. Returns the per-step `output` tensors
    together with the final `present_key` / `present_value` buffers.
    """
    batch_size = base_config.batch_size
    kv_hidden_size = base_config.kv_num_heads * base_config.head_size
    q_hidden_size = base_config.num_heads * base_config.head_size

    cache_torch_type = TORCH_DTYPE_MAP[base_config.kv_cache_type] if base_config.kv_cache_type else torch_type
    cache_ort_type = ONNX_TENSOR_TYPE_MAP[base_config.kv_cache_type] if base_config.kv_cache_type else ort_type
    dense_head_size = base_config.head_size // 2 if base_config.kv_cache_type == "int4" else base_config.head_size
    cache_shape = (batch_size, base_config.kv_num_heads, buffer_sequence_length, dense_head_size)
    cache_k = torch.zeros(cache_shape, dtype=cache_torch_type, device=device)
    cache_v = torch.zeros(cache_shape, dtype=cache_torch_type, device=device)

    sessions = {}
    outputs = []
    past_length = 0

    for step in step_lengths:
        valid_length, step_length = step if isinstance(step, tuple) else (step, step)
        config = deepcopy(base_config)
        config.q_sequence_length = step_length
        config.kv_sequence_length = step_length
        config.past_kv_sequence_length = past_length
        config.buffer_sequence_length = buffer_sequence_length
        config.sliding_window_cache = sliding_window_cache
        config.has_query_seqlens = any(isinstance(item, tuple) for item in step_lengths)

        if step_length not in sessions:
            sessions[step_length] = _windowed_make_session(config, ort_type, providers=providers)
        session = sessions[step_length]

        io_binding = session.io_binding()

        q = q_all[:, past_length : past_length + valid_length].reshape(batch_size, valid_length, q_hidden_size)
        k = k_all[:, past_length : past_length + valid_length].reshape(batch_size, valid_length, kv_hidden_size)
        v = v_all[:, past_length : past_length + valid_length].reshape(batch_size, valid_length, kv_hidden_size)
        if step_length > valid_length:
            pad_len = step_length - valid_length
            q_pad = torch.full((batch_size, pad_len, q_hidden_size), 50.0, device=device, dtype=torch_type)
            k_pad = torch.full((batch_size, pad_len, kv_hidden_size), 50.0, device=device, dtype=torch_type)
            v_pad = torch.full((batch_size, pad_len, kv_hidden_size), 50.0, device=device, dtype=torch_type)
            q = torch.cat([q, q_pad], dim=1)
            k = torch.cat([k, k_pad], dim=1)
            v = torch.cat([v, v_pad], dim=1)
        # Keep references: io_binding only records data pointers, so temporaries would be freed.
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        bind_tensor(io_binding, "query", q, device, ort_type)
        bind_tensor(io_binding, "key", k, device, ort_type)
        bind_tensor(io_binding, "value", v, device, ort_type)
        bind_tensor(io_binding, "past_key", cache_k, device, cache_ort_type)
        bind_tensor(io_binding, "past_value", cache_v, device, cache_ort_type)

        total_length = past_length + valid_length
        padded_total_length = past_length + step_length
        seqlens_k = torch.full((batch_size,), total_length - 1, dtype=torch.int32, device=device)
        bind_tensor(io_binding, "seqlens_k", seqlens_k, device, TensorProto.INT32)
        if config.has_query_seqlens:
            query_seqlens = torch.full((batch_size,), valid_length, dtype=torch.int32, device=device)
            bind_tensor(io_binding, "query_seqlens", query_seqlens, device, TensorProto.INT32)
        cpu_device = torch.device("cpu")
        # Keep a reference: io_binding only records the data pointer, so a temporary would be freed.
        # total_sequence_length is only an upper bound on seqlens_k + 1 when query_seqlens is given.
        length_bound = buffer_sequence_length if use_capacity_bound else padded_total_length
        total_sequence_length = torch.tensor([length_bound], dtype=torch.int32, device=cpu_device)
        bind_tensor(
            io_binding,
            "total_sequence_length",
            total_sequence_length,
            cpu_device,
            TensorProto.INT32,
        )

        if cos is not None:
            bind_tensor(io_binding, "cos_cache", cos, device, ort_type)
            bind_tensor(io_binding, "sin_cache", sin, device, ort_type)

        if position_ids_all is not None:
            position_ids = position_ids_all[:, past_length:total_length]
            if step_length > valid_length:
                pos_pad = torch.zeros((batch_size, step_length - valid_length), dtype=torch.int64, device=device)
                position_ids = torch.cat([position_ids, pos_pad], dim=1)
            position_ids = position_ids.contiguous()
            bind_tensor(io_binding, "position_ids", position_ids, device, TensorProto.INT64)

        if attention_bias_all is not None:
            attention_bias = attention_bias_all[
                :, :, past_length:padded_total_length, :padded_total_length
            ].contiguous()
            bind_tensor(io_binding, "attention_bias", attention_bias, device, ort_type)

        if head_sink is not None:
            bind_tensor(io_binding, "head_sink", head_sink, device, ort_type)

        if k_scale is not None:
            bind_tensor(io_binding, "k_scale", k_scale, device, TensorProto.FLOAT)
            bind_tensor(io_binding, "v_scale", v_scale, device, TensorProto.FLOAT)

        out = torch.zeros((batch_size, step_length, q_hidden_size), dtype=torch_type, device=device)
        bind_output_tensor(io_binding, "output", out, device, ort_type)
        io_binding.bind_output("present_key", device, 0, cache_ort_type, tuple(cache_k.shape), cache_k.data_ptr())
        io_binding.bind_output("present_value", device, 0, cache_ort_type, tuple(cache_v.shape), cache_v.data_ptr())

        io_binding.synchronize_inputs()
        session.run_with_iobinding(io_binding)
        io_binding.synchronize_outputs()

        outputs.append(out[:, :valid_length].clone())
        past_length = total_length

    return outputs, cache_k, cache_v


class TestGQAWindowedKvCache(unittest.TestCase):
    """`sliding_window_cache=1` stores only the most recent `capacity` positions of a sliding-window
    layer, in cache-relative coordinates. Because RoPE stays absolute and the retained positions are
    exactly those the window can attend to, results must match a full-length cache."""

    max_length = 1024
    window_size = 128
    # CUDA requires the cache capacity to equal local_window_size; the CPU subclass overrides this.
    slack = 0

    device = "cuda"
    torch_type = torch.float16
    ort_type = TensorProto.FLOAT16
    providers = None  # None -> resolve the CUDA (plugin) EP.

    def _require_ep(self):
        if not has_flash_attention():
            self.skipTest("Flash Attention is not available, skipping test.")

    def _base_config(self, **overrides):
        config = GQAConfig(
            batch_size=2,
            q_sequence_length=1,
            kv_sequence_length=1,
            num_heads=8,
            kv_num_heads=2,
            head_size=64,
            local_window_size=self.window_size,
            share_buffer=True,
            rope_cache_length=self.max_length,
        )
        for name, value in overrides.items():
            setattr(config, name, value)
        return config

    def _check_parity(
        self,
        base_config,
        step_lengths,
        rtol=1e-3,
        atol=1e-3,
        buffer_sequence_length=None,
        full_cache_length_bound=None,
        full_cache_only=False,
    ):
        self._require_ep()

        device = self.device
        torch_type = self.torch_type
        ort_type = self.ort_type
        capacity = buffer_sequence_length or min(self.max_length, self.window_size + self.slack)
        unpadded_steps = [step[0] if isinstance(step, tuple) else step for step in step_lengths]
        total_length = sum(unpadded_steps)
        self.assertLessEqual(total_length, self.max_length)

        torch.manual_seed(0)
        shape = (base_config.batch_size, total_length, base_config.num_heads, base_config.head_size)
        kv_shape = (base_config.batch_size, total_length, base_config.kv_num_heads, base_config.head_size)
        q_all = torch.randn(shape, device=device, dtype=torch_type) * 0.2
        k_all = torch.randn(kv_shape, device=device, dtype=torch_type) * 0.2
        v_all = torch.randn(kv_shape, device=device, dtype=torch_type) * 0.2

        cos, sin = None, None
        if base_config.rotary:
            rotary_dim = math.floor(base_config.head_size / 16) * 16
            angle = torch.rand(self.max_length, rotary_dim // 2, device=device) * 2 * math.pi
            cos = torch.cos(angle).to(dtype=torch_type)
            sin = torch.sin(angle).to(dtype=torch_type)

        head_sink = None
        if base_config.has_head_sink:
            head_sink = torch.rand(base_config.num_heads, dtype=torch_type, device=device)

        attention_bias_all = None
        if base_config.has_attention_bias:
            # Padded steps read bias rows up to the padded total, which exceeds the valid total.
            bias_length = sum(step[1] if isinstance(step, tuple) else step for step in step_lengths)
            bias_shape = (
                1 if base_config.attention_bias_broadcast_dim_0 else base_config.batch_size,
                base_config.num_heads if base_config.attention_bias_per_head else 1,
                bias_length,
                bias_length,
            )
            attention_bias_all = torch.randn(bias_shape, dtype=torch_type, device=device) * 0.5

        position_ids_all = None
        if base_config.has_position_ids:
            position_ids_all = (torch.arange(total_length, dtype=torch.int64, device=device) * 7) % self.max_length
            position_ids_all = position_ids_all.unsqueeze(0)
            position_ids_all = position_ids_all.expand(base_config.batch_size, -1).contiguous()

        k_scale, v_scale = None, None
        if base_config.k_quant_type != "NONE":
            k_scale, v_scale = get_static_scale(base_config, device, torch_type, 0.2)
            k_scale = k_scale.to(torch.float32).contiguous()
            v_scale = v_scale.to(torch.float32).contiguous()

        common = {
            "step_lengths": step_lengths,
            "q_all": q_all,
            "k_all": k_all,
            "v_all": v_all,
            "cos": cos,
            "sin": sin,
            "device": device,
            "ort_type": ort_type,
            "torch_type": torch_type,
            "head_sink": head_sink,
            "attention_bias_all": attention_bias_all,
            "position_ids_all": position_ids_all,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "providers": self.providers,
        }
        reference_common = {**common, "step_lengths": unpadded_steps}
        reference, reference_cache_k, reference_cache_v = _windowed_run_steps(
            base_config, self.max_length, 0, **reference_common
        )
        if base_config.k_quant_type != "NONE" and any(torch.isnan(step).any() for step in reference):
            # A quantized KV cache is only read correctly by the flash-attention prefill kernels.
            # Builds without them route the first prompt through memory-efficient attention, which
            # reinterprets the quantized cache as unquantized and produces NaN for both the
            # windowed and the full-length run, so there is nothing to compare.
            self.skipTest("quantized prefill needs a build with flash attention enabled")
        if step_lengths != unpadded_steps or full_cache_length_bound is not None:
            padded_full, padded_full_k, padded_full_v = _windowed_run_steps(
                base_config,
                full_cache_length_bound or self.max_length,
                0,
                **common,
                use_capacity_bound=full_cache_length_bound is not None,
            )
            for step_index, (expected, actual) in enumerate(zip(reference, padded_full, strict=True)):
                numpy.testing.assert_allclose(
                    actual.float().cpu().numpy(),
                    expected.float().cpu().numpy(),
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"full-cache padded mismatch at step {step_index} (step_lengths={step_lengths})",
                )
            for name, actual_cache, reference_cache in (
                ("present_key", padded_full_k, reference_cache_k),
                ("present_value", padded_full_v, reference_cache_v),
            ):
                numpy.testing.assert_array_equal(
                    actual_cache[:, :, :total_length].cpu().numpy(),
                    reference_cache[:, :, :total_length].cpu().numpy(),
                    err_msg=f"{name} full-cache padded valid range mismatch (T={total_length})",
                )
        if full_cache_only:
            return
        windowed, cache_k, cache_v = _windowed_run_steps(base_config, capacity, 1, **common)

        for step_index, (expected, actual) in enumerate(zip(reference, windowed, strict=True)):
            numpy.testing.assert_allclose(
                actual.float().cpu().numpy(),
                expected.float().cpu().numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"mismatch at step {step_index} (step_lengths={step_lengths})",
            )

        # Layout contract: rows [0, L) of present_key/present_value hold the L most recent positions
        # in increasing position order. The full-length reference run stores every position at its
        # absolute row, so its tail is the exact byte-for-byte expectation for the windowed rows --
        # this holds for RoPE'd and quantized caches too, because both runs write the same values.
        resident = _windowed_resident_count(total_length, capacity, base_config.local_window_size)
        for name, actual_cache, reference_cache in (
            ("present_key", cache_k, reference_cache_k),
            ("present_value", cache_v, reference_cache_v),
        ):
            numpy.testing.assert_array_equal(
                actual_cache[:, :, :resident].cpu().numpy(),
                reference_cache[:, :, total_length - resident : total_length].cpu().numpy(),
                err_msg=f"{name} resident range mismatch (L={resident}, T={total_length}, C={capacity})",
            )

    def test_prompt_shorter_than_capacity_then_decode(self):
        # Prompt fits in the cache; eviction only starts once the window slides past the capacity.
        steps = [64, *([1] * 400)]
        self._check_parity(self._base_config(), steps)

    def test_prompt_longer_than_capacity_then_decode(self):
        # Prompt exceeds the capacity, so the first call must attend over the full prompt while
        # seeding the cache with only the tail. Exercises the windowed first-prompt path.
        steps = [512, *([1] * 200)]
        self._check_parity(self._base_config(), steps)

    def test_chunked_prefill(self):
        # Multi-token chunks arriving on a partially filled cache.
        # GroupQueryAttention only allows a subsequent prompt (1 < S < T) at batch_size 1.
        steps = [128] * 6 + [1] * 32
        self._check_parity(self._base_config(batch_size=1), steps)

    def test_right_padded_chunked_prefill(self):
        # Fixed-length prefill chunks (e.g. NPU/static-shape constraint where the last chunk has
        # only 1 or a few valid tokens right-padded to the chunk size) across Flash, MEA, and
        # Unfused backends, both with and without sliding_window_cache.
        if self.device != "cuda":
            self.skipTest("CUDA right-padded chunked prefill test")
        steps = [(1, 128), 128, (1, 128), (7, 128), 1, 1]
        for expected_kernel, disable_flash, disable_mea in (
            ("FLASH_ATTENTION", "0", "0"),
            ("EFFICIENT_ATTENTION", "1", "0"),
            ("MATH", "1", "1"),
        ):
            if not has_sdpa_kernel(expected_kernel):
                continue  # Flash and memory efficient attention are optional build features.
            with (
                scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", disable_flash),
                scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", disable_mea),
                scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
                scoped_env_var("ORT_ENABLE_XQA", "0"),
                scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
            ):
                kernels = get_sdpa_kernel_from_debug_info(
                    lambda: self._check_parity(self._base_config(batch_size=1, head_size=128, rotary=True), steps),
                    all_kernels=True,
                )
                self.assertEqual(set(kernels), {expected_kernel})

    def test_right_padded_global_prefill_cudnn_fallback(self):
        if self.device != "cuda":
            self.skipTest("CUDA right-padded cuDNN fallback regression")
        with (
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "1"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
        ):
            self._check_parity(
                self._base_config(batch_size=1, rotary=True, local_window_size=-1),
                [128, (1, 128), (7, 128), 1],
                full_cache_only=True,
            )

    def test_unpadded_chunked_prefill_capacity_bound(self):
        if self.device != "cuda":
            self.skipTest("CUDA capacity-valued length regression")
        # At the second step, capacity - query_length = 384 is not the true past (300).
        for disable_flash, disable_mea in (("0", "0"), ("1", "0"), ("1", "1")):
            with (
                scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", disable_flash),
                scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", disable_mea),
                scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
                scoped_env_var("ORT_ENABLE_XQA", "0"),
                scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
            ):
                self._check_parity(
                    self._base_config(batch_size=1, rotary=True),
                    [300, 128, 1],
                    full_cache_length_bound=512,
                )

    def test_right_padded_chunked_prefill_capacity_bound(self):
        if self.device != "cuda":
            self.skipTest("CUDA right-padded capacity-valued length regression")
        # Prompt of 300 in chunks of 128 on a 512-row cache. total_sequence_length is the cache
        # capacity at every step, which is only an upper bound of seqlens_k + 1 when query_seqlens is
        # given. The last chunk has 44 valid rows, then decode.
        for disable_flash, disable_mea in (("0", "0"), ("1", "0"), ("1", "1")):
            with (
                scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", disable_flash),
                scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", disable_mea),
                scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
                scoped_env_var("ORT_ENABLE_XQA", "0"),
                scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
            ):
                self._check_parity(
                    self._base_config(batch_size=1, rotary=True),
                    [128, 128, (44, 128), 1],
                    full_cache_length_bound=512,
                )

    def test_right_padded_chunked_prefill_features(self):
        if self.device != "cuda":
            self.skipTest("CUDA right-padded chunked prefill feature test")
        steps = [(100, 128), 128, (7, 128), 1, 1]
        with (
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
        ):
            for feature, overrides in (
                ("head_sink", {"has_head_sink": True}),
                ("position_ids", {"has_position_ids": True}),
                ("softcap", {"softcap": 20.0}),
            ):
                with self.subTest(feature=feature):
                    self._check_parity(self._base_config(batch_size=1, rotary=True, **overrides), steps)

            # attention_bias runs on the unfused path and is not available with a windowed cache. Its
            # last dimension must equal total_sequence_length, so the padded total length is used.
            with self.subTest(feature="attention_bias"):
                self._check_parity(
                    self._base_config(batch_size=1, rotary=True, has_attention_bias=True, attention_bias_per_head=True),
                    steps,
                    full_cache_only=True,
                )

    def test_query_seqlens_single_token_decode(self):
        if self.device != "cuda":
            self.skipTest("CUDA query_seqlens decode regression")
        self._require_ep()
        # Explicit Q == 1 agrees with ordinary decode; idle Q == 0 is covered separately below.
        with (
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
        ):
            parity_check_gqa_past(
                config=self._base_config(
                    batch_size=2,
                    past_kv_sequence_length=300,
                    buffer_sequence_length=512,
                    rope_cache_length=512,
                    has_query_seqlens=True,
                    rotary=True,
                ),
                ep="CUDAExecutionProvider",
                device="cuda",
                torch_type=torch.float16,
                ort_type=TensorProto.FLOAT16,
                causal=True,
                rtol=1e-3,
                atol=1e-3,
            )

    @unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV cache is not available, skipping test.")
    def test_right_padded_chunked_prefill_int8(self):
        if self.device != "cuda":
            self.skipTest("CUDA right-padded quantized chunked prefill test")
        steps = [(1, 128), 128, (1, 128), (5, 128), 1, 1]
        self._check_parity(
            self._base_config(
                batch_size=1,
                head_size=128,
                rotary=True,
                kv_cache_type="int8",
                k_quant_type="PER_CHANNEL",
                v_quant_type="PER_CHANNEL",
                kv_cache_bit_width=8,
            ),
            steps,
            rtol=5e-2,
            atol=1e-1,
        )

    def test_eviction_boundaries(self):
        # Land exactly on capacity - 1, capacity and capacity + 1 with single-token steps.
        capacity = self.window_size + self.slack
        steps = [capacity - 2, *([1] * 8)]
        self._check_parity(self._base_config(), steps)

    def test_with_rotary(self):
        # RoPE positions stay absolute even though the cache is indexed relative to its start.
        steps = [64, *([1] * 400)]
        self._check_parity(self._base_config(rotary=True), steps)

    def test_gpt_oss_shape_with_head_sink(self):
        # gpt-oss: attention sinks, RoPE, and alternating 128-token sliding-window layers.
        steps = [512, *([1] * 200)]
        self._check_parity(
            self._base_config(num_heads=8, kv_num_heads=2, head_size=64, rotary=True, has_head_sink=True), steps
        )

    @unittest.skipIf(not has_quantized_kv_cache(), "Quantized KV cache is not available, skipping test.")
    def test_int8_quantized_cache(self):
        # gpt-oss stores the cache as PER_CHANNEL int8; eviction and staging must move the
        # quantized rows around without dequantizing them.
        steps = [512, *([1] * 200)]
        self._check_parity(
            self._base_config(
                num_heads=8,
                kv_num_heads=2,
                head_size=64,
                rotary=True,
                has_head_sink=True,
                kv_cache_type="int8",
                k_quant_type="PER_CHANNEL",
                v_quant_type="PER_CHANNEL",
                kv_cache_bit_width=8,
            ),
            steps,
            rtol=5e-2,
            atol=1e-1,
        )

    def test_batch_one_packed_head_layout(self):
        steps = [200, *([1] * 300)]
        self._check_parity(self._base_config(batch_size=1, num_heads=4, kv_num_heads=4, head_size=128), steps)

    def test_capacity_equal_to_window_size(self):
        # C == W leaves no slack, so a multi-token step needs more entries than the cache can hold.
        # The op stages such a step, so this must still match a full cache exactly.
        capacity = self.window_size
        self._check_parity(
            self._base_config(batch_size=1), step_lengths=[32, 16, 1, 1], buffer_sequence_length=capacity
        )

    def test_capacity_larger_than_window(self):
        # CUDA evicts the minimum number of rows per step, which reproduces the documented layout
        # only when there is no slack above the window, so C > W is rejected.
        self._require_ep()

        with self.assertRaisesRegex(Exception, "requires the KV cache capacity.*to equal local_window_size"):
            self._check_parity(
                self._base_config(batch_size=1),
                step_lengths=[32, 1, 1],
                buffer_sequence_length=self.window_size + 8,
            )

    def test_capacity_too_small_is_rejected(self):
        self._require_ep()

        device = self.device
        torch_type = self.torch_type
        ort_type = self.ort_type
        # A cache shorter than the attention window can never hold everything the window covers.
        capacity = self.window_size - 1
        config = self._base_config(rope_cache_length=capacity)
        with self.assertRaisesRegex(Exception, "sliding_window_cache"):
            _windowed_run_steps(
                config,
                capacity,
                1,
                step_lengths=[32, 16],
                q_all=torch.zeros(
                    (config.batch_size, 48, config.num_heads, config.head_size), device=device, dtype=torch_type
                ),
                k_all=torch.zeros(
                    (config.batch_size, 48, config.kv_num_heads, config.head_size), device=device, dtype=torch_type
                ),
                v_all=torch.zeros(
                    (config.batch_size, 48, config.kv_num_heads, config.head_size), device=device, dtype=torch_type
                ),
                cos=None,
                sin=None,
                device=device,
                ort_type=ort_type,
                torch_type=torch_type,
                providers=self.providers,
            )

    def test_requires_local_window_size(self):
        self._require_ep()

        config = self._base_config(
            local_window_size=-1,
            sliding_window_cache=1,
            buffer_sequence_length=self.window_size + self.slack,
            rope_cache_length=self.window_size + self.slack,
        )
        with self.assertRaisesRegex(Exception, "sliding_window_cache"):
            _windowed_make_session(config, self.ort_type, providers=self.providers)


class TestGQAWindowedKvCacheCpu(TestGQAWindowedKvCache):
    """Same parity contract as the CUDA suite, run against the CPU GroupQueryAttention kernel."""

    device = "cpu"
    torch_type = torch.float32
    ort_type = TensorProto.FLOAT
    providers: typing.ClassVar[list[str]] = ["CPUExecutionProvider"]
    # The CPU kernel accepts any capacity at or above the window and uses the slack to amortize
    # compaction, so it is exercised with a capacity well above local_window_size.
    slack = 256

    def _require_ep(self):
        pass

    def _base_config(self, **overrides):
        # The float32 CPU kernel keeps an unquantized float32 cache by default.
        overrides.setdefault("kv_cache_type", "float32")
        return super()._base_config(**overrides)

    def test_capacity_larger_than_window(self):
        # CPU accepts slack above the window; the resident count then sawtooths between W and C
        # instead of staying at min(T, C). Exercised in depth by the two small-slack tests below.
        self._check_parity(
            self._base_config(batch_size=1),
            step_lengths=[32, 1, 1],
            buffer_sequence_length=self.window_size + 8,
        )

    def test_small_slack_many_compactions(self):
        # C == W + 8 reclaims only 9 rows per compaction, so a long decode run crosses the
        # compaction boundary dozens of times instead of once or twice.
        self._check_parity(
            self._base_config(), step_lengths=[64, *([1] * 400)], buffer_sequence_length=self.window_size + 8
        )

    def test_chunked_prefill_small_slack(self):
        # 32-token chunks onto a cache with 9 free rows: once the cache has filled, every chunk
        # drops rows its own first query still reads, so it must stage from a drifted append point.
        # GroupQueryAttention only allows a subsequent prompt (1 < S < T) at batch_size 1.
        self._check_parity(
            self._base_config(batch_size=1),
            step_lengths=[32] * 10 + [1] * 20,
            buffer_sequence_length=self.window_size + 8,
        )

    def test_attention_bias_with_position_ids(self):
        self._check_parity(
            self._base_config(
                rotary=True,
                has_position_ids=True,
                has_attention_bias=True,
                attention_bias_per_head=True,
            ),
            step_lengths=[64, *([1] * 400)],
        )

    def test_attention_bias_with_position_ids_non_flash(self):
        with scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", "1"):
            self._check_parity(
                self._base_config(
                    rotary=True,
                    has_position_ids=True,
                    has_attention_bias=True,
                    attention_bias_per_head=True,
                ),
                step_lengths=[self.window_size + self.slack, 1, 1],
            )

    def test_right_padded_chunked_prefill(self):
        steps = [(1, 32), 32, (1, 32), (7, 32), 1, 1]
        for disable_flash in ("0", "1"):
            for capacity in (self.window_size, self.window_size + 8):
                with scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", disable_flash):
                    self._check_parity(
                        self._base_config(batch_size=1, rotary=True),
                        step_lengths=steps,
                        buffer_sequence_length=capacity,
                    )

    def test_right_padded_chunked_prefill_past_capacity(self):
        # 137 valid tokens fill the cache (capacity 128 or 136), so the later padded steps start from a
        # nearly full cache: appending all S padded rows in place would run past the capacity.
        steps = [(1, 32), 32, (1, 32), (7, 32), 32, 32, 32, (1, 32), (3, 64), 1, (40, 64), (1, 64), 64, 1, 1]
        for disable_flash in ("0", "1"):
            for capacity in (self.window_size, self.window_size + 8):
                with scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", disable_flash):
                    self._check_parity(
                        self._base_config(batch_size=1, rotary=True),
                        step_lengths=steps,
                        buffer_sequence_length=capacity,
                    )

    def test_right_padded_chunked_prefill_int8(self):
        steps = [64, (1, 64), (5, 64), 1, 1]
        self._check_right_padded_int8(steps)

    def test_right_padded_chunked_prefill_int8_past_capacity(self):
        steps = [64, (1, 64), (5, 64), 64, (1, 64), (40, 64), (1, 64), 64, 1, 1]
        self._check_right_padded_int8(steps)

    def test_unpadded_chunked_prefill_capacity_bound(self):
        # Without query_seqlens, total_sequence_length is not a hint about the past length even when it is
        # the cache capacity: at the second step capacity - query_length = 384 is not the true past (300).
        for disable_flash in ("0", "1"):
            with scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", disable_flash):
                self._check_parity(
                    self._base_config(batch_size=1, rotary=True),
                    [300, 128, 1],
                    full_cache_length_bound=512,
                )

    def test_right_padded_chunked_prefill_capacity_bound(self):
        # Prompt of 300 in chunks of 128 on a 512-row cache. total_sequence_length is the cache capacity at
        # every step, which is only an upper bound of seqlens_k + 1 when query_seqlens is given. The last
        # chunk has 44 valid rows, then decode.
        for disable_flash in ("0", "1"):
            for capacity in (self.window_size, self.window_size + 8):
                with scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", disable_flash):
                    self._check_parity(
                        self._base_config(batch_size=1, rotary=True),
                        [128, 128, (44, 128), 1],
                        buffer_sequence_length=capacity,
                        full_cache_length_bound=512,
                    )

    def test_right_padded_chunked_prefill_features(self):
        # Eviction starts at the 5th chunk, so the padded steps also cross the windowed layout changes.
        steps = [(20, 32), 32, 32, 32, 32, (7, 32), 1, 1]
        # Without query_seqlens a first prompt reads only position_ids[0] and uses consecutive positions,
        # whereas a chunk that has query_seqlens honours every entry, also for the first chunk. A single
        # token comes first so that the unpadded reference reads the same positions.
        position_ids_steps = [1, (19, 32), *steps[1:]]
        features = (
            ("head_sink", {"has_head_sink": True}, steps),
            ("position_ids", {"has_position_ids": True}, position_ids_steps),
            ("softcap", {"softcap": 20.0}, steps),
            # The bias covers the padded total length, and its rows are those of the valid and padded queries.
            ("attention_bias", {"has_attention_bias": True, "attention_bias_per_head": True}, steps),
        )
        for disable_flash in ("0", "1"):
            for capacity in (self.window_size, self.window_size + 8):
                for feature, overrides, feature_steps in features:
                    with (
                        self.subTest(feature=feature, disable_flash=disable_flash, capacity=capacity),
                        scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", disable_flash),
                    ):
                        self._check_parity(
                            self._base_config(batch_size=1, rotary=True, **overrides),
                            step_lengths=feature_steps,
                            buffer_sequence_length=capacity,
                        )

    def test_query_seqlens_single_token_decode(self):
        parity_check_gqa_past(
            config=self._base_config(
                batch_size=2,
                past_kv_sequence_length=300,
                buffer_sequence_length=512,
                rope_cache_length=512,
                has_query_seqlens=True,
                rotary=True,
            ),
            ep="CPUExecutionProvider",
            device="cpu",
            torch_type=torch.float32,
            ort_type=TensorProto.FLOAT,
            causal=True,
            rtol=1e-3,
            atol=1e-3,
        )

    def _check_right_padded_int8(self, steps):
        for disable_flash in ("0", "1"):
            for capacity in (self.window_size, self.window_size + 8):
                with scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", disable_flash):
                    self._check_parity(
                        self._base_config(
                            batch_size=1,
                            rotary=True,
                            kv_cache_type="int8",
                            k_quant_type="PER_CHANNEL",
                            v_quant_type="PER_CHANNEL",
                            kv_cache_bit_width=8,
                        ),
                        step_lengths=steps,
                        buffer_sequence_length=capacity,
                        rtol=5e-2,
                        atol=1e-1,
                    )


class TestGQABatchedPaddedChunks(unittest.TestCase):
    """Compare ragged batches with independent, unpadded single-entry full-cache calls."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    @parameterized.expand(
        [
            (dtype, quantized, packed)
            for dtype in ("float32", "float16")
            for quantized in (False, "int8", "int4")
            for packed in (False, True)
        ]
    )
    def test_cpu_windowed_idle_entries(self, dtype, quantized, packed):
        for disable_flash in ("0", "1"):
            for alias in (False, True):
                with (
                    self.subTest(disable_flash=disable_flash, alias=alias),
                    scoped_env_var("ORT_GQA_DISABLE_FLASH_ATTENTION", disable_flash),
                ):
                    self._check_chunks("cpu", dtype, quantized, packed, 1023, alias)

    @parameterized.expand(
        [
            (kernel, dtype, packed)
            for kernel in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH")
            for dtype in ("float16", "bfloat16")
            for packed in (False, True)
        ]
    )
    def test_cuda_windowed_idle_entries(self, kernel, dtype, packed):
        if not has_sdpa_kernel(kernel):
            self.skipTest(f"{kernel} unavailable")
        with (
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0" if kernel == "FLASH_ATTENTION" else "1"),
            scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", "1" if kernel == "MATH" else "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
        ):
            kernels = get_sdpa_kernel_from_debug_info(
                lambda: self._check_chunks("cuda", dtype, False, packed, 512, True),
                all_kernels=True,
            )
        self.assertEqual(set(kernels), {kernel})

    @parameterized.expand(
        [
            (dtype, quantized, packed)
            for dtype in ("float16", "bfloat16")
            for quantized in ("int8", "int4")
            for packed in (False, True)
        ]
    )
    def test_cuda_quantized_idle_entries(self, dtype, quantized, packed):
        if not has_quantized_kv_cache() or not has_sdpa_kernel("FLASH_ATTENTION"):
            self.skipTest("Quantized FlashAttention unavailable")
        if quantized == "int4" and not has_int4_kv_cache:
            self.skipTest("INT4 KV cache unavailable")
        with (
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
        ):
            kernels = get_sdpa_kernel_from_debug_info(
                lambda: self._check_chunks("cuda", dtype, quantized, packed, 512, True),
                all_kernels=True,
            )
        self.assertEqual(set(kernels), {"FLASH_ATTENTION"})

    @parameterized.expand(["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"])
    def test_cuda_graph_device_query_lengths(self, kernel):
        if not has_sdpa_kernel(kernel):
            self.skipTest(f"{kernel} unavailable")
        with (
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "0" if kernel == "FLASH_ATTENTION" else "1"),
            scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", "1" if kernel == "MATH" else "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
            scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"),
        ):
            config = GQAConfig(
                batch_size=2,
                q_sequence_length=16,
                kv_sequence_length=16,
                num_heads=2,
                kv_num_heads=1,
                head_size=128,
                past_kv_sequence_length=16,
                buffer_sequence_length=16,
                local_window_size=16,
                sliding_window_cache=1,
                kv_cache_type="float16",
                has_query_seqlens=True,
            )
            options = SessionOptions()
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            session = InferenceSession(
                create_group_query_attention_graph_past(config, TensorProto.FLOAT16),
                options,
                providers=[(resolve_cuda_plugin_ep("CUDAExecutionProvider"), {"enable_cuda_graph": "1"})],
            )
            tensors = {
                "query": torch.zeros((2, 16, 256), device="cuda", dtype=torch.float16),
                "key": torch.zeros((2, 16, 128), device="cuda", dtype=torch.float16),
                "value": torch.ones((2, 16, 128), device="cuda", dtype=torch.float16),
                "past_key": torch.zeros((2, 1, 16, 128), device="cuda", dtype=torch.float16),
                "past_value": torch.zeros((2, 1, 16, 128), device="cuda", dtype=torch.float16),
                "seqlens_k": torch.tensor([15, 15], device="cuda", dtype=torch.int32),
                "query_seqlens": torch.tensor([16, 16], device="cuda", dtype=torch.int32),
                "total_sequence_length": torch.tensor([64], dtype=torch.int32),
            }
            output = torch.full((2, 16, 256), 17, device="cuda", dtype=torch.float16)
            binding = session.io_binding()
            for name, value in tensors.items():
                bind_tensor(
                    binding,
                    name,
                    value,
                    value.device,
                    TensorProto.INT32 if value.dtype == torch.int32 else TensorProto.FLOAT16,
                )
            bind_output_tensor(binding, "output", output, output.device, TensorProto.FLOAT16)
            for name in ("key", "value"):
                cache = tensors[f"past_{name}"]
                bind_output_tensor(binding, f"present_{name}", cache, cache.device, TensorProto.FLOAT16)

            def run():
                binding.synchronize_inputs()
                session.run_with_iobinding(binding)
                binding.synchronize_outputs()

            self.assertEqual(get_sdpa_kernel_from_debug_info(run), kernel)
            torch.testing.assert_close(output, torch.ones_like(output))
            before = [tensors[f"past_{name}"].clone() for name in ("key", "value")]
            tensors["query_seqlens"].copy_(torch.tensor([0, 3], device="cuda", dtype=torch.int32))
            tensors["seqlens_k"].copy_(torch.tensor([15, 18], device="cuda", dtype=torch.int32))
            for name in ("query", "key", "value"):
                tensors[name].fill_(float("nan"))
                tensors[name][1, :3].fill_(2 if name == "value" else 0)
            output.fill_(17)
            run()
            self.assertTrue(torch.all(output[0] == 17))
            self.assertTrue(torch.all(output[1, 3:] == 17))
            expected = torch.tensor([17 / 16, 18 / 16, 19 / 16], device="cuda", dtype=torch.float16)
            torch.testing.assert_close(output[1, :3], expected[:, None].expand(3, 256))
            for name, previous in zip(("key", "value"), before, strict=True):
                torch.testing.assert_close(tensors[f"past_{name}"][0], previous[0], rtol=0, atol=0)

            before = [tensors[f"past_{name}"].clone() for name in ("key", "value")]
            tensors["query_seqlens"].zero_()
            output.fill_(17)
            run()
            self.assertTrue(torch.all(output == 17))
            for name, previous in zip(("key", "value"), before, strict=True):
                torch.testing.assert_close(tensors[f"past_{name}"], previous, rtol=0, atol=0)

    def test_cuda_graph_capture_reuses_warm_cudnn_sdpa_plan(self):
        """cuDNN plan building is not capturable, but executing a cached plan is.

        The warm-up runs before CUDA graph capture build the plan on this thread, so the captured graph must keep
        cuDNN SDPA instead of switching to another kernel than the warm-up runs used.
        """
        if "CUDAExecutionProvider" not in get_available_providers() or not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        batch, q_len, past, capacity, heads, kv_heads, head_size = 1, 32, 32, 128, 4, 2, 128
        config = GQAConfig(
            batch_size=batch,
            q_sequence_length=q_len,
            kv_sequence_length=q_len,
            num_heads=heads,
            kv_num_heads=kv_heads,
            head_size=head_size,
            past_kv_sequence_length=past,
            buffer_sequence_length=capacity,
            kv_cache_type="float16",
        )
        generator = torch.Generator().manual_seed(34164)

        def random_tensor(*shape):
            return (torch.randn(shape, generator=generator) * 0.2).to(device="cuda", dtype=torch.float16)

        tensors = {
            "query": random_tensor(batch, q_len, heads * head_size),
            "key": random_tensor(batch, q_len, kv_heads * head_size),
            "value": random_tensor(batch, q_len, kv_heads * head_size),
            "past_key": random_tensor(batch, kv_heads, capacity, head_size),
            "past_value": random_tensor(batch, kv_heads, capacity, head_size),
            "seqlens_k": torch.tensor([past + q_len - 1], device="cuda", dtype=torch.int32),
            "total_sequence_length": torch.tensor([past + q_len], dtype=torch.int32),
        }
        model = create_group_query_attention_graph_past(config, TensorProto.FLOAT16)

        def make_runner(provider):
            options = SessionOptions()
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            session = InferenceSession(model, options, providers=[provider])
            output = torch.empty((batch, q_len, heads * head_size), device="cuda", dtype=torch.float16)
            binding = session.io_binding()
            for name, value in tensors.items():
                ort_type = TensorProto.INT32 if value.dtype == torch.int32 else TensorProto.FLOAT16
                bind_tensor(binding, name, value, value.device, ort_type)
            bind_output_tensor(binding, "output", output, output.device, TensorProto.FLOAT16)
            # The cache append rewrites the same rows on every run, so repeated runs see identical inputs.
            for name in ("key", "value"):
                cache = tensors[f"past_{name}"]
                bind_output_tensor(binding, f"present_{name}", cache, cache.device, TensorProto.FLOAT16)

            def run():
                binding.synchronize_inputs()
                session.run_with_iobinding(binding)
                binding.synchronize_outputs()
                return output.clone()

            return run

        provider = resolve_cuda_plugin_ep("CUDAExecutionProvider")
        with (
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "1"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO", "1"),
        ):
            eager = make_runner(provider)
            expected = []
            if get_sdpa_kernel_from_debug_info(lambda: expected.append(eager())) != "CUDNN_FLASH_ATTENTION":
                self.skipTest("cuDNN SDPA unavailable")
            graph = make_runner((provider, {"enable_cuda_graph": "1"}))
            outputs = []
            kernels = get_sdpa_kernel_from_debug_info(
                lambda: outputs.extend(graph() for _ in range(5)),
                all_kernels=True,
            )
        # Two warm-up runs and the capture run execute the kernel; the remaining runs replay the graph.
        self.assertEqual(kernels, ["CUDNN_FLASH_ATTENTION"] * 3)
        for output in outputs:
            torch.testing.assert_close(output, expected[0], rtol=0, atol=0)

    def test_cuda_mea_large_head_idle_entries(self):
        if not has_sdpa_kernel("EFFICIENT_ATTENTION"):
            self.skipTest("MemoryEfficientAttention unavailable")
        with (
            scoped_env_var("ORT_DISABLE_FLASH_ATTENTION", "1"),
            scoped_env_var("ORT_DISABLE_MEMORY_EFFICIENT_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_CUDNN_FLASH_ATTENTION", "0"),
            scoped_env_var("ORT_ENABLE_XQA", "0"),
            scoped_env_var("ORT_DISABLE_FLASH_DECODE", "1"),
        ):
            kernels = get_sdpa_kernel_from_debug_info(
                lambda: self._check_chunks("cuda", "float16", False, False, 512, True, head_size=512),
                all_kernels=True,
            )
        # The unpadded single-token reference can use math at this head size.
        self.assertIn("EFFICIENT_ATTENTION", kernels)
        self.assertLessEqual(set(kernels), {"EFFICIENT_ATTENTION", "MATH"})

    def _check_chunks(self, device, dtype, quantized, packed, capacity, alias, head_size=128):
        torch_type = TORCH_DTYPE_MAP[dtype]
        ort_type = ONNX_TENSOR_TYPE_MAP[dtype]
        cache_type = quantized or dtype
        cache_dtype = TORCH_DTYPE_MAP[cache_type]
        cache_ort_type = ONNX_TENSOR_TYPE_MAP[cache_type]
        full_capacity, window, heads, kv_heads = 2048, 512, 4, 2
        generator = torch.Generator().manual_seed(33505)
        sources = [
            (torch.randn((2, full_capacity, h * head_size), generator=generator) * 0.2).to(torch_type)
            for h in (heads, kv_heads, kv_heads)
        ]
        angle = torch.rand((full_capacity, head_size // 2), generator=generator) * (2 * math.pi)
        cos, sin = (
            torch.cos(angle).to(device=device, dtype=torch_type),
            torch.sin(angle).to(device=device, dtype=torch_type),
        )
        scales = [torch.tensor([0.02], device=device, dtype=torch.float32) for _ in range(2)]
        sessions = {}

        def make_session(batch, length, cache_capacity, windowed):
            key = (batch, length, cache_capacity, windowed)
            if key not in sessions:
                config = GQAConfig(
                    batch_size=batch,
                    q_sequence_length=length,
                    kv_sequence_length=length,
                    num_heads=heads,
                    kv_num_heads=kv_heads,
                    head_size=head_size,
                    past_kv_sequence_length=1,
                    buffer_sequence_length=cache_capacity,
                    local_window_size=window,
                    sliding_window_cache=int(windowed),
                    kv_cache_type=cache_type,
                    share_buffer=True,
                    has_query_seqlens=True,
                    packed=packed,
                    rotary=True,
                    rope_cache_length=full_capacity,
                    k_quant_type="PER_TENSOR" if quantized else "NONE",
                    v_quant_type="PER_TENSOR" if quantized else "NONE",
                    kv_cache_bit_width=(4 if cache_type == "int4" else 8) if quantized else 0,
                )
                options = SessionOptions()
                options.intra_op_num_threads = 2
                if device == "cuda":
                    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                providers = (
                    ["CPUExecutionProvider"] if device == "cpu" else [resolve_cuda_plugin_ep("CUDAExecutionProvider")]
                )
                sessions[key] = InferenceSession(
                    create_group_query_attention_graph_past(config, ort_type),
                    options,
                    providers=providers,
                )
            return sessions[key]

        def new_cache(batch, length):
            return [
                torch.full(
                    (batch, kv_heads, length, head_size // 2 if cache_type == "int4" else head_size),
                    0xF1 if cache_type == "int4" else (-121 if quantized else float("nan")),
                    dtype=cache_dtype,
                    device=device,
                )
                for _ in range(2)
            ]

        def run(entries, pasts, valids, length, cache, windowed, share):
            batch, cache_capacity = len(entries), cache[0].shape[2]
            inputs = []
            for source in sources:
                x = torch.full((batch, length, source.shape[-1]), float("nan"), dtype=torch_type)
                for b, (entry, past, valid) in enumerate(zip(entries, pasts, valids, strict=True)):
                    x[b, :valid] = source[entry, past : past + valid]
                inputs.append(x.to(device))
            query = torch.cat(inputs, dim=-1).contiguous() if packed else inputs[0]
            tensors = {
                "query": query,
                "past_key": cache[0],
                "past_value": cache[1],
                "seqlens_k": torch.tensor(
                    [p + q - 1 for p, q in zip(pasts, valids, strict=True)], dtype=torch.int32, device=device
                ),
                "query_seqlens": torch.tensor(valids, dtype=torch.int32, device=device),
                "total_sequence_length": torch.tensor([max(p + q for p, q in zip(pasts, valids, strict=True))]),
                "cos_cache": cos,
                "sin_cache": sin,
            }
            tensors["total_sequence_length"] = tensors["total_sequence_length"].to(torch.int32)
            if not packed:
                tensors.update(key=inputs[1], value=inputs[2])
            if quantized:
                tensors.update(k_scale=scales[0], v_scale=scales[1])
            sess = make_session(batch, length, cache_capacity, windowed)
            binding = sess.io_binding()
            for name, value in tensors.items():
                element_type = (
                    TensorProto.INT32
                    if value.dtype == torch.int32
                    else (cache_ort_type if name in ("past_key", "past_value") else ort_type)
                )
                if name in ("k_scale", "v_scale"):
                    element_type = TensorProto.FLOAT
                bind_tensor(binding, name, value, value.device, element_type)
            output = torch.full((batch, length, heads * head_size), 17, dtype=torch_type, device=device)
            present = cache if share else [torch.empty_like(x) for x in cache]
            bind_output_tensor(binding, "output", output, output.device, ort_type)
            for name, value in zip(("present_key", "present_value"), present, strict=True):
                bind_output_tensor(binding, name, value, value.device, cache_ort_type)
            binding.synchronize_inputs()
            sess.run_with_iobinding(binding)
            binding.synchronize_outputs()
            for b, valid in enumerate(valids):
                # The row guard must avoid even writing padded attention outputs.
                self.assertTrue(torch.all(output[b, valid:] == 17))
            return output, present

        def check_steps(steps):
            cache = new_cache(2, capacity)
            reference_caches = [new_cache(1, full_capacity), new_cache(1, full_capacity)]
            pasts = [0, 0]
            for length, valids in steps:
                before = [x.clone() for x in cache]
                actual, present = run([0, 1], pasts, valids, length, cache, True, alias)
                if not alias:
                    for old, original in zip(cache, before, strict=True):
                        torch.testing.assert_close(old, original, rtol=0, atol=0, equal_nan=True)
                cache = present
                for b, valid in enumerate(valids):
                    if valid:
                        expected, reference_caches[b] = run(
                            [b], [pasts[b]], [valid], valid, reference_caches[b], False, True
                        )
                        atol = 2e-3 if dtype == "bfloat16" else (3e-4 if dtype == "float16" else 1e-4)
                        torch.testing.assert_close(actual[b, :valid].float(), expected[0].float(), rtol=3e-3, atol=atol)
                    total = pasts[b] + valid
                    resident = _windowed_resident_count(total, capacity, window)
                    for current, reference, previous in zip(cache, reference_caches[b], before, strict=True):
                        torch.testing.assert_close(
                            current[b, :, :resident],
                            reference[0, :, total - resident : total],
                            rtol=0,
                            atol=0,
                        )
                        if valid == 0:
                            torch.testing.assert_close(
                                current[b, :, :resident], previous[b, :, :resident], rtol=0, atol=0
                            )
                pasts = [p + q for p, q in zip(pasts, valids, strict=True)]

        check_steps(
            [
                (512, [512, 512]),
                (512, [1, 512]),
                (512, [0, 1]),
                (512, [0, 0]),
                (1, [0, 1]),
                (1, [1, 1]),
                (512, [512, 0]),
            ]
        )
        # Equal totals do not imply equal past lengths or causal offsets.
        check_steps([(512, [128, 256]), (512, [385, 257])])


class TestQuerySeqlensQkOutputCpu(unittest.TestCase):
    """qk_output holds zeros, not scratch memory, in the columns past a batch entry's own total length."""

    num_heads = 2
    kv_num_heads = 1
    head_size = 64
    padded = 8
    capacity = 16

    def make_session(self, dtype, quantized, qk_output):
        ort_type = helper.np_dtype_to_tensor_dtype(numpy.dtype(dtype))
        cache_type = TensorProto.INT8 if quantized else ort_type
        q_hidden = self.num_heads * self.head_size
        kv_hidden = self.kv_num_heads * self.head_size
        cache_shape = [1, self.kv_num_heads, self.capacity, self.head_size]
        inputs = [
            helper.make_tensor_value_info("query", ort_type, [1, self.padded, q_hidden]),
            helper.make_tensor_value_info("key", ort_type, [1, self.padded, kv_hidden]),
            helper.make_tensor_value_info("value", ort_type, [1, self.padded, kv_hidden]),
            helper.make_tensor_value_info("past_key", cache_type, cache_shape),
            helper.make_tensor_value_info("past_value", cache_type, cache_shape),
            helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("query_seqlens", TensorProto.INT32, [1]),
        ]
        names = ["query", "key", "value", "past_key", "past_value", "seqlens_k", "total_sequence_length"]
        names += ["", "", "", "", ""]  # cos_cache, sin_cache, position_ids, attention_bias, head_sink
        attributes = {"num_heads": self.num_heads, "kv_num_heads": self.kv_num_heads, "causal": 1}
        if quantized:
            inputs += [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in ("k_scale", "v_scale")]
            names += ["k_scale", "v_scale"]
            attributes.update(k_quant_type="PER_TENSOR", v_quant_type="PER_TENSOR", kv_cache_bit_width=8)
        else:
            names += ["", ""]
        names += ["", "", "query_seqlens"]  # q_norm_weight, k_norm_weight

        outputs = [
            helper.make_tensor_value_info("output", ort_type, [1, self.padded, q_hidden]),
            helper.make_tensor_value_info("present_key", cache_type, cache_shape),
            helper.make_tensor_value_info("present_value", cache_type, cache_shape),
            helper.make_tensor_value_info("output_qk", ort_type, [1, self.num_heads, self.padded, self.capacity]),
        ]
        node = helper.make_node(
            "GroupQueryAttention",
            names,
            [out.name for out in outputs],
            domain="com.microsoft",
            qk_output=qk_output,
            **attributes,
        )
        model = helper.make_model(
            helper.make_graph([node], "query-seqlens-qk-output", inputs, outputs),
            opset_imports=[helper.make_opsetid("com.microsoft", 1)],
            ir_version=10,
        )
        return InferenceSession(model.SerializeToString(), SessionOptions(), providers=["CPUExecutionProvider"])

    @parameterized.expand(
        [
            (dtype, quantized, qk_output)
            for dtype in (numpy.float32, numpy.float16)
            for quantized in (False, True)
            for qk_output in (1, 2)
        ]
    )
    def test_unattended_columns_are_zero(self, dtype, quantized, qk_output):
        session = self.make_session(dtype, quantized, qk_output)
        rng = numpy.random.default_rng(0)
        cache_shape = (1, self.kv_num_heads, self.capacity, self.head_size)
        feeds = {
            "query": rng.standard_normal((1, self.padded, self.num_heads * self.head_size)).astype(dtype),
            "key": rng.standard_normal((1, self.padded, self.kv_num_heads * self.head_size)).astype(dtype),
            "value": rng.standard_normal((1, self.padded, self.kv_num_heads * self.head_size)).astype(dtype),
            "total_sequence_length": numpy.asarray([self.capacity], dtype=numpy.int32),
        }
        if quantized:
            feeds["past_key"] = rng.integers(-8, 8, cache_shape).astype(numpy.int8)
            feeds["past_value"] = rng.integers(-8, 8, cache_shape).astype(numpy.int8)
            feeds["k_scale"] = numpy.asarray([0.05], dtype=numpy.float32)
            feeds["v_scale"] = numpy.asarray([0.05], dtype=numpy.float32)
        else:
            feeds["past_key"] = rng.standard_normal(cache_shape).astype(dtype)
            feeds["past_value"] = rng.standard_normal(cache_shape).astype(dtype)

        def run(total, valid):
            feeds["seqlens_k"] = numpy.asarray([total - 1], dtype=numpy.int32)
            feeds["query_seqlens"] = numpy.asarray([valid], dtype=numpy.int32)
            return session.run(None, feeds)[3]

        # (T, Q): a lone valid row, a padded chunk that has a past, and a full chunk whose total stays below X.
        for total, valid in ((1, 1), (5, 3), (9, 8)):
            # A call with T == X scores every column, so the scratch the arena hands to the next call is dirty.
            run(self.capacity, self.padded)
            qk = run(total, valid).astype(numpy.float32)
            with self.subTest(total=total, valid=valid):
                numpy.testing.assert_array_equal(qk[..., total:], 0)
                self.assertTrue(numpy.isfinite(qk[..., :valid, :total]).all())
                if qk_output == 2:
                    numpy.testing.assert_allclose(qk[..., :valid, :total].sum(-1), 1.0, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
