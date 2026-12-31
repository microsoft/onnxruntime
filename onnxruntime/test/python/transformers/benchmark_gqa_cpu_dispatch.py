#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Measure non-quantized CPU GQA dispatch with shared past/present buffers.

Run this script in separate, alternating processes with PYTHONPATH pointing at
each build to compare. Pin both processes to the same physical cores. Warm mode
reports the median of batch means, not isolated calls; evicted mode touches a
buffer larger than LLC before every call, outside the timed interval.

Example:
  python benchmark_gqa_cpu_dispatch.py --heads 8 --kv-heads 8 --lengths 1024,2048,4096,8192,16384,32768
  python benchmark_gqa_cpu_dispatch.py --cache evicted --calls 5 --dtype fp16
"""

import argparse
import json
import time

import numpy as np
from onnx import TensorProto, helper

import onnxruntime as ort


def make_case(heads, kv_heads, length, sequence, dtype, threads, spinning):
    head_size = 128
    dt = np.float32 if dtype == "fp32" else np.float16
    ft = TensorProto.FLOAT if dtype == "fp32" else TensorProto.FLOAT16
    rng = np.random.default_rng(42)
    shapes = {
        "q": (1, sequence, heads * head_size),
        "k": (1, sequence, kv_heads * head_size),
        "v": (1, sequence, kv_heads * head_size),
        "pk": (1, kv_heads, length, head_size),
        "pv": (1, kv_heads, length, head_size),
    }
    data = {n: (rng.standard_normal(s) * 0.25).astype(dt) for n, s in shapes.items()}
    data["sl"] = np.array([length - 1], np.int32)
    data["tot"] = np.array([length], np.int32)
    names = ["q", "k", "v", "pk", "pv", "sl", "tot"]
    inputs = [
        helper.make_tensor_value_info(n, TensorProto.INT32 if n in ("sl", "tot") else ft, data[n].shape) for n in names
    ]
    outputs = [
        helper.make_tensor_value_info("o", ft, [1, sequence, heads * head_size]),
        helper.make_tensor_value_info("prk", ft, shapes["pk"]),
        helper.make_tensor_value_info("prv", ft, shapes["pv"]),
    ]
    node = helper.make_node(
        "GroupQueryAttention",
        names,
        [x.name for x in outputs],
        domain="com.microsoft",
        num_heads=heads,
        kv_num_heads=kv_heads,
    )
    model = helper.make_model(
        helper.make_graph([node], "gqa_dispatch", inputs, outputs),
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", str(spinning))
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    binding = session.io_binding()
    for name in names:
        binding.bind_cpu_input(name, data[name])
    output = np.empty((1, sequence, heads * head_size), dtype=dt)
    values = [ort.OrtValue.ortvalue_from_numpy(x) for x in (output, data["pk"], data["pv"])]
    for name, value in zip(("o", "prk", "prv"), values, strict=True):
        binding.bind_ortvalue_output(name, value)
    # Keep numpy buffers and OrtValues alive through the timed calls.
    return session, binding, data, values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--lengths", default="1024,2048,4096,8192,16384,32768")
    parser.add_argument("--sequence", type=int, default=1)
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--spinning", type=int, choices=(0, 1), default=1)
    parser.add_argument("--cache", choices=("warm", "evicted"), default="warm")
    parser.add_argument("--batches", type=int, default=9)
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--evict-mb", type=int, default=512)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    if (
        args.heads <= 0
        or args.kv_heads <= 0
        or args.heads % args.kv_heads
        or args.sequence <= 0
        or any(n < args.sequence for n in lengths)
        or min(args.threads, args.batches, args.calls, args.evict_mb) <= 0
    ):
        parser.error("dimensions, thread and iteration counts must be positive; heads must divide into KV groups")
    eviction = np.ones(args.evict_mb * 1024 * 1024 // 4, np.float32) if args.cache == "evicted" else None
    for length in lengths:
        session, binding, data, values = make_case(
            args.heads, args.kv_heads, length, args.sequence, args.dtype, args.threads, args.spinning
        )
        for _ in range(20):
            session.run_with_iobinding(binding)
        batches = []
        for _ in range(args.batches):
            if eviction is None:
                start = time.perf_counter_ns()
                for _ in range(args.calls):
                    session.run_with_iobinding(binding)
                elapsed = time.perf_counter_ns() - start
            else:
                elapsed = 0
                for _ in range(args.calls):
                    eviction += 1
                    start = time.perf_counter_ns()
                    session.run_with_iobinding(binding)
                    elapsed += time.perf_counter_ns() - start
            batches.append(elapsed / args.calls / 1e6)
        print(
            json.dumps(
                {
                    **vars(args),
                    "length": length,
                    "ms": float(np.median(batches)),
                    "batches_ms": batches,
                    "finite": bool(np.isfinite(values[0].numpy()).all()),
                    "build": ort.get_build_info(),
                }
            ),
            flush=True,
        )
        del session, binding, data, values


if __name__ == "__main__":
    main()
