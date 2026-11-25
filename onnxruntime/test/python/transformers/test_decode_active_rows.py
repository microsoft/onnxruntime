# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Active rows of a captured decode verify window (CUDA run config entry ep.cuda.decode_active_rows_ptr).

A Run that captures a CUDA graph with the entry makes the captured kernels read the active row count from the
int64 device word at that address on every replay. Here the GatedDeltaNet staged decode kernel (the Qwen3.8 verify
geometry) must then match a reference run of only the active tokens: the same output prefix, zero later outputs, the
final state after the active tokens and their captured transitions. Eager Runs and Runs without the entry compute
every row.
"""

import unittest

import numpy as np
from onnx import TensorProto, helper

import onnxruntime as ort

try:
    import torch
except ImportError:
    torch = None

ACTIVE_ROWS_ENTRY = "ep.cuda.decode_active_rows_ptr"
WINDOW = 8
NUM_HEADS_QK, NUM_HEADS_V, HEAD_SIZE = 16, 48, 128
CAPACITY = 8
PACKED_WIDTH = (2 * NUM_HEADS_QK + NUM_HEADS_V) * HEAD_SIZE
DECAY_WIDTH, KEY_WIDTH, DELTA_WIDTH = NUM_HEADS_V, NUM_HEADS_QK * HEAD_SIZE, NUM_HEADS_V * HEAD_SIZE
UPDATE_WIDTH = CAPACITY * (DECAY_WIDTH + KEY_WIDTH + DELTA_WIDTH)
STATE_SHAPE = (1, NUM_HEADS_V, HEAD_SIZE, HEAD_SIZE)
OUTPUT_NAMES = ("output", "final_state", "state_update")


def has_cuda_graph_device():
    return torch is not None and torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()


def named_outputs(outputs):
    return dict(zip(OUTPUT_NAMES, outputs, strict=True))


def gdn_model(tokens):
    f16, f32 = TensorProto.FLOAT16, TensorProto.FLOAT
    inputs = [
        helper.make_tensor_value_info("qkv", f16, [tokens, PACKED_WIDTH]),
        helper.make_tensor_value_info("decay", f16, [tokens, NUM_HEADS_V]),
        helper.make_tensor_value_info("beta", f16, [tokens, NUM_HEADS_V]),
        helper.make_tensor_value_info("initial_state", f32, list(STATE_SHAPE)),
        helper.make_tensor_value_info("a_log", f32, [NUM_HEADS_V]),
        helper.make_tensor_value_info("dt_bias", f32, [NUM_HEADS_V]),
        helper.make_tensor_value_info("capture_count", TensorProto.INT32, [1]),
    ]
    outputs = [
        helper.make_tensor_value_info("output", f16, [tokens, NUM_HEADS_V, HEAD_SIZE]),
        helper.make_tensor_value_info("final_state", f32, list(STATE_SHAPE)),
        helper.make_tensor_value_info("state_update", f32, [1, UPDATE_WIDTH]),
    ]
    node = helper.make_node(
        "GatedDeltaNet",
        ["qkv", "", "", "", "decay", "beta", "initial_state", "a_log", "dt_bias", "capture_count"],
        ["output", "final_state", "state_update"],
        domain="com.microsoft",
        gate_activation="softplus",
        beta_activation="sigmoid",
        qk_l2_norm=1,
        state_update_capacity=CAPACITY,
    )
    graph = helper.make_graph([node], "gdn_active_rows", inputs, outputs)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    return model.SerializeToString()


def make_inputs(rng):
    return {
        "qkv": rng.standard_normal((WINDOW, PACKED_WIDTH), dtype=np.float32).astype(np.float16),
        "decay": rng.standard_normal((WINDOW, NUM_HEADS_V), dtype=np.float32).astype(np.float16),
        "beta": rng.standard_normal((WINDOW, NUM_HEADS_V), dtype=np.float32).astype(np.float16),
        "initial_state": rng.standard_normal(STATE_SHAPE, dtype=np.float32) * np.float32(0.1),
        "a_log": np.log(rng.uniform(1.0, 8.0, NUM_HEADS_V)).astype(np.float32),
        "dt_bias": rng.standard_normal(NUM_HEADS_V, dtype=np.float32) * np.float32(0.5),
        "capture_count": np.array([CAPACITY], dtype=np.int32),
    }


def first_tokens(inputs, tokens):
    return {k: v[:tokens] if k in ("qkv", "decay", "beta") else v for k, v in inputs.items()}


def captured_transitions(state_update, count):
    """The decay, key and delta factors of the first `count` captured transitions."""
    row = state_update.reshape(-1)
    key_start = CAPACITY * DECAY_WIDTH
    delta_start = key_start + CAPACITY * KEY_WIDTH
    return (
        row[: count * DECAY_WIDTH],
        row[key_start : key_start + count * KEY_WIDTH],
        row[delta_start : delta_start + count * DELTA_WIDTH],
    )


def eager_session():
    return ort.InferenceSession(gdn_model(WINDOW), providers=["CUDAExecutionProvider"])


def run_options_with_word(address):
    options = ort.RunOptions()
    options.add_run_config_entry(ACTIVE_ROWS_ENTRY, str(address))
    return options


class GraphSession:
    """A CUDA graph session with every input and output bound to a fixed device buffer."""

    def __init__(self, inputs, run_options=None):
        self.session = ort.InferenceSession(
            gdn_model(WINDOW), providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})]
        )
        self.run_options = run_options
        self.binding = self.session.io_binding()
        self.buffers = {}
        for name, value in inputs.items():
            self._bind(name, torch.from_numpy(value).cuda(), value.dtype, self.binding.bind_input)
        for name, shape, dtype in (
            ("output", (WINDOW, NUM_HEADS_V, HEAD_SIZE), np.float16),
            ("final_state", STATE_SHAPE, np.float32),
            ("state_update", (1, UPDATE_WIDTH), np.float32),
        ):
            buffer = torch.empty(shape, dtype=getattr(torch, np.dtype(dtype).name), device="cuda")
            self._bind(name, buffer, dtype, self.binding.bind_output)

    def _bind(self, name, buffer, dtype, bind):
        self.buffers[name] = buffer
        bind(name, "cuda", 0, dtype, list(buffer.shape), buffer.data_ptr())

    def run(self):
        # NaN outputs show which values a replay wrote.
        for name in OUTPUT_NAMES:
            self.buffers[name].fill_(float("nan"))
        torch.cuda.synchronize()
        self.session.run_with_iobinding(self.binding, self.run_options)
        return {name: self.buffers[name].cpu().numpy() for name in OUTPUT_NAMES}


@unittest.skipIf(not has_cuda_graph_device(), reason="requires the CUDA execution provider and torch with CUDA")
class TestGatedDeltaNetActiveRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = make_inputs(np.random.default_rng(2026))
        cls.full = named_outputs(eager_session().run(None, cls.inputs))
        cls.references = {WINDOW: cls.full}
        for tokens in range(1, WINDOW):
            session = ort.InferenceSession(gdn_model(tokens), providers=["CUDAExecutionProvider"])
            outputs = session.run(None, first_tokens(cls.inputs, tokens))
            cls.references[tokens] = named_outputs(outputs)

    def setUp(self):
        self.word = torch.zeros(1, dtype=torch.int64, device="cuda")

    def set_word(self, value):
        self.word.fill_(value)
        torch.cuda.synchronize()

    def assert_full_window(self, outputs):
        for name in ("output", "final_state"):
            np.testing.assert_array_equal(outputs[name], self.full[name], err_msg=name)
        for actual, expected in zip(
            captured_transitions(outputs["state_update"], CAPACITY),
            captured_transitions(self.full["state_update"], CAPACITY),
            strict=True,
        ):
            np.testing.assert_array_equal(actual, expected)

    def test_replay_reads_active_rows(self):
        graph = GraphSession(self.inputs, run_options_with_word(self.word.data_ptr()))
        # 0, the window and values outside [1, window) keep every row.
        for value in (0, 3, WINDOW, 1, 7, 5, -1, WINDOW + 4, 2):
            active = value if 0 < value < WINDOW else WINDOW
            with self.subTest(word=value):
                self.set_word(value)
                outputs = graph.run()
                reference = self.references[active]
                np.testing.assert_array_equal(outputs["output"][:active], reference["output"])
                np.testing.assert_array_equal(outputs["output"][active:], 0)
                np.testing.assert_array_equal(outputs["final_state"], reference["final_state"])
                # capture_count asks for the whole window; only the active transitions are captured.
                for actual, expected in zip(
                    captured_transitions(outputs["state_update"], active),
                    captured_transitions(reference["state_update"], active),
                    strict=True,
                ):
                    np.testing.assert_array_equal(actual, expected)

    def test_eager_run_computes_every_row(self):
        self.set_word(3)
        outputs = eager_session().run(None, self.inputs, run_options_with_word(self.word.data_ptr()))
        self.assert_full_window(named_outputs(outputs))

    def test_capture_without_entry_computes_every_row(self):
        bound = GraphSession(self.inputs, run_options_with_word(self.word.data_ptr()))
        unbound = GraphSession(self.inputs)
        self.set_word(3)
        np.testing.assert_array_equal(bound.run()["output"][3:], 0)
        for _ in range(2):  # the capture, then a replay
            self.assert_full_window(unbound.run())

    def test_zero_address_is_no_word(self):
        graph = GraphSession(self.inputs, run_options_with_word(0))
        for _ in range(2):
            self.assert_full_window(graph.run())

    def test_malformed_entry_is_rejected(self):
        session = eager_session()
        for value in ("word", "-8", "0x1000", str(self.word.data_ptr() + 4), "18446744073709551616"):
            with self.subTest(value=value), self.assertRaisesRegex(Exception, ACTIVE_ROWS_ENTRY):
                session.run(None, self.inputs, run_options_with_word(value))


if __name__ == "__main__":
    unittest.main()
