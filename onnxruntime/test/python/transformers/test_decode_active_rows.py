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


def gdn_model(tokens, capacity=CAPACITY, pending=False):
    f16, f32 = TensorProto.FLOAT16, TensorProto.FLOAT
    update_width = capacity * (DECAY_WIDTH + KEY_WIDTH + DELTA_WIDTH)
    inputs = [
        helper.make_tensor_value_info("qkv", f16, [tokens, PACKED_WIDTH]),
        helper.make_tensor_value_info("decay", f16, [tokens, NUM_HEADS_V]),
        helper.make_tensor_value_info("beta", f16, [tokens, NUM_HEADS_V]),
        helper.make_tensor_value_info("initial_state", f32, list(STATE_SHAPE)),
        helper.make_tensor_value_info("a_log", f32, [NUM_HEADS_V]),
        helper.make_tensor_value_info("dt_bias", f32, [NUM_HEADS_V]),
        helper.make_tensor_value_info("capture_count", TensorProto.INT32, [1]),
    ]
    node_inputs = ["qkv", "", "", "", "decay", "beta", "initial_state", "a_log", "dt_bias", "capture_count"]
    if pending:
        inputs += [
            helper.make_tensor_value_info("pending_state_update", f32, [1, update_width]),
            helper.make_tensor_value_info("pending_count", TensorProto.INT32, [1]),
        ]
        node_inputs += ["", "pending_state_update", "pending_count"]
    outputs = [
        helper.make_tensor_value_info("output", f16, [tokens, NUM_HEADS_V, HEAD_SIZE]),
        helper.make_tensor_value_info("final_state", f32, list(STATE_SHAPE)),
        helper.make_tensor_value_info("state_update", f32, [1, update_width]),
    ]
    node = helper.make_node(
        "GatedDeltaNet",
        node_inputs,
        ["output", "final_state", "state_update"],
        domain="com.microsoft",
        gate_activation="softplus",
        beta_activation="sigmoid",
        qk_l2_norm=1,
        state_update_capacity=capacity,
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


@unittest.skipIf(not has_cuda_graph_device(), reason="requires the CUDA execution provider and torch with CUDA")
class TestGatedDeltaNetDeferredActiveRows(unittest.TestCase):
    """A padded replay whose capture covers every active token defers the row, as an eager run of those tokens does.

    The capture buffer (capacity 4) is smaller than the window (8) but holds the active prefix (3 tokens). Deciding
    deferral against the padded window instead would commit the active tokens and also return them for replay.
    """

    CAPACITY = 4

    def test_padded_replay_defers_active_prefix(self):
        rng = np.random.default_rng(2027)
        active, kept = 3, 2
        width = self.CAPACITY * (DECAY_WIDTH + KEY_WIDTH + DELTA_WIDTH)
        inputs = make_inputs(rng)
        inputs["capture_count"] = np.array([active], dtype=np.int32)
        # Pending transitions from a previous verify step: the plain capture of `kept` earlier tokens.
        previous = ort.InferenceSession(gdn_model(kept, self.CAPACITY), providers=["CUDAExecutionProvider"])
        prev_inputs = first_tokens(make_inputs(rng), kept)
        prev_inputs["capture_count"] = np.array([kept], dtype=np.int32)
        inputs["pending_state_update"] = previous.run(None, prev_inputs)[2]
        inputs["pending_count"] = np.array([kept], dtype=np.int32)

        eager = ort.InferenceSession(gdn_model(active, self.CAPACITY, True), providers=["CUDAExecutionProvider"])
        reference = named_outputs(eager.run(None, first_tokens(inputs, active)))

        session = ort.InferenceSession(
            gdn_model(WINDOW, self.CAPACITY, True), providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})]
        )
        word = torch.zeros(1, dtype=torch.int64, device="cuda")
        binding = session.io_binding()
        buffers = {}
        for name, value in inputs.items():
            buffers[name] = torch.from_numpy(value).cuda()
            binding.bind_input(name, "cuda", 0, value.dtype, list(value.shape), buffers[name].data_ptr())
        for name, shape, dtype in (
            ("output", (WINDOW, NUM_HEADS_V, HEAD_SIZE), torch.float16),
            ("final_state", STATE_SHAPE, torch.float32),
            ("state_update", (1, width), torch.float32),
        ):
            buffers[name] = torch.empty(shape, dtype=dtype, device="cuda")
            binding.bind_output(
                name,
                "cuda",
                0,
                np.float16 if dtype == torch.float16 else np.float32,
                list(shape),
                buffers[name].data_ptr(),
            )
        run_options = run_options_with_word(word.data_ptr())
        torch.cuda.synchronize()
        for _ in range(3):  # warm-up runs and the capture compute the whole window
            session.run_with_iobinding(binding, run_options)
        word.fill_(active)
        buffers["final_state"].fill_(float("nan"))
        torch.cuda.synchronize()
        session.run_with_iobinding(binding, run_options)
        torch.cuda.synchronize()

        np.testing.assert_allclose(
            buffers["output"][:active].cpu().numpy().astype(np.float32),
            reference["output"].astype(np.float32),
            rtol=1e-3,
            atol=1e-3,
        )
        # Deferred: final_state is the state after the pending transitions, before the active tokens.
        np.testing.assert_allclose(buffers["final_state"].cpu().numpy(), reference["final_state"], rtol=1e-5, atol=1e-5)
        row = buffers["state_update"].cpu().numpy().reshape(-1)
        ref_row = reference["state_update"].reshape(-1)
        for start, section in (
            (0, DECAY_WIDTH),
            (self.CAPACITY * DECAY_WIDTH, KEY_WIDTH),
            (self.CAPACITY * (DECAY_WIDTH + KEY_WIDTH), DELTA_WIDTH),
        ):
            np.testing.assert_allclose(
                row[start : start + active * section], ref_row[start : start + active * section], rtol=1e-3, atol=1e-3
            )


def qmoe_offload_model(tokens, hidden=256, inter=128, experts=8, top_k=2, block_size=32):
    rng = np.random.default_rng(202604)
    bf16 = TensorProto.BFLOAT16
    fc1_n = 2 * inter
    # SM80-prepacked INT4 layout required by QMoEOffload admission: fc1=[E, H, I], fc2=[E, I, H/2].
    fc1_packed = rng.integers(0, 256, size=(experts, hidden, inter), dtype=np.uint8)
    fc2_packed = rng.integers(0, 256, size=(experts, inter, hidden // 2), dtype=np.uint8)
    fc1_s = (np.float32(0.01) + np.float32(0.002) * np.arange(experts, dtype=np.float32)[:, None, None]) * np.ones(
        (experts, fc1_n, hidden // block_size), dtype=np.float32
    )
    fc2_s = (np.float32(0.01) + np.float32(0.002) * np.arange(experts, dtype=np.float32)[:, None, None]) * np.ones(
        (experts, hidden, inter // block_size), dtype=np.float32
    )
    fc1_s_bf16 = torch.from_numpy(fc1_s).to(torch.bfloat16).view(torch.uint16).numpy()
    fc2_s_bf16 = torch.from_numpy(fc2_s).to(torch.bfloat16).view(torch.uint16).numpy()
    node = helper.make_node(
        "QMoE",
        inputs=["input", "router_probs", "fc1_W", "fc1_S", "", "fc2_W", "fc2_S", ""],
        outputs=["output"],
        name="qmoe_active_rows",
        domain="com.microsoft",
        k=top_k,
        normalize_routing_weights=1,
        activation_type="swiglu",
        swiglu_fusion=1,
        expert_weight_bits=4,
        quant_type="int",
        block_size=block_size,
        weights_prepacked=1,
    )
    graph = helper.make_graph(
        [node],
        "qmoe_offload_active_rows",
        [
            helper.make_tensor_value_info("input", bf16, [tokens, hidden]),
            helper.make_tensor_value_info("router_probs", bf16, [tokens, experts]),
        ],
        [helper.make_tensor_value_info("output", bf16, [tokens, hidden])],
        initializer=[
            helper.make_tensor("fc1_W", TensorProto.UINT8, list(fc1_packed.shape), fc1_packed.tobytes(), raw=True),
            helper.make_tensor("fc2_W", TensorProto.UINT8, list(fc2_packed.shape), fc2_packed.tobytes(), raw=True),
            helper.make_tensor("fc1_S", bf16, list(fc1_s.shape), fc1_s_bf16.tobytes(), raw=True),
            helper.make_tensor("fc2_S", bf16, list(fc2_s.shape), fc2_s_bf16.tobytes(), raw=True),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    return model.SerializeToString()


@unittest.skipIf(not has_cuda_graph_device(), reason="requires the CUDA execution provider and torch with CUDA")
class TestQMoEOffloadActiveRows(unittest.TestCase):
    HIDDEN = 256
    EXPERTS = 8

    def _make_offload_options(self):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.add_session_config_entry("session.moe.offload.mode", "required")
        # H=256, I=128, INT4 b32: fixed=64 B, slot=55304 B -> 6 slots admits 4 resident + 2 spare (4 cold on CPU).
        so.add_session_config_entry("session.moe.offload.device_expert_bytes", str(64 + 6 * 55304))
        so.add_session_config_entry("session.moe.offload.reserve_device_bytes", "0")
        return so

    def test_qmoe_offload_replay_skips_poisoned_inactive_rows(self):
        if torch.cuda.get_device_capability(0)[0] < 8:
            self.skipTest("QMoEOffload BF16 requires SM80+")
        model_full = qmoe_offload_model(WINDOW, hidden=self.HIDDEN, experts=self.EXPERTS)
        word = torch.zeros(1, dtype=torch.int64, device="cuda")
        run_opts = run_options_with_word(word.data_ptr())

        graph_sess = ort.InferenceSession(
            model_full,
            self._make_offload_options(),
            providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})],
        )
        x_buf = torch.randn((WINDOW, self.HIDDEN), dtype=torch.bfloat16, device="cuda")
        r_buf = torch.randn((WINDOW, self.EXPERTS), dtype=torch.bfloat16, device="cuda")
        y_buf = torch.empty((WINDOW, self.HIDDEN), dtype=torch.bfloat16, device="cuda")

        binding = graph_sess.io_binding()
        binding.bind_input("input", "cuda", 0, TensorProto.BFLOAT16, list(x_buf.shape), x_buf.data_ptr())
        binding.bind_input("router_probs", "cuda", 0, TensorProto.BFLOAT16, list(r_buf.shape), r_buf.data_ptr())
        binding.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, list(y_buf.shape), y_buf.data_ptr())

        # Capture the graph with active_rows = 0 (all rows active on capture).
        word.fill_(0)
        torch.cuda.synchronize()
        graph_sess.run_with_iobinding(binding, run_opts)
        torch.cuda.synchronize()

        for active in (2, 5, 1, 7):
            ref_sess = ort.InferenceSession(
                qmoe_offload_model(active, hidden=self.HIDDEN, experts=self.EXPERTS),
                self._make_offload_options(),
                providers=["CUDAExecutionProvider"],
            )
            x_act = torch.randn((active, self.HIDDEN), dtype=torch.bfloat16, device="cuda")
            r_act = torch.randn((active, self.EXPERTS), dtype=torch.bfloat16, device="cuda")
            ref_y = torch.empty((active, self.HIDDEN), dtype=torch.bfloat16, device="cuda")
            ref_b = ref_sess.io_binding()
            ref_b.bind_input("input", "cuda", 0, TensorProto.BFLOAT16, list(x_act.shape), x_act.data_ptr())
            ref_b.bind_input("router_probs", "cuda", 0, TensorProto.BFLOAT16, list(r_act.shape), r_act.data_ptr())
            ref_b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, list(ref_y.shape), ref_y.data_ptr())
            ref_sess.run_with_iobinding(ref_b)
            torch.cuda.synchronize()

            # Poison inactive rows [active, WINDOW) with NaN inputs and NaN router logits; if QMoEOffload failed to
            # honor ep.cuda.decode_active_rows_ptr, SoftmaxTopK would emit -1 and the CPU doorbell would fail.
            x_buf[:active].copy_(x_act)
            x_buf[active:].fill_(float("nan"))
            r_buf[:active].copy_(r_act)
            r_buf[active:].fill_(float("nan"))
            y_buf.fill_(float("nan"))
            word.fill_(active)
            torch.cuda.synchronize()

            graph_sess.run_with_iobinding(binding, run_opts)
            torch.cuda.synchronize()

            np.testing.assert_allclose(
                y_buf[:active].float().cpu().numpy(),
                ref_y.float().cpu().numpy(),
                rtol=2e-2,
                atol=2e-2,
            )
            np.testing.assert_array_equal(y_buf[active:].float().cpu().numpy(), 0.0)


if __name__ == "__main__":
    unittest.main()
