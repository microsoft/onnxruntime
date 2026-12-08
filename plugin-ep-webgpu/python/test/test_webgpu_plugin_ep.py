#!/usr/bin/env python3

# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Smoke test for the onnxruntime-ep-webgpu Python package.

Tests:
1. Package import and library path resolution
2. EP registration with ONNX Runtime
3. Device discovery
4. Inference with a simple Mul model (requires WebGPU-capable hardware)
5. Registering the EP library again after it was unregistered
6. Using and releasing a session after its EP library was unregistered

The inference test is skipped gracefully if no WebGPU device is available
(e.g., on CPU-only build agents), unless ORT_WEBGPU_TEST_REQUIRE_EP_DEVICE is enabled.
"""

import os
import platform
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

import onnxruntime as ort


def read_bool_environment_variable(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


VERBOSE = read_bool_environment_variable("ORT_TEST_VERBOSE")
REQUIRE_EP_DEVICE = read_bool_environment_variable("ORT_WEBGPU_TEST_REQUIRE_EP_DEVICE")
REQUIRE_AGILITY_SDK = read_bool_environment_variable("ORT_WEBGPU_TEST_REQUIRE_AGILITY_SDK")


def debug_print(*args, **kwargs):
    """Print only when ORT_TEST_VERBOSE is set to a truthy value."""
    if VERBOSE:
        print(*args, **kwargs)


def print_ep_devices(ep_devices):
    """Print the EP and hardware properties for each discovered device."""

    for index, ep_device in enumerate(ep_devices):
        device = ep_device.device
        print(f"  EP device [{index}]:")
        print(f"    EP: name={ep_device.ep_name!r}, vendor={ep_device.ep_vendor!r}")
        print(f"    EP metadata: {ep_device.ep_metadata!r}")
        print(f"    EP options: {ep_device.ep_options!r}")
        print(
            f"    Hardware: type={device.type!r}, vendor_id={device.vendor_id}, "
            f"vendor={device.vendor!r}, device_id={device.device_id}"
        )
        print(f"    Hardware metadata: {device.metadata!r}")


def create_mul_model(output_dir: Path) -> Path:
    """Create a simple Mul model in `output_dir` and return the path to the saved .onnx file."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])
    z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 3])

    mul_node = helper.make_node("Mul", inputs=["x", "y"], outputs=["z"])

    graph = helper.make_graph([mul_node], "mul_graph", [x, y], [z])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7

    model_path = output_dir / "mul.onnx"
    onnx.save(model, str(model_path))
    return model_path


def print_environment_info():
    """Print diagnostic information about the runtime environment."""
    print(f"  Python: {sys.version}")
    print(f"  Platform: {platform.platform()}")
    print(f"  Architecture: {platform.machine()}")
    print(f"  ONNX Runtime version: {ort.__version__}")
    print(f"  ONNX Runtime location: {ort.__file__}")
    print(f"  Available providers (built-in): {ort.get_available_providers()}")
    # Print relevant environment variables
    for var in sorted(os.environ):
        lower = var.lower()
        if any(kw in lower for kw in ["onnx", "ort", "gpu", "cuda", "vulkan", "webgpu", "dawn", "path", "ld_library"]):
            print(f"  ENV {var}={os.environ[var]}")


def test_import_and_library_path():
    """Test that the package imports and the library path is valid."""
    import onnxruntime_ep_webgpu as webgpu_ep  # noqa: PLC0415  # `import` should be at the top-level of a file.

    debug_print(f"  Package location: {webgpu_ep.__file__}")
    pkg_dir = Path(webgpu_ep.__file__).parent
    debug_print(f"  Package directory contents: {sorted(p.name for p in pkg_dir.iterdir())}")

    lib_path = webgpu_ep.get_library_path()
    assert Path(lib_path).is_file(), f"Library path does not exist: {lib_path}"
    print(f"OK: Library path: {lib_path}")

    d3d12_dir = pkg_dir / "D3D12"
    if platform.system() == "Windows" and (REQUIRE_AGILITY_SDK or d3d12_dir.exists()):
        for filename in ("D3D12Core.dll", "d3d12SDKLayers.dll"):
            assert (d3d12_dir / filename).is_file(), f"D3D12 Agility SDK binary is missing: {filename}"
        print(f"OK: D3D12 Agility SDK binaries: {d3d12_dir}")

    ep_name = webgpu_ep.get_ep_name()
    assert ep_name == "WebGpuExecutionProvider", f"Unexpected EP name: {ep_name}"
    print(f"OK: EP name: {ep_name}")

    ep_names = webgpu_ep.get_ep_names()
    assert ep_names == ["WebGpuExecutionProvider"], f"Unexpected EP names: {ep_names}"
    print(f"OK: EP names: {ep_names}")


def get_webgpu_ep_device(ep_name: str):
    """Return the first WebGPU EP device, or None if there is none and a device is not required."""
    all_ep_devices = ort.get_ep_devices()

    if VERBOSE:
        print("\n--- ORT EP devices ---")
        print_ep_devices(all_ep_devices)

    webgpu_ep_devices = [d for d in all_ep_devices if d.ep_name == ep_name]
    print(f"Found {len(webgpu_ep_devices)} WebGPU EP device(s)")

    if not webgpu_ep_devices:
        if REQUIRE_EP_DEVICE:
            raise RuntimeError("No WebGPU EP devices available, but ORT_WEBGPU_TEST_REQUIRE_EP_DEVICE is enabled")
        return None

    # WebGPU selects the GPU independently, so any non-virtual WebGPU EP device is sufficient here.
    return webgpu_ep_devices[0]


def create_session(ep_device, model_path: Path) -> ort.InferenceSession:
    """Create a session that runs the model with the WebGPU EP device."""
    sess_options = ort.SessionOptions()
    sess_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    sess_options.add_provider_for_devices([ep_device], {})
    assert sess_options.has_providers(), "SessionOptions should have providers after add_provider_for_devices"
    sess = ort.InferenceSession(model_path, sess_options=sess_options)
    debug_print(f"  Session providers: {sess.get_providers()}")
    return sess


def run_and_check(sess: ort.InferenceSession):
    """Run the Mul model and check its output."""
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    y = np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]], dtype=np.float32)
    outputs = sess.run(None, {"x": x, "y": y})
    np.testing.assert_allclose(outputs[0], x * y, rtol=1e-5, atol=1e-5)


def test_registration_and_inference():
    """Test EP registration, device discovery, and inference."""
    import onnxruntime_ep_webgpu as webgpu_ep  # noqa: PLC0415  # `import` should be at the top-level of a file.

    lib_path = webgpu_ep.get_library_path()
    ep_name = webgpu_ep.get_ep_name()
    registration_name = "webgpu_plugin_test"

    # Register the plugin EP
    debug_print(f"  Registering library: {lib_path}")
    debug_print(f"  Library file size: {Path(lib_path).stat().st_size} bytes")
    ort.register_execution_provider_library(registration_name, lib_path)
    print(f"OK: Registered EP library as '{registration_name}'")

    try:
        webgpu_ep_device = get_webgpu_ep_device(ep_name)
        if webgpu_ep_device is None:
            print("SKIP: No WebGPU EP devices available — skipping inference test")
            return

        with tempfile.TemporaryDirectory() as model_dir:
            model_path = create_mul_model(Path(model_dir))
            debug_print(f"  Model path: {model_path}")
            sess = create_session(webgpu_ep_device, model_path)
            print("OK: InferenceSession created")

            run_and_check(sess)
            print("OK: Inference result matches expected output")

            del sess
            print("OK: Session released")

    finally:
        ort.unregister_execution_provider_library(registration_name)
        print(f"OK: Unregistered EP library '{registration_name}'")


def test_reregistration():
    """Test that the EP library works when it is registered again after it was unregistered.

    The library may stay loaded after it is unregistered, so its process-wide state must be torn down in a way that
    allows it to be set up again.
    """
    import onnxruntime_ep_webgpu as webgpu_ep  # noqa: PLC0415  # `import` should be at the top-level of a file.

    lib_path = webgpu_ep.get_library_path()
    ep_name = webgpu_ep.get_ep_name()

    with tempfile.TemporaryDirectory() as model_dir:
        model_path = create_mul_model(Path(model_dir))
        for cycle in range(2):
            registration_name = f"webgpu_plugin_reregistration_test_{cycle}"
            ort.register_execution_provider_library(registration_name, lib_path)
            try:
                webgpu_ep_device = get_webgpu_ep_device(ep_name)
                if webgpu_ep_device is None:
                    print("SKIP: No WebGPU EP devices available — skipping re-registration test")
                    return

                sess = create_session(webgpu_ep_device, model_path)
                run_and_check(sess)
                del sess
            finally:
                ort.unregister_execution_provider_library(registration_name)
            print(f"OK: Registration {cycle + 1} ran inference and was unregistered")


def test_session_outlives_registration():
    """Test that a session can still be used and released after its EP library is unregistered.

    The C API requires sessions to be released before their EP library is unregistered, but hosts don't always do that,
    e.g. when they release the environment first. The EP library then keeps itself loaded and logs an error.
    """
    import onnxruntime_ep_webgpu as webgpu_ep  # noqa: PLC0415  # `import` should be at the top-level of a file.

    lib_path = webgpu_ep.get_library_path()
    ep_name = webgpu_ep.get_ep_name()
    registration_name = "webgpu_plugin_outlived_registration_test"

    with tempfile.TemporaryDirectory() as model_dir:
        model_path = create_mul_model(Path(model_dir))
        ort.register_execution_provider_library(registration_name, lib_path)
        registered = True
        try:
            webgpu_ep_device = get_webgpu_ep_device(ep_name)
            if webgpu_ep_device is None:
                print("SKIP: No WebGPU EP devices available — skipping session lifetime test")
                return

            sess = create_session(webgpu_ep_device, model_path)
            run_and_check(sess)

            ort.unregister_execution_provider_library(registration_name)
            registered = False
            print("OK: Unregistered EP library while a session is alive")

            run_and_check(sess)
            print("OK: Inference result matches expected output after unregistering")

            del sess
            print("OK: Session released after unregistering")
        finally:
            if registered:
                ort.unregister_execution_provider_library(registration_name)


def main():
    print("=== WebGPU Plugin EP Python Package Test ===")

    if VERBOSE:
        # Set verbose ORT logging so ORT internals are visible in CI logs
        ort.set_default_logger_severity(0)

        print("\n--- Environment ---")
        print_environment_info()

    print("\n--- Test 1: Import and library path ---")
    test_import_and_library_path()

    print("\n--- Test 2: Registration and inference ---")
    test_registration_and_inference()

    print("\n--- Test 3: Re-registration ---")
    test_reregistration()

    print("\n--- Test 4: Session outlives its registration ---")
    test_session_outlives_registration()

    print("\n=== All tests passed ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nFAILED: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
