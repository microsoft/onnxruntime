package onnxruntime

import (
	"context"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func closeEPResource(t *testing.T, resource io.Closer) {
	t.Helper()
	if err := resource.Close(); err != nil {
		t.Errorf("close plugin resource: %v", err)
	}
}

func pluginDevice(t *testing.T, registration, path string, gpu bool) *EPDevice {
	t.Helper()
	if err := RegisterExecutionProviderLibrary(registration, path); err != nil {
		t.Fatalf("register plugin %q: %v", path, err)
	}
	t.Cleanup(func() {
		if err := UnregisterExecutionProviderLibrary(registration); err != nil {
			t.Errorf("unregister plugin: %v", err)
		}
	})
	devices, err := GetEPDevices()
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range devices {
		matches := d.EPName() == registration && d.Device().Type() == HardwareDeviceTypeCPU
		if gpu {
			matches = strings.Contains(strings.ToLower(d.EPName()), "webgpu") && d.Device().Type() == HardwareDeviceTypeGPU
		}
		if matches {
			version, err := GetVersion()
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("ORT %s API %d, EP %s vendor %s, hardware %s IDs %d/%d, EP metadata %v, hardware metadata %v", version, APIVersion(), d.EPName(), d.EPVendor(), d.Device().Vendor(), d.Device().VendorID(), d.Device().DeviceID(), d.EPMetadata(), d.Device().Metadata())
			return d
		}
	}
	t.Fatalf("plugin %q has no matching device (GPU required: %v)", path, gpu)
	return nil
}

func pluginOptions(t *testing.T, d *EPDevice) *SessionOptions {
	t.Helper()
	o, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { closeEPResource(t, o) })
	for _, err := range []error{
		o.AppendExecutionProviderV2([]*EPDevice{d}, nil),
		o.SetGraphOptimizationLevel(GraphOptimizationLevelDisableAll),
		o.AddConfigEntry("session.disable_cpu_ep_fallback", "1"),
	} {
		if err != nil {
			t.Fatal(err)
		}
	}
	return o
}

func runPluginMul(t *testing.T, s *Session) {
	t.Helper()
	a, err := CreateTensor([]int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	if err != nil {
		t.Fatal(err)
	}
	defer closeEPResource(t, a)
	b, err := CreateTensor([]int64{2, 3}, []float32{10, 20, 30, 40, 50, 60})
	if err != nil {
		t.Fatal(err)
	}
	defer closeEPResource(t, b)
	outputs, err := s.Run(context.Background(), map[string]*Tensor{"A": a, "B": b}, nil)
	defer func() {
		for _, output := range outputs {
			closeEPResource(t, output)
		}
	}()
	if err != nil {
		t.Fatal(err)
	}
	output := outputs["C"]
	if output == nil {
		t.Fatal("Mul output C is missing")
	}
	data, err := TensorData[float32](output)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(data, []float32{10, 40, 90, 160, 250, 360}) || !reflect.DeepEqual(output.Shape(), []int64{2, 3}) {
		t.Fatalf("Mul output %v shape %v", data, output.Shape())
	}
}

func pluginInferenceLifecycle(t *testing.T, path, registration string, gpu bool) {
	t.Helper()
	d := pluginDevice(t, registration, path, gpu)
	o := pluginOptions(t, d)
	if err := o.EnableProfiling(filepath.Join(t.TempDir(), "plugin_profile")); err != nil {
		t.Fatal(err)
	}
	s, err := NewSession(testdataPath("mul_f32.onnx"), o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { closeEPResource(t, s) })
	runPluginMul(t, s)
	profile, err := s.EndProfiling()
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(profile)
	if err != nil {
		t.Fatal(err)
	}
	if err := checkPluginProfile(data, d.EPName()); err != nil {
		t.Fatal(err)
	}
	t.Logf("profile %s proves compute on %s", profile, d.EPName())
	closeEPResource(t, s)
	closeEPResource(t, o)
	if err := UnregisterExecutionProviderLibrary(registration); err != nil {
		t.Fatal(err)
	}
	devices, err := GetEPDevices()
	if err != nil {
		t.Fatal(err)
	}
	for _, remaining := range devices {
		if remaining.EPName() == d.EPName() {
			t.Fatalf("unregistered EP %s still discovered", d.EPName())
		}
	}
	stale, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer closeEPResource(t, stale)
	if err := stale.AppendExecutionProviderV2([]*EPDevice{d}, nil); err == nil {
		t.Fatal("stale device token accepted")
	}
	if err := RegisterExecutionProviderLibrary(registration, path); err != nil {
		t.Fatal(err)
	}
	if err := stale.AppendExecutionProviderV2([]*EPDevice{d}, nil); err == nil {
		t.Fatal("stale device token accepted")
	}
	devices, err = GetEPDevices()
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, current := range devices {
		if current.EPName() == d.EPName() {
			found = true
		}
	}
	if !found {
		t.Fatal("reregistered plugin was not discovered")
	}
	// The registered library remains for the cleanup registered by pluginDevice.
}

func TestEPWebGPUIntegration(t *testing.T) {
	path := integrationPluginPath(t, "ORT_TEST_WEBGPU_EP_PATH")
	pluginInferenceLifecycle(t, path, "go_webgpu_ep", true)
}

func copyPluginDirectory(t *testing.T, path string) string {
	t.Helper()
	pathToCopy := path
	source := filepath.Dir(path)
	destination := filepath.Join(t.TempDir(), "插件-é")
	err := filepath.WalkDir(source, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		relative, err := filepath.Rel(source, path)
		if err != nil {
			return err
		}
		target := filepath.Join(destination, relative)
		if entry.IsDir() {
			if path != source {
				return filepath.SkipDir
			}
			return os.MkdirAll(target, 0700)
		}
		name := entry.Name()
		if name != filepath.Base(pathToCopy) && !strings.HasSuffix(name, ".dll") && !strings.HasSuffix(name, ".dylib") && !strings.HasSuffix(name, ".so") && !strings.Contains(name, ".so.") {
			return nil
		}
		// Resolve library symlinks so the copy preserves adjacent runtime dependencies.
		info, err := os.Stat(path)
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("unsupported plugin dependency %s", path)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return os.WriteFile(target, data, info.Mode().Perm())
	})
	if err != nil {
		t.Fatal(err)
	}
	return filepath.Join(destination, filepath.Base(path))
}

func TestEPPluginIntegration(t *testing.T) {
	path := integrationPluginPath(t, "ORT_TEST_PLUGIN_EP_PATH")
	pluginInferenceLifecycle(t, copyPluginDirectory(t, path), "go_example_ep", false)
}
