// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/platform/linux/drm_device_discovery.h"

#include <filesystem>
#include <fstream>
#include <string_view>

#include "gtest/gtest.h"
#include "test/util/include/asserts.h"

namespace fs = std::filesystem;

namespace onnxruntime::test {

namespace {

class DrmDeviceDiscoveryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    temp_dir_ = fs::temp_directory_path() / "ort_drm_discovery_test";
    fs::remove_all(temp_dir_);
    fs::create_directories(temp_dir_);
  }

  void TearDown() override {
    fs::remove_all(temp_dir_);
  }

  fs::path temp_dir_;
};

void CreatePlatformDrmCard(const fs::path& card_path, std::string_view driver) {
  fs::create_directories(card_path / "device");
  std::ofstream uevent(card_path / "device" / "uevent");
  uevent << "DRIVER=" << driver << "\n";
}

// A GPU described by the device tree: no PCI attributes, but a render node next to its card node.
void CreateDeviceTreeGpu(const fs::path& card_path, std::string_view driver, std::string_view compatible) {
  fs::create_directories(card_path / "device" / "drm" / "renderD128");
  std::ofstream uevent(card_path / "device" / "uevent");
  uevent << "DRIVER=" << driver << "\nOF_NAME=gpu\nOF_COMPATIBLE_0=" << compatible << "\n";
}

}  // namespace

TEST_F(DrmDeviceDiscoveryTest, DetectsJetsonGpuAndSkipsOtherPlatformCards) {
  CreatePlatformDrmCard(temp_dir_ / "card0", "nvgpu");
  CreatePlatformDrmCard(temp_dir_ / "card1", "amdgpu");
  CreatePlatformDrmCard(temp_dir_ / "card2", "nvgpu-extra");
  fs::create_directories(temp_dir_ / "card3" / "device");

  std::vector<drm_device_discovery::GpuSysfsPathInfo> gpu_paths;
  ASSERT_STATUS_OK(drm_device_discovery::DetectGpuSysfsPaths(temp_dir_, gpu_paths));

  ASSERT_EQ(gpu_paths.size(), 1u);
  EXPECT_EQ(gpu_paths[0].card_idx, 0u);
  EXPECT_EQ(gpu_paths[0].platform_gpu_vendor_id, 0x10deu);
}

TEST_F(DrmDeviceDiscoveryTest, DetectsJetsonOrinPlatformGpu) {
  CreatePlatformDrmCard(temp_dir_ / "card1", "nv_platform");

  std::vector<drm_device_discovery::GpuSysfsPathInfo> gpu_paths;
  ASSERT_STATUS_OK(drm_device_discovery::DetectGpuSysfsPaths(temp_dir_, gpu_paths));

  ASSERT_EQ(gpu_paths.size(), 1u);
  EXPECT_EQ(gpu_paths[0].card_idx, 1u);
  EXPECT_EQ(gpu_paths[0].platform_gpu_vendor_id, 0x10deu);
}

TEST_F(DrmDeviceDiscoveryTest, CreatesIntegratedNvidiaDeviceForJetsonGpu) {
  CreatePlatformDrmCard(temp_dir_ / "card1", "nvgpu");

  std::vector<drm_device_discovery::GpuSysfsPathInfo> gpu_paths;
  ASSERT_STATUS_OK(drm_device_discovery::DetectGpuSysfsPaths(temp_dir_, gpu_paths));
  ASSERT_EQ(gpu_paths.size(), 1u);

  OrtHardwareDevice gpu_device{};
  ASSERT_STATUS_OK(drm_device_discovery::GetGpuDeviceFromSysfs(gpu_paths[0], gpu_device));

  EXPECT_EQ(gpu_device.type, OrtHardwareDeviceType_GPU);
  EXPECT_EQ(gpu_device.vendor_id, 0x10deu);
  EXPECT_EQ(gpu_device.device_id, 0u);
  EXPECT_EQ(gpu_device.metadata.Entries().at("card_idx"), "1");
  EXPECT_EQ(gpu_device.metadata.Entries().at("Discrete"), "0");
  EXPECT_EQ(gpu_device.metadata.Entries().find("pci_bus_id"), gpu_device.metadata.Entries().end());
}

TEST_F(DrmDeviceDiscoveryTest, DetectsDeviceTreeGpuAndSkipsItsDisplayController) {
  CreateDeviceTreeGpu(temp_dir_ / "card1", "asahi", "apple,agx-g13s");
  // The display controller is a separate DRM card. It has no render node.
  CreateDeviceTreeGpu(temp_dir_ / "card2", "apple-drm", "apple,display-subsystem");
  fs::remove(temp_dir_ / "card2" / "device" / "drm" / "renderD128");

  std::vector<drm_device_discovery::GpuSysfsPathInfo> gpu_paths;
  ASSERT_STATUS_OK(drm_device_discovery::DetectGpuSysfsPaths(temp_dir_, gpu_paths));
  ASSERT_EQ(gpu_paths.size(), 1u);

  OrtHardwareDevice gpu_device{};
  ASSERT_STATUS_OK(drm_device_discovery::GetGpuDeviceFromSysfs(gpu_paths[0], gpu_device));

  EXPECT_EQ(gpu_device.type, OrtHardwareDeviceType_GPU);
  EXPECT_EQ(gpu_device.vendor_id, 0x106bu);
  EXPECT_EQ(gpu_device.device_id, 0u);
  EXPECT_EQ(gpu_device.metadata.Entries().at("card_idx"), "1");
  EXPECT_EQ(gpu_device.metadata.Entries().at("Discrete"), "0");
  EXPECT_EQ(gpu_device.metadata.Entries().find("pci_bus_id"), gpu_device.metadata.Entries().end());
}

TEST_F(DrmDeviceDiscoveryTest, ReportsUnknownVendorForOtherDeviceTreeGpus) {
  CreateDeviceTreeGpu(temp_dir_ / "card0", "panthor", "arm,mali-valhall-csf");

  std::vector<drm_device_discovery::GpuSysfsPathInfo> gpu_paths;
  ASSERT_STATUS_OK(drm_device_discovery::DetectGpuSysfsPaths(temp_dir_, gpu_paths));
  ASSERT_EQ(gpu_paths.size(), 1u);

  OrtHardwareDevice gpu_device{};
  ASSERT_STATUS_OK(drm_device_discovery::GetGpuDeviceFromSysfs(gpu_paths[0], gpu_device));

  EXPECT_EQ(gpu_device.type, OrtHardwareDeviceType_GPU);
  EXPECT_EQ(gpu_device.vendor_id, 0u);
}

TEST_F(DrmDeviceDiscoveryTest, SkipsVirtualDeviceWithRenderNode) {
  CreatePlatformDrmCard(temp_dir_ / "card0", "vgem");
  fs::create_directories(temp_dir_ / "card0" / "device" / "drm" / "renderD128");

  std::vector<drm_device_discovery::GpuSysfsPathInfo> gpu_paths;
  ASSERT_STATUS_OK(drm_device_discovery::DetectGpuSysfsPaths(temp_dir_, gpu_paths));

  EXPECT_TRUE(gpu_paths.empty());
}

}  // namespace onnxruntime::test
