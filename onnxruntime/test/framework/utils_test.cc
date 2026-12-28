// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "gtest/gtest.h"
#include "core/framework/utils.h"

namespace onnxruntime {
namespace test {

constexpr OrtDevice::VendorId kTestVendor1 = 0x1234;
constexpr OrtDevice::VendorId kTestVendor2 = 0x5678;

static OrtDevice Cpu() {
  return OrtDevice{OrtDevice::CPU, OrtDevice::MemType::DEFAULT, OrtDevice::VendorIds::NONE, 0};
}

static OrtDevice HostAccessible(OrtDevice::VendorId vendor, OrtDevice::DeviceId id,
                                OrtDevice::Alignment align = 0) {
  return OrtDevice{OrtDevice::NPU, OrtDevice::MemType::HOST_ACCESSIBLE, vendor, id, align};
}

static OrtDevice Default(OrtDevice::VendorId vendor, OrtDevice::DeviceId id,
                         OrtDevice::Alignment align = 0) {
  return OrtDevice{OrtDevice::NPU, OrtDevice::MemType::DEFAULT, vendor, id, align};
}

TEST(CanSourceSatisfyTargetTest, CpuSourceHostAccessibleTarget) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(Cpu(), HostAccessible(kTestVendor1, 0)));
}

TEST(CanSourceSatisfyTargetTest, HostAccessibleSourceCpuTarget) {
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(HostAccessible(kTestVendor1, 0), Cpu()));
}

// src == tgt early return: identical devices are always compatible
TEST(CanSourceSatisfyTargetTest, BothHostAccessibleSameDevice) {
  auto dev = HostAccessible(kTestVendor1, 0, 16);
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(dev, dev));
}

TEST(CanSourceSatisfyTargetTest, BothHostAccessibleDifferentId) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0), HostAccessible(kTestVendor1, 1)));
}

TEST(CanSourceSatisfyTargetTest, BothHostAccessibleDifferentVendor) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0), HostAccessible(kTestVendor2, 0)));
}

TEST(CanSourceSatisfyTargetTest, HostAccessibleToDefaultSameDevice) {
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0), Default(kTestVendor1, 0)));
}

TEST(CanSourceSatisfyTargetTest, HostAccessibleToDefaultAlignmentSatisfied) {
  // src alignment >= tgt alignment: compatible
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0, 64), Default(kTestVendor1, 0, 32)));
}

TEST(CanSourceSatisfyTargetTest, HostAccessibleToDefaultAlignmentInsufficient) {
  // src alignment < tgt alignment: incompatible
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0, 16), Default(kTestVendor1, 0, 64)));
}

TEST(CanSourceSatisfyTargetTest, HostAccessibleToDefaultSrcAlignmentZero) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0, 0), Default(kTestVendor1, 0, 64)));
}

TEST(CanSourceSatisfyTargetTest, HostAccessibleToDefaultTgtAlignmentZero) {
  // 0 = unspecified, treated as wildcard
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0, 16), Default(kTestVendor1, 0, 0)));
}

TEST(CanSourceSatisfyTargetTest, HostAccessibleToDefaultDifferentDeviceId) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0), Default(kTestVendor1, 1)));
}

TEST(CanSourceSatisfyTargetTest, DefaultToHostAccessibleRejected) {
  // Reversed direction: CPU cannot read DEFAULT (device-only) memory
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      Default(kTestVendor1, 0), HostAccessible(kTestVendor1, 0)));
}

TEST(CanSourceSatisfyTargetTest, DefaultToDefaultRejected) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      Default(kTestVendor1, 0), Default(kTestVendor2, 0)));
}

// Early return: identical CPU devices are always compatible.
TEST(CanSourceSatisfyTargetTest, CpuToCpuIdentical) {
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(Cpu(), Cpu()));
}

// Early return: identical DEFAULT devices on the same physical device are compatible.
TEST(CanSourceSatisfyTargetTest, DefaultToDefaultSameDevice) {
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(Default(kTestVendor1, 0), Default(kTestVendor1, 0)));
}

// Both HOST_ACCESSIBLE, same physical device — alignment variations (not the early-return path
// because src and tgt differ in alignment, so src != tgt).
TEST(CanSourceSatisfyTargetTest, BothHostAccessibleSameDeviceAlignmentSatisfied) {
  EXPECT_TRUE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0, 64), HostAccessible(kTestVendor1, 0, 32)));
}

TEST(CanSourceSatisfyTargetTest, BothHostAccessibleSameDeviceAlignmentInsufficient) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0, 16), HostAccessible(kTestVendor1, 0, 32)));
}

TEST(CanSourceSatisfyTargetTest, BothHostAccessibleSameDeviceSrcAlignmentZero) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0, 0), HostAccessible(kTestVendor1, 0, 32)));
}

// HOST_ACCESSIBLE → DEFAULT: same device id but different vendor fails is_same_physical_device.
TEST(CanSourceSatisfyTargetTest, HostAccessibleToDefaultDifferentVendor) {
  EXPECT_FALSE(utils::CanSourceSatisfyTarget(
      HostAccessible(kTestVendor1, 0), Default(kTestVendor2, 0)));
}

TEST(FinalizeCopyInfoForFetchesTest, DefaultToUnallocated) {
  // If the user has not allocated an output tensor, the pointer in fetch_alloc_info should remain
  // as a nullptr, the fetch_copy_info target_device will remain default-constructed (i.e. CPU),
  // and a copy should be requested.
  std::vector<MLValueCopyInfo> fetch_copy_info = {{Default(kTestVendor1, 0), {}}};
  std::vector<const OrtDevice*> fetch_alloc_info_vector = {nullptr};
  gsl::span<const OrtDevice* const> fetch_alloc_info(fetch_alloc_info_vector);

  EXPECT_TRUE(utils::FinalizeCopyInfoForFetches(fetch_alloc_info, fetch_copy_info));

  std::vector<OrtValue> fetches = {OrtValue()};

  std::vector<OrtValue> device_fetches;
  utils::PopulateDeviceFetches(fetch_copy_info, fetches, device_fetches);

  ASSERT_EQ(device_fetches.size(), 1);
  EXPECT_FALSE(device_fetches[0].IsAllocated());
}

TEST(FinalizeCopyInfoForFetchesTest, DefaultToCPU) {
  // If the user has provided a CPU output tensor, the pointer in fetch_alloc_info
  // should point to a CPU device, and a copy should be requested.
  const auto device = Cpu();
  std::vector<MLValueCopyInfo> fetch_copy_info = {{Default(kTestVendor1, 0), {}}};
  std::vector<const OrtDevice*> fetch_alloc_info_vector = {&device};
  gsl::span<const OrtDevice* const> fetch_alloc_info(fetch_alloc_info_vector);

  EXPECT_TRUE(utils::FinalizeCopyInfoForFetches(fetch_alloc_info, fetch_copy_info));

  // Allocate a dummy output tensor.
  std::vector<OrtValue> fetches = {OrtValue()};
  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape({2, 2}), allocator, fetches[0]);

  std::vector<OrtValue> device_fetches;
  utils::PopulateDeviceFetches(fetch_copy_info, fetches, device_fetches);

  ASSERT_EQ(device_fetches.size(), 1);
  EXPECT_FALSE(device_fetches[0].IsAllocated());
}

TEST(FinalizeCopyInfoForFetchesTest, DefaultToHostAccessible) {
  // If the user has provided a HOST_ACCESSIBLE output tensor, the pointer in fetch_alloc_info
  // should point to a HOST_ACCESSIBLE device, and a copy should be requested, but elided by
  // PopulateDeviceFetches.
  const auto device = HostAccessible(kTestVendor1, 0);
  std::vector<MLValueCopyInfo> fetch_copy_info = {{Default(kTestVendor1, 0), {}}};
  std::vector<const OrtDevice*> fetch_alloc_info_vector = {&device};
  gsl::span<const OrtDevice* const> fetch_alloc_info(fetch_alloc_info_vector);

  EXPECT_TRUE(utils::FinalizeCopyInfoForFetches(fetch_alloc_info, fetch_copy_info));

  // Allocate a dummy output tensor. Note that this does not actually match the device info, but for
  // this test that should not matter.
  std::vector<OrtValue> fetches = {OrtValue()};
  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape({2, 2}), allocator, fetches[0]);

  std::vector<OrtValue> device_fetches;
  utils::PopulateDeviceFetches(fetch_copy_info, fetches, device_fetches);

  ASSERT_EQ(device_fetches.size(), 1);
  EXPECT_TRUE(device_fetches[0].IsAllocated());
  EXPECT_EQ(device_fetches[0], fetches[0]);
}

TEST(FinalizeCopyInfoForFetchesTest, DefaultToMixed) {
  // If the user has provided mixed devices for multiple outputs, there could be an overall copy
  // required, but some copies may still be elided.
  const auto cpu_device = Cpu();
  const auto host_accessible_device = HostAccessible(kTestVendor1, 0);
  std::vector<MLValueCopyInfo> fetch_copy_info = {{Default(kTestVendor1, 0), {}},
                                                  {Default(kTestVendor1, 0), {}}};
  std::vector<const OrtDevice*> fetch_alloc_info_vector = {&cpu_device, &host_accessible_device};
  gsl::span<const OrtDevice* const> fetch_alloc_info(fetch_alloc_info_vector);

  EXPECT_TRUE(utils::FinalizeCopyInfoForFetches(fetch_alloc_info, fetch_copy_info));

  // Allocate dummy output tensor. Note that these do not actually match both device infos, but for
  // this test that should not matter.
  std::vector<OrtValue> fetches = {OrtValue(), OrtValue()};
  AllocatorPtr allocator = CPUAllocator::DefaultInstance();
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape({2, 2}), allocator, fetches[0]);
  Tensor::InitOrtValue(DataTypeImpl::GetType<float>(), TensorShape({3, 4}), allocator, fetches[1]);

  std::vector<OrtValue> device_fetches;
  utils::PopulateDeviceFetches(fetch_copy_info, fetches, device_fetches);

  ASSERT_EQ(device_fetches.size(), 2);
  EXPECT_FALSE(device_fetches[0].IsAllocated());
  EXPECT_NE(device_fetches[0], fetches[0]);
  EXPECT_TRUE(device_fetches[1].IsAllocated());
  EXPECT_EQ(device_fetches[1], fetches[1]);
}

}  // namespace test
}  // namespace onnxruntime
