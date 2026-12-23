// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Session admission tests for the QMoE offload planner. They drive QMoESessionController with mock offload nodes that
// only report byte sizes, so they need neither a model nor expert weights nor any large allocation.

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "gtest/gtest.h"

#if !defined(DISABLE_CONTRIB_OPS) && !defined(USE_CUDA_MINIMAL)
#include "contrib_ops/cpu/moe/qmoe_shared_layout.h"
#include "contrib_ops/cuda/moe/moe_packed_cpu.h"
#include "core/common/float16.h"
#endif
#include "core/common/status.h"
#include "core/framework/config_options.h"
#include "core/framework/moe_offload_plan.h"
#include "core/providers/cuda/cuda_vmm_buffer.h"
#include "core/providers/cuda/qmoe_session_controller.h"
#include "test/util/include/scoped_env_vars.h"

namespace onnxruntime {
namespace cuda {
namespace test {
namespace {

using moe_offload::BudgetSpec;
using moe_offload::MoeOffloadSessionPolicy;

constexpr uint64_t kFixedTableBytes = 64;
constexpr uint64_t kDeviceSlotBytes = 100;
constexpr uint64_t kHostSlotBytes = 1000;

// Reports a 64 byte lookup table, 100 bytes per device expert slot and 1000 bytes per host expert.
class MockOffloadNode : public moe_offload::IMoeOffloadNode {
 public:
  MockOffloadNode(int32_t layer_index, int32_t num_experts) {
    descriptor_.stable_node_id = "moe_" + std::to_string(layer_index);
    descriptor_.layer_index = layer_index;
    descriptor_.num_experts = num_experts;
    descriptor_.hidden_size = 16;
    descriptor_.inter_size = 32;
    capabilities_.gpu_fixed_table_bytes = kFixedTableBytes;
    capabilities_.gpu_slot_bytes = kDeviceSlotBytes;
    capabilities_.cpu_slot_bytes = kHostSlotBytes;
  }

  const std::string& Name() const { return descriptor_.stable_node_id; }
  moe_offload::MoeExpertSourceDescriptor& Descriptor() { return descriptor_; }
  moe_offload::MoeBackendCapabilities& Capabilities() { return capabilities_; }
  const moe_offload::MoeNodeExecutionPlan& Plan() const { return plan_; }
  int InitializeCalls() const { return initialize_calls_; }
  int EvictCalls() const { return evict_calls_; }
  int RestoreCalls() const { return restore_calls_; }
  void ResetElasticCallCounts() {
    evict_calls_ = 0;
    restore_calls_ = 0;
  }
  void SetRuntimeEvictCapBytes(size_t max_evictable_bytes) {
    max_evictable_override_ = max_evictable_bytes;
  }

  const moe_offload::MoeExpertSourceDescriptor& GetSourceDescriptor() const noexcept override { return descriptor_; }
  const moe_offload::MoeBackendCapabilities& GetBackendCapabilities() const noexcept override { return capabilities_; }
  common::Status InitializeAdmittedPlan(const MoeOffloadSessionPolicy&,
                                        const moe_offload::MoeNodeExecutionPlan& plan) override {
    plan_ = plan;
    ++initialize_calls_;
    if (plan_.shared_weight_primary_layer < 0 && plan_.resident_slots > plan_.core_resident_slots) {
      elastic_capacity_bytes_ =
          static_cast<size_t>(plan_.resident_slots - plan_.core_resident_slots) *
          static_cast<size_t>(capabilities_.gpu_slot_bytes);
    } else {
      elastic_capacity_bytes_ = 0;
    }
    evicted_bytes_ = 0;
    return common::Status::OK();
  }

  bool HasElasticSlab() const noexcept override { return elastic_capacity_bytes_ > 0; }
  size_t CurrentElasticEvictedBytes() const noexcept override { return evicted_bytes_; }
  size_t EvictElasticBytes(size_t target_bytes_to_free) noexcept override {
    ++evict_calls_;
    const size_t cap = std::min(elastic_capacity_bytes_, max_evictable_override_);
    if (evicted_bytes_ >= cap || target_bytes_to_free == 0) return 0;
    const size_t avail = cap - evicted_bytes_;
    const size_t slot = static_cast<size_t>(std::max<uint64_t>(1, capabilities_.gpu_slot_bytes));
    size_t want_rounded = ((target_bytes_to_free + slot - 1) / slot) * slot;
    const size_t freed = std::min(avail, want_rounded);
    evicted_bytes_ += freed;
    return freed;
  }
  size_t RestoreElasticBytes() noexcept override {
    ++restore_calls_;
    const size_t restored = evicted_bytes_;
    evicted_bytes_ = 0;
    return restored;
  }

 private:
  moe_offload::MoeExpertSourceDescriptor descriptor_;
  moe_offload::MoeBackendCapabilities capabilities_;
  moe_offload::MoeNodeExecutionPlan plan_;
  int initialize_calls_ = 0;
  size_t elastic_capacity_bytes_ = 0;
  size_t evicted_bytes_ = 0;
  size_t max_evictable_override_ = std::numeric_limits<size_t>::max();
  int evict_calls_ = 0;
  int restore_calls_ = 0;
};

// Static placement with an explicit device budget gives a deterministic plan that does not depend on free GPU memory.
MoeOffloadSessionPolicy StaticPolicy(uint64_t device_expert_bytes) {
  MoeOffloadSessionPolicy policy;
  policy.mode = moe_offload::OffloadMode::kRequired;
  policy.placement = moe_offload::PlacementPolicy::kStatic;
  policy.device_expert_bytes = BudgetSpec{false, device_expert_bytes};
  return policy;
}

void AddNodeOverride(MoeOffloadSessionPolicy& policy, const std::string& node_name,
                     std::optional<uint64_t> device_expert_bytes,
                     std::optional<int32_t> max_resident_slots = std::nullopt) {
  moe_offload::NodeOverrideSpec spec;
  spec.node_name = node_name;
  spec.device_expert_bytes = device_expert_bytes;
  spec.max_resident_slots = max_resident_slots;
  policy.node_overrides.push_back(std::move(spec));
}

common::Status PlanSession(const MoeOffloadSessionPolicy& policy, std::initializer_list<MockOffloadNode*> nodes,
                           QMoESessionController::SessionPlanReport* report = nullptr) {
  QMoESessionController controller(/*device_id=*/0);
  for (MockOffloadNode* node : nodes) {
    int32_t layer_index = node->GetSourceDescriptor().layer_index;
    controller.RegisterMoeOffloadNode(node, policy, layer_index);
  }
  QMoESessionController::SessionPlanReport discarded;
  return controller.PlanAndAdmitSession(report != nullptr ? *report : discarded);
}

void ExpectAdmissionFailure(const common::Status& status, const std::string& expected_message) {
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find(expected_message), std::string::npos)
      << "expected \"" << expected_message << "\" in: " << status.ErrorMessage();
}

// 8 experts with a device budget for exactly 2 of them: 6 cold experts, i.e. 6000 host bytes.
constexpr int32_t kPartialExperts = 8;
constexpr uint64_t kTwoSlotDeviceBudget = kFixedTableBytes + 2 * kDeviceSlotBytes;
constexpr uint64_t kColdExpertHostBytes = (kPartialExperts - 2) * kHostSlotBytes;

MoeOffloadSessionPolicy PartiallyResidentPolicy(uint64_t host_expert_bytes) {
  MoeOffloadSessionPolicy policy = StaticPolicy(kTwoSlotDeviceBudget);
  policy.host_expert_bytes = BudgetSpec{false, host_expert_bytes};
  return policy;
}

void EnableBoundedHostCache(MockOffloadNode& node, size_t min_host_cache_slots) {
  node.Capabilities().supports_file_backed_bounded_host_cache = true;
  node.Capabilities().min_host_cache_slots = min_host_cache_slots;
}

}  // namespace

TEST(QMoEOffloadAdmissionTest, NodeDeviceCapBelowFixedTableOverheadIsRejected) {
  for (const uint64_t cap : {uint64_t{0}, uint64_t{1}, kFixedTableBytes - 1}) {
    SCOPED_TRACE(cap);
    MockOffloadNode node(0, 4);
    MoeOffloadSessionPolicy policy = StaticPolicy(1000);
    AddNodeOverride(policy, node.Name(), cap);

    ExpectAdmissionFailure(PlanSession(policy, {&node}),
                           "smaller than the fixed lookup table and dummy slot overhead (64 bytes) of node 'moe_0'");
    EXPECT_EQ(node.InitializeCalls(), 0);
  }
}

TEST(QMoEOffloadAdmissionTest, NodeDeviceCapEqualToFixedTableOverheadAdmitsZeroResidentSlots) {
  MockOffloadNode node(0, 4);
  MoeOffloadSessionPolicy policy = StaticPolicy(1000);
  AddNodeOverride(policy, node.Name(), kFixedTableBytes);

  const common::Status status = PlanSession(policy, {&node});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(node.InitializeCalls(), 1);
  EXPECT_EQ(node.Plan().resident_slots, 0);
  EXPECT_EQ(node.Plan().admitted_gpu_expert_bytes, kFixedTableBytes);
}

TEST(QMoEOffloadAdmissionTest, NodeDeviceCapAboveFixedTableOverheadAdmitsOnlyWholeSlots) {
  struct Case {
    uint64_t cap;
    int32_t expected_resident_slots;
  };
  // The 64 byte fixed table is paid first; each further 100 bytes buys one slot, up to the node's 4 experts.
  for (const Case& c : {Case{163, 0}, Case{164, 1}, Case{263, 1}, Case{264, 2}, Case{1064, 4}, Case{uint64_t{1} << 20, 4}}) {
    SCOPED_TRACE(c.cap);
    MockOffloadNode node(0, 4);
    MoeOffloadSessionPolicy policy = StaticPolicy(1000);
    AddNodeOverride(policy, node.Name(), c.cap);

    const common::Status status = PlanSession(policy, {&node});
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_EQ(node.Plan().resident_slots, c.expected_resident_slots);
    EXPECT_EQ(node.Plan().admitted_gpu_expert_bytes,
              kFixedTableBytes + static_cast<uint64_t>(c.expected_resident_slots) * kDeviceSlotBytes);
  }
}

TEST(QMoEOffloadAdmissionTest, NodeDeviceCapCoversDummySlotWhenDecodeKernelCannotSkipNegativeSlots) {
  constexpr uint64_t kBaseBytes = kFixedTableBytes + kDeviceSlotBytes;

  {
    MockOffloadNode node(0, 4);
    node.Capabilities().decode_kernel_skips_negative_slots = false;
    MoeOffloadSessionPolicy policy = StaticPolicy(1000);
    AddNodeOverride(policy, node.Name(), kBaseBytes - 1);
    ExpectAdmissionFailure(PlanSession(policy, {&node}), "dummy slot overhead (164 bytes) of node 'moe_0'");
    EXPECT_EQ(node.InitializeCalls(), 0);
  }
  {
    MockOffloadNode node(0, 4);
    node.Capabilities().decode_kernel_skips_negative_slots = false;
    MoeOffloadSessionPolicy policy = StaticPolicy(1000);
    AddNodeOverride(policy, node.Name(), kBaseBytes);
    const common::Status status = PlanSession(policy, {&node});
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_EQ(node.Plan().dummy_slots, 1);
    EXPECT_EQ(node.Plan().resident_slots, 0);
    EXPECT_EQ(node.Plan().admitted_gpu_expert_bytes, kBaseBytes);
  }
  {
    MockOffloadNode node(0, 4);
    node.Capabilities().decode_kernel_skips_negative_slots = false;
    MoeOffloadSessionPolicy policy = StaticPolicy(1000);
    AddNodeOverride(policy, node.Name(), kBaseBytes + kDeviceSlotBytes);
    const common::Status status = PlanSession(policy, {&node});
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_EQ(node.Plan().dummy_slots, 1);
    EXPECT_EQ(node.Plan().resident_slots, 1);
    EXPECT_EQ(node.Plan().admitted_gpu_expert_bytes, kBaseBytes + kDeviceSlotBytes);
  }
}

TEST(QMoEOffloadAdmissionTest, NodeDeviceCapLimitsOnlyThatNode) {
  MockOffloadNode capped(0, 4);
  MockOffloadNode open(1, 4);
  // Two tables and five slots: the capped node takes one slot and the other node takes the remaining four.
  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 5 * kDeviceSlotBytes);
  AddNodeOverride(policy, capped.Name(), kFixedTableBytes + kDeviceSlotBytes);

  const common::Status status = PlanSession(policy, {&capped, &open});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(capped.Plan().resident_slots, 1);
  EXPECT_EQ(capped.Plan().admitted_gpu_expert_bytes, kFixedTableBytes + kDeviceSlotBytes);
  EXPECT_EQ(open.Plan().resident_slots, 4);
  EXPECT_EQ(open.Plan().admitted_gpu_expert_bytes, kFixedTableBytes + 4 * kDeviceSlotBytes);
}

TEST(QMoEOffloadAdmissionTest, MoePackedScopedWildcardDoesNotCapQMoENodesAndYieldsToExplicitOverrides) {
  MockOffloadNode qmoe_node(0, 4);
  qmoe_node.Descriptor().op_type = "QMoE";
  MockOffloadNode moe_packed_0(1, 4);
  moe_packed_0.Descriptor().op_type = "MoEPacked";
  MockOffloadNode moe_packed_1(2, 4);
  moe_packed_1.Descriptor().op_type = "MoEPacked";

  MoeOffloadSessionPolicy policy = StaticPolicy(3 * kFixedTableBytes + 12 * kDeviceSlotBytes);
  moe_offload::NodeOverrideSpec wildcard{};
  wildcard.node_name = "*";
  wildcard.op_type = "MoEPacked";
  wildcard.max_resident_slots = 2;
  policy.node_overrides.push_back(wildcard);
  AddNodeOverride(policy, "layer.1", std::nullopt, /*max_resident_slots=*/0);

  const common::Status status = PlanSession(policy, {&qmoe_node, &moe_packed_0, &moe_packed_1});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(qmoe_node.Plan().resident_slots, 4);
  EXPECT_EQ(moe_packed_0.Plan().resident_slots, 0);
  EXPECT_EQ(moe_packed_1.Plan().resident_slots, 2);

  // When mode was inferred solely from ORT_MOE_PACKED_GPU_EXPERTS / ep.cuda.moe_packed_gpu_experts,
  // RegisterMoeOffloadNode ignores QMoE nodes completely so QMoE-only sessions remain on default GPU execution.
  MockOffloadNode qmoe_only(0, 4);
  qmoe_only.Descriptor().op_type = "QMoE";
  MoeOffloadSessionPolicy inferred_policy = StaticPolicy(4 * kDeviceSlotBytes);
  inferred_policy.mode = moe_offload::OffloadMode::kAuto;
  inferred_policy.mode_inferred_from_moe_packed_only = true;
  QMoESessionController controller(0);
  int32_t layer_idx = 0;
  controller.RegisterMoeOffloadNode(&qmoe_only, inferred_policy, layer_idx);
  QMoESessionController::SessionPlanReport report;
  ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());
  EXPECT_EQ(qmoe_only.InitializeCalls(), 0);
}

TEST(QMoEOffloadAdmissionTest, DeviceBudgetBelowFixedTableOverheadIsRejected) {
  MockOffloadNode node(0, 4);
  ExpectAdmissionFailure(PlanSession(StaticPolicy(kFixedTableBytes - 1), {&node}),
                         "device_expert_bytes (63) is smaller than fixed lookup table and dummy slot overhead "
                         "(64 bytes across 1 layers)");
  EXPECT_EQ(node.InitializeCalls(), 0);
}

TEST(QMoEOffloadAdmissionTest, ExplicitZeroDeviceBudgetInRequiredModeAdmitsFixedOverheadOnly) {
  MockOffloadNode node(0, 4);
  const common::Status status = PlanSession(StaticPolicy(0), {&node});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(node.Plan().resident_slots, 0);
  EXPECT_EQ(node.Plan().admitted_gpu_expert_bytes, kFixedTableBytes);
}

TEST(QMoEOffloadAdmissionTest, BoundedHostCapRequiresBackendSupport) {
  onnxruntime::test::ScopedEnvironmentVariables scoped_env(
      onnxruntime::test::EnvVarMap{{"ORT_QMOE_ALLOW_UNBOUNDED_HOST_CACHE", std::string{"0"}}});
  MockOffloadNode node(0, kPartialExperts);
  ASSERT_FALSE(node.Capabilities().supports_file_backed_bounded_host_cache);
  ExpectAdmissionFailure(PlanSession(PartiallyResidentPolicy(4000), {&node}),
                         "requires a file-backed bounded host cache, which node 'moe_0' does not support");
  EXPECT_EQ(node.InitializeCalls(), 0);
}

#if defined(_WIN32)
TEST(QMoEOffloadAdmissionTest, UnboundedWindowsHostCacheRequiresExplicitOptIn) {
  onnxruntime::test::ScopedEnvironmentVariables scoped_env(
      onnxruntime::test::EnvVarMap{{"ORT_QMOE_ALLOW_UNBOUNDED_HOST_CACHE", std::string{"1"}}});
  MockOffloadNode node(0, kPartialExperts);
  QMoESessionController::SessionPlanReport report;
  const auto status = PlanSession(PartiallyResidentPolicy(4000), {&node}, &report);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_NE(report.host_budget_warning.find("Ignoring session.moe.offload.host_expert_bytes on Windows"),
            std::string::npos);
  EXPECT_EQ(node.InitializeCalls(), 1);
}
#endif

TEST(QMoEOffloadAdmissionTest, BoundedHostCapBelowMinimumCacheCapacityIsRejected) {
  MockOffloadNode node(0, kPartialExperts);
  EnableBoundedHostCache(node, /*min_host_cache_slots=*/3);

  ExpectAdmissionFailure(PlanSession(PartiallyResidentPolicy(3 * kHostSlotBytes - 1), {&node}),
                         "smaller than minimum bounded host cache capacity (3000 bytes across 1 partially "
                         "offloaded layers)");
  EXPECT_EQ(node.InitializeCalls(), 0);
}

TEST(QMoEOffloadAdmissionTest, BoundedHostCapAtMinimumCacheCapacityAdmitsMinimumSlots) {
  MockOffloadNode node(0, kPartialExperts);
  EnableBoundedHostCache(node, /*min_host_cache_slots=*/3);

  const common::Status status = PlanSession(PartiallyResidentPolicy(3 * kHostSlotBytes), {&node});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(node.Plan().resident_slots, 2);
  EXPECT_TRUE(node.Plan().use_file_backing);
  EXPECT_EQ(node.Plan().host_cache_slots, 3);
  EXPECT_EQ(node.Plan().host_cache_bytes, 3 * kHostSlotBytes);
  EXPECT_EQ(node.Plan().admitted_host_expert_bytes, 3 * kHostSlotBytes);
}

TEST(QMoEOffloadAdmissionTest, BoundedHostCapBeyondMinimumIsSpentOnWholeCacheSlots) {
  struct Case {
    uint64_t host_expert_bytes;
    int32_t expected_cache_slots;
  };
  // With a minimum of 2 slots, every further 1000 bytes of the cap buys one more cached expert.
  for (const Case& c : {Case{2000, 2}, Case{2999, 2}, Case{4000, 4}, Case{5500, 5}}) {
    SCOPED_TRACE(c.host_expert_bytes);
    MockOffloadNode node(0, kPartialExperts);
    EnableBoundedHostCache(node, /*min_host_cache_slots=*/2);

    const common::Status status = PlanSession(PartiallyResidentPolicy(c.host_expert_bytes), {&node});
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_TRUE(node.Plan().use_file_backing);
    EXPECT_EQ(node.Plan().host_cache_slots, c.expected_cache_slots);
    EXPECT_EQ(node.Plan().host_cache_bytes, static_cast<uint64_t>(c.expected_cache_slots) * kHostSlotBytes);
    EXPECT_LE(node.Plan().host_cache_bytes, c.host_expert_bytes);
  }
}

TEST(QMoEOffloadAdmissionTest, BoundedHostCacheMinimumIsClampedToTheColdExpertsOfEachNode) {
  // Node 0 keeps 2 of 8 experts (6 cold) and node 1 keeps 2 of 3 (1 cold). Both ask for at least 4 cache slots, but
  // node 1 can never need more than its single cold expert, so 4 + 1 slots (5000 bytes) is enough for the session.
  MockOffloadNode wide(0, 8);
  MockOffloadNode narrow(1, 3);
  EnableBoundedHostCache(wide, /*min_host_cache_slots=*/4);
  EnableBoundedHostCache(narrow, /*min_host_cache_slots=*/4);

  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 4 * kDeviceSlotBytes);
  policy.host_expert_bytes = BudgetSpec{false, 5 * kHostSlotBytes};
  AddNodeOverride(policy, wide.Name(), std::nullopt, /*max_resident_slots=*/2);
  AddNodeOverride(policy, narrow.Name(), std::nullopt, /*max_resident_slots=*/2);

  const common::Status status = PlanSession(policy, {&wide, &narrow});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(wide.Plan().resident_slots, 2);
  EXPECT_EQ(narrow.Plan().resident_slots, 2);
  EXPECT_EQ(wide.Plan().host_cache_slots, 4);
  EXPECT_EQ(narrow.Plan().host_cache_slots, 1);
  EXPECT_EQ(wide.Plan().host_cache_bytes + narrow.Plan().host_cache_bytes, 5 * kHostSlotBytes);
}

TEST(QMoEOffloadAdmissionTest, BoundedHostCacheReservesEachNodesMinimumBeforeSharingTheRest) {
  // Both nodes have 6 cold experts and the cap holds exactly the two minimums (4 + 1 slots), so nothing is left to
  // spread. Sharing the cap evenly would leave the first node below the 4 slots its backend needs.
  MockOffloadNode demanding(0, 8);
  MockOffloadNode relaxed(1, 8);
  EnableBoundedHostCache(demanding, /*min_host_cache_slots=*/4);
  EnableBoundedHostCache(relaxed, /*min_host_cache_slots=*/1);

  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 4 * kDeviceSlotBytes);
  policy.host_expert_bytes = BudgetSpec{false, 5 * kHostSlotBytes};
  AddNodeOverride(policy, demanding.Name(), std::nullopt, /*max_resident_slots=*/2);
  AddNodeOverride(policy, relaxed.Name(), std::nullopt, /*max_resident_slots=*/2);

  const common::Status status = PlanSession(policy, {&demanding, &relaxed});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(demanding.Plan().host_cache_slots, 4);
  EXPECT_EQ(relaxed.Plan().host_cache_slots, 1);
  EXPECT_EQ(demanding.Plan().host_cache_bytes + relaxed.Plan().host_cache_bytes, 5 * kHostSlotBytes);
}

TEST(QMoEOffloadAdmissionTest, FullyResidentNodesDoNotNeedBoundedHostCacheSupport) {
  // Node 0 ends up fully resident (2 of 2) so only node 1 (2 of 8) has cold experts and needs the bounded cache.
  MockOffloadNode resident(0, 2);
  MockOffloadNode partial(1, kPartialExperts);
  ASSERT_FALSE(resident.Capabilities().supports_file_backed_bounded_host_cache);
  EnableBoundedHostCache(partial, /*min_host_cache_slots=*/2);

  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 4 * kDeviceSlotBytes);
  policy.host_expert_bytes = BudgetSpec{false, 4 * kHostSlotBytes};

  const common::Status status = PlanSession(policy, {&resident, &partial});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(resident.Plan().resident_slots, 2);
  EXPECT_FALSE(resident.Plan().use_file_backing);
  EXPECT_EQ(partial.Plan().resident_slots, 2);
  EXPECT_TRUE(partial.Plan().use_file_backing);
  EXPECT_EQ(partial.Plan().host_cache_slots, 4);
}

TEST(QMoEOffloadAdmissionTest, HostCapCoveringTheColdComplementNeedsNoBoundedCache) {
  for (const uint64_t host_expert_bytes : {kColdExpertHostBytes, kColdExpertHostBytes + 1, 2 * kColdExpertHostBytes}) {
    SCOPED_TRACE(host_expert_bytes);
    MockOffloadNode node(0, kPartialExperts);
    ASSERT_FALSE(node.Capabilities().supports_file_backed_bounded_host_cache);

    const common::Status status = PlanSession(PartiallyResidentPolicy(host_expert_bytes), {&node});
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_EQ(node.Plan().resident_slots, 2);
    EXPECT_FALSE(node.Plan().use_file_backing);
    EXPECT_EQ(node.Plan().host_cache_slots, 0);
    EXPECT_EQ(node.Plan().admitted_host_expert_bytes, kColdExpertHostBytes);
  }
}

TEST(QMoEOffloadAdmissionTest, AutoDeviceBudgetDoesNotWrapWhenReservesOverflow) {
  uint64_t usable_free_bytes = 0;
  QMoESessionController::QueryPlatformUsableDeviceMemory(/*device_id=*/0, &usable_free_bytes);
  if (usable_free_bytes < (uint64_t{1} << 20)) {
    GTEST_SKIP() << "No usable CUDA device memory to derive an automatic device budget from.";
  }

  struct Case {
    uint64_t reserve_device_bytes;
    uint64_t device_working_bytes;
  };
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  // Each pair sums to a value that wraps around uint64_t (to 1, 1 and 0), which used to turn an impossible reserve
  // into a tiny one and admitted the whole free device memory.
  for (const Case& c : {Case{kMax, 2}, Case{2, kMax}, Case{uint64_t{1} << 63, uint64_t{1} << 63}}) {
    SCOPED_TRACE(::testing::Message() << "reserve=" << c.reserve_device_bytes << " working=" << c.device_working_bytes);
    MockOffloadNode node(0, 4);
    MoeOffloadSessionPolicy policy;
    policy.mode = moe_offload::OffloadMode::kRequired;
    policy.placement = moe_offload::PlacementPolicy::kStatic;
    policy.reserve_device_bytes = c.reserve_device_bytes;
    policy.device_working_bytes = c.device_working_bytes;

    ExpectAdmissionFailure(PlanSession(policy, {&node}),
                           "device_expert_bytes (0) is smaller than fixed lookup table and dummy slot overhead");
    EXPECT_EQ(node.InitializeCalls(), 0);
  }
}

TEST(QMoEOffloadAdmissionTest, AutoDeviceBudgetUsesFreeDeviceMemoryWhenNothingIsReserved) {
  uint64_t usable_free_bytes = 0;
  QMoESessionController::QueryPlatformUsableDeviceMemory(/*device_id=*/0, &usable_free_bytes);
  if (usable_free_bytes < (uint64_t{1} << 20)) {
    GTEST_SKIP() << "No usable CUDA device memory to derive an automatic device budget from.";
  }

  MockOffloadNode node(0, 4);
  MoeOffloadSessionPolicy policy;
  policy.mode = moe_offload::OffloadMode::kRequired;
  policy.placement = moe_offload::PlacementPolicy::kStatic;
  policy.reserve_device_bytes = 0;
  policy.device_working_bytes = 0;

  const common::Status status = PlanSession(policy, {&node});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(node.Plan().resident_slots, 4);
}

// The controller is header-only code that the EPs and the test modules compile against different logging back ends, so
// it hands what it wants logged to its caller instead of logging it.
TEST(QMoEOffloadAdmissionTest, CommittedPlanIsReportedToTheCallerToLog) {
  MockOffloadNode capped(0, 4);
  MockOffloadNode open(1, 4);
  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 5 * kDeviceSlotBytes);
  AddNodeOverride(policy, capped.Name(), kFixedTableBytes + kDeviceSlotBytes);

  QMoESessionController::SessionPlanReport report;
  const common::Status status = PlanSession(policy, {&capped, &open}, &report);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_EQ(capped.Plan().resident_slots + open.Plan().resident_slots, 5);

  const std::string spare_slots = std::to_string(capped.Plan().spare_slots + open.Plan().spare_slots);
  EXPECT_EQ(report.summary,
            "QMoE Offload v4 session plan committed across 2 layers: total_resident_slots=5, total_spare_slots=" +
                spare_slots + ", admitted_gpu_expert_mib=0, bounded_file_cache=0");
}

TEST(QMoEOffloadAdmissionTest, CommittedPlanReportsWhetherTheBoundedFileCacheIsUsed) {
  MockOffloadNode node(0, kPartialExperts);
  EnableBoundedHostCache(node, /*min_host_cache_slots=*/3);

  QMoESessionController::SessionPlanReport report;
  const common::Status status = PlanSession(PartiallyResidentPolicy(3 * kHostSlotBytes), {&node}, &report);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_TRUE(node.Plan().use_file_backing);

  EXPECT_NE(report.summary.find("committed across 1 layers: total_resident_slots=2,"), std::string::npos)
      << report.summary;
  EXPECT_NE(report.summary.find(", bounded_file_cache=1"), std::string::npos) << report.summary;
}

TEST(QMoEOffloadAdmissionTest, RejectedPlanReportsNothingToLog) {
  MockOffloadNode node(0, 4);
  QMoESessionController::SessionPlanReport report;
  report.summary = "left over from an earlier call";
  report.paging_warning = "left over from an earlier call";

  ExpectAdmissionFailure(PlanSession(StaticPolicy(kFixedTableBytes - 1), {&node}, &report),
                         "is smaller than fixed lookup table and dummy slot overhead");
  EXPECT_TRUE(report.summary.empty());
  EXPECT_TRUE(report.paging_warning.empty());
}

TEST(QMoEOffloadAdmissionTest, PlanThatIsAlreadyCommittedIsNotReportedAgain) {
  MockOffloadNode node(0, 4);
  const MoeOffloadSessionPolicy policy = StaticPolicy(1000);
  QMoESessionController controller(/*device_id=*/0);
  int32_t layer_index = 0;
  controller.RegisterMoeOffloadNode(&node, policy, layer_index);

  QMoESessionController::SessionPlanReport first;
  ASSERT_TRUE(controller.PlanAndAdmitSession(first).IsOK());
  EXPECT_FALSE(first.summary.empty());

  QMoESessionController::SessionPlanReport second;
  ASSERT_TRUE(controller.PlanAndAdmitSession(second).IsOK());
  EXPECT_TRUE(second.summary.empty());
  EXPECT_TRUE(second.paging_warning.empty());
  EXPECT_EQ(node.InitializeCalls(), 1);
}

TEST(QMoEOffloadAdmissionTest, MandatoryOverheadExceedingLargeExplicitDeviceCapIsRejected) {
  constexpr size_t kNumLayers = 24;
  constexpr uint64_t kPerLayerFixedBytes = 256ULL << 20;  // 6 GiB across 24 layers
  constexpr uint64_t kExplicitCapBytes = 4ULL << 30;      // 4 GiB cap (< 6 GiB mandatory overhead)

  std::vector<MockOffloadNode> nodes;
  nodes.reserve(kNumLayers);
  for (size_t i = 0; i < kNumLayers; ++i) {
    nodes.emplace_back(static_cast<int32_t>(i), 8);
    nodes.back().Capabilities().gpu_fixed_table_bytes = kPerLayerFixedBytes;
    nodes.back().Capabilities().gpu_slot_bytes = 16ULL << 20;
  }

  MoeOffloadSessionPolicy policy = StaticPolicy(kExplicitCapBytes);
  policy.reserve_device_bytes = 2ULL << 30;

  QMoESessionController controller(/*device_id=*/0);
  for (auto& node : nodes) {
    int32_t layer_index = node.GetSourceDescriptor().layer_index;
    controller.RegisterMoeOffloadNode(&node, policy, layer_index);
  }
  QMoESessionController::SessionPlanReport report;
  ExpectAdmissionFailure(controller.PlanAndAdmitSession(report),
                         "device_expert_bytes (4294967296) is smaller than fixed lookup table and dummy slot overhead "
                         "(6442450944 bytes across 24 layers)");
  for (const auto& node : nodes) {
    EXPECT_EQ(node.InitializeCalls(), 0);
  }
}

TEST(QMoEOffloadAdmissionTest, LargeBoundedHostCapStaysWithinLimitOnLowRamHost) {
  // Keep Windows on the bounded host-cache path even when host_cap_bytes exceeds half of host RAM, so this test
  // exercises the low-RAM bounded-cache clamping rather than the direct file-mapping fallback.
  onnxruntime::test::ScopedEnvironmentVariables scoped_env_vars{
      onnxruntime::test::EnvVarMap{{"ORT_QMOE_FORCE_BOUNDED_HOST_CACHE", std::string{"1"}}}};
  for (const uint64_t host_cap_gib : {uint64_t{4}, uint64_t{64}}) {
    SCOPED_TRACE(host_cap_gib);
    constexpr size_t kNumLayers = 8;
    constexpr int32_t kExpertsPerLayer = 8;
    const uint64_t cpu_slot_bytes = (host_cap_gib == 4) ? (128ULL << 20) : (1536ULL << 20);  // 8 GiB or 96 GiB cold
    const uint64_t host_cap_bytes = host_cap_gib << 30;

    std::vector<MockOffloadNode> nodes;
    nodes.reserve(kNumLayers);
    for (size_t i = 0; i < kNumLayers; ++i) {
      nodes.emplace_back(static_cast<int32_t>(i), kExpertsPerLayer);
      nodes.back().Capabilities().cpu_slot_bytes = cpu_slot_bytes;
      EnableBoundedHostCache(nodes.back(), /*min_host_cache_slots=*/1);
    }

    MoeOffloadSessionPolicy policy = StaticPolicy(kNumLayers * kFixedTableBytes);
    policy.host_expert_bytes = BudgetSpec{false, host_cap_bytes};

    QMoESessionController controller(/*device_id=*/0);
    for (auto& node : nodes) {
      int32_t layer_index = node.GetSourceDescriptor().layer_index;
      controller.RegisterMoeOffloadNode(&node, policy, layer_index);
    }
    QMoESessionController::SessionPlanReport report;
    const common::Status status = controller.PlanAndAdmitSession(report);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

    uint64_t total_admitted_host_bytes = 0;
    for (const auto& node : nodes) {
      EXPECT_TRUE(node.Plan().use_file_backing);
      EXPECT_GE(node.Plan().host_cache_slots, 1);
      EXPECT_LT(node.Plan().host_cache_slots, kExpertsPerLayer);
      total_admitted_host_bytes += node.Plan().admitted_host_expert_bytes;
    }
    EXPECT_LE(total_admitted_host_bytes, host_cap_bytes);
    EXPECT_NE(report.summary.find(", bounded_file_cache=1"), std::string::npos) << report.summary;
  }
}

TEST(QMoEOffloadAdmissionTest, AutoWorkingBytesScalesForFullAndPipelineSplitStages) {
  constexpr uint64_t kDefaultWorking = 256ULL << 20;

  // Full 48-layer model on a 16 GiB GPU -> 560 MiB working pool.
  EXPECT_EQ(QMoESessionController::AutoDeviceWorkingBytesForStage(
                /*num_layers=*/48, /*total_vram=*/16ULL << 30, /*total_full_gpu_bytes=*/20ULL << 30,
                kDefaultWorking, /*explicit_working_bytes=*/false),
            560ULL << 20);

  // Two-GPU pipeline split Stage 1 (24 layers) on a 16 GiB GPU -> 560 MiB working pool.
  EXPECT_EQ(QMoESessionController::AutoDeviceWorkingBytesForStage(
                /*num_layers=*/24, /*total_vram=*/16ULL << 30, /*total_full_gpu_bytes=*/10ULL << 30,
                kDefaultWorking, /*explicit_working_bytes=*/false),
            560ULL << 20);

  // Two-GPU pipeline split Stage 0 (24 layers) on a 12 GiB GPU (e.g. RTX 3060) -> 384 MiB working pool.
  EXPECT_EQ(QMoESessionController::AutoDeviceWorkingBytesForStage(
                /*num_layers=*/24, /*total_vram=*/12ULL << 30, /*total_full_gpu_bytes=*/10ULL << 30,
                kDefaultWorking, /*explicit_working_bytes=*/false),
            384ULL << 20);

  // Explicit working bytes override is always preserved verbatim.
  EXPECT_EQ(QMoESessionController::AutoDeviceWorkingBytesForStage(
                /*num_layers=*/24, /*total_vram=*/12ULL << 30, /*total_full_gpu_bytes=*/10ULL << 30,
                192ULL << 20, /*explicit_working_bytes=*/true),
            192ULL << 20);

  // Small unit-test / toy graphs (< 4 layers or < 2 GiB full expert weights) keep the default working bytes.
  EXPECT_EQ(QMoESessionController::AutoDeviceWorkingBytesForStage(
                /*num_layers=*/2, /*total_vram=*/16ULL << 30, /*total_full_gpu_bytes=*/10ULL << 30,
                kDefaultWorking, /*explicit_working_bytes=*/false),
            kDefaultWorking);
  EXPECT_EQ(QMoESessionController::AutoDeviceWorkingBytesForStage(
                /*num_layers=*/8, /*total_vram=*/12ULL << 30, /*total_full_gpu_bytes=*/512ULL << 20,
                kDefaultWorking, /*explicit_working_bytes=*/false),
            kDefaultWorking);
}

#if defined(__linux__)
namespace {

size_t PageSize() {
  const long page_size = sysconf(_SC_PAGESIZE);
  return page_size > 0 ? static_cast<size_t>(page_size) : 4096u;
}

// A file of `bytes` copies of `fill` in the temp directory, removed on destruction.
class ScopedTempFile {
 public:
  ScopedTempFile(const std::string& tag, size_t bytes, uint8_t fill)
      : path_(std::filesystem::temp_directory_path() /
              ("ort_qmoe_admission_" + tag + "_" + std::to_string(getpid()) + ".bin")) {
    {
      std::ofstream out(path_, std::ios::binary | std::ios::trunc);
      const std::vector<char> content(bytes, static_cast<char>(fill));
      out.write(content.data(), static_cast<std::streamsize>(content.size()));
      if (!out.good()) return;
    }
    fd_ = open(path_.c_str(), O_RDONLY | O_CLOEXEC);
  }

  ~ScopedTempFile() {
    if (fd_ >= 0) close(fd_);
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;

  int fd() const { return fd_; }

 private:
  std::filesystem::path path_;
  int fd_ = -1;
};

class ScopedMapping {
 public:
  ScopedMapping(int fd, size_t bytes, int prot, int flags)
      : bytes_(bytes), data_(mmap(nullptr, bytes, prot, flags, fd, 0)) {}

  ~ScopedMapping() {
    if (data_ != MAP_FAILED) munmap(data_, bytes_);
  }

  ScopedMapping(const ScopedMapping&) = delete;
  ScopedMapping& operator=(const ScopedMapping&) = delete;

  bool ok() const { return data_ != MAP_FAILED; }
  void* data() const { return data_; }

 private:
  size_t bytes_;
  void* data_;
};

// Whether the page holding `address` is currently mapped into this process, from /proc/self/pagemap.
std::optional<bool> IsPageMapped(const void* address) {
  const int pagemap_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
  if (pagemap_fd < 0) return std::nullopt;
  uint64_t entry = 0;
  const off_t offset = static_cast<off_t>(reinterpret_cast<uintptr_t>(address) / PageSize() * sizeof(entry));
  const ssize_t bytes_read = pread(pagemap_fd, &entry, sizeof(entry), offset);
  close(pagemap_fd);
  if (bytes_read != static_cast<ssize_t>(sizeof(entry))) return std::nullopt;
  return ((entry >> 63) & 1ULL) != 0;
}

void SetFc1WeightBank(MockOffloadNode& node, const void* host_data, size_t bytes_per_expert, size_t total_bytes) {
  moe_offload::MoeExpertBankSlice bank;
  bank.kind = moe_offload::ExpertBankKind::kFc1Weights;
  bank.bytes_per_expert = bytes_per_expert;
  bank.host_data = host_data;
  bank.total_bytes = total_bytes;
  node.Descriptor().banks[static_cast<size_t>(moe_offload::ExpertBankKind::kFc1Weights)] = std::move(bank);
}

constexpr int32_t kMappedExperts = 3;
constexpr uint8_t kFileByte = 0x11;
constexpr uint8_t kPrivateByte = 0x22;

}  // namespace

// With static placement and every expert resident, the planner discards the host pages of the uploaded experts. That
// is only valid for pages that can be reloaded from the file; a private modification would silently be reverted.
TEST(QMoEOffloadAdmissionTest, FullyResidentPlanKeepsPrivatelyModifiedHostPages) {
  const size_t page_size = PageSize();
  const size_t total_bytes = page_size * kMappedExperts;
  ScopedTempFile file("modified", total_bytes, kFileByte);
  ASSERT_GE(file.fd(), 0);
  ScopedMapping mapping(file.fd(), total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE);
  ASSERT_TRUE(mapping.ok());

  auto* bytes = static_cast<uint8_t*>(mapping.data());
  const size_t modified_offset = page_size + 7;
  bytes[modified_offset] = kPrivateByte;
  ASSERT_EQ(mprotect(mapping.data(), total_bytes, PROT_READ), 0);

  MockOffloadNode node(0, kMappedExperts);
  SetFc1WeightBank(node, mapping.data(), page_size, total_bytes);
  const common::Status status =
      PlanSession(StaticPolicy(kFixedTableBytes + kMappedExperts * kDeviceSlotBytes), {&node});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_EQ(node.Plan().resident_slots, kMappedExperts);

  EXPECT_EQ(bytes[modified_offset], kPrivateByte);
  EXPECT_EQ(bytes[0], kFileByte);
}

TEST(QMoEOffloadAdmissionTest, FullyResidentPlanDiscardsHostPagesOfCleanSharedMapping) {
  const size_t page_size = PageSize();
  const size_t total_bytes = page_size * kMappedExperts;
  ScopedTempFile file("clean", total_bytes, kFileByte);
  ASSERT_GE(file.fd(), 0);
  ScopedMapping mapping(file.fd(), total_bytes, PROT_READ, MAP_SHARED);
  ASSERT_TRUE(mapping.ok());

  // Fault every page in so that the planner discarding them is observable.
  const auto* bytes = static_cast<const uint8_t*>(mapping.data());
  uint8_t checksum = 0;
  for (int32_t page = 0; page < kMappedExperts; ++page) {
    checksum ^= bytes[static_cast<size_t>(page) * page_size];
  }
  EXPECT_EQ(checksum, kFileByte);
  for (int32_t page = 0; page < kMappedExperts; ++page) {
    const std::optional<bool> mapped = IsPageMapped(bytes + static_cast<size_t>(page) * page_size);
    if (!mapped.has_value()) GTEST_SKIP() << "/proc/self/pagemap is not readable.";
    ASSERT_TRUE(*mapped);
  }

  MockOffloadNode node(0, kMappedExperts);
  SetFc1WeightBank(node, mapping.data(), page_size, total_bytes);
  const common::Status status =
      PlanSession(StaticPolicy(kFixedTableBytes + kMappedExperts * kDeviceSlotBytes), {&node});
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_EQ(node.Plan().resident_slots, kMappedExperts);

  for (int32_t page = 0; page < kMappedExperts; ++page) {
    const std::optional<bool> mapped = IsPageMapped(bytes + static_cast<size_t>(page) * page_size);
    ASSERT_TRUE(mapped.has_value());
    EXPECT_FALSE(*mapped) << "page " << page;
  }
  EXPECT_EQ(bytes[0], kFileByte);
}
#endif  // defined(__linux__)

TEST(QMoEOffloadAdmissionTest, ElasticWholeLayerDrainSubSlabAndMultiSlabWithQMoEFloor) {
  constexpr int32_t kExperts = 16;
  const uint64_t kFullNodeBytes = kFixedTableBytes + kExperts * kDeviceSlotBytes;

  // Sub-slab target (5 slots = 500 bytes): only the last QMoE layer shrinks; layers 0 and 1 stay 16/16 pure-GPU.
  {
    MockOffloadNode l0(0, kExperts), l1(1, kExperts), l2(2, kExperts);
    MoeOffloadSessionPolicy policy = StaticPolicy(3 * kFullNodeBytes);
    policy.elastic_reclaim_bytes = 5 * kDeviceSlotBytes;
    ASSERT_TRUE(PlanSession(policy, {&l0, &l1, &l2}).IsOK());
    EXPECT_EQ(l0.Plan().core_resident_slots, 16);
    EXPECT_EQ(l1.Plan().core_resident_slots, 16);
    EXPECT_EQ(l2.Plan().core_resident_slots, 11);
  }

  // Multi-slab target (18 slots = 1800 bytes): layer 2 stops at QMoE's 4-expert floor (freeing 12 slots),
  // layer 1 shrinks by the remaining 6 slots to 10, and layer 0 remains untouched at 16/16.
  {
    MockOffloadNode l0(0, kExperts), l1(1, kExperts), l2(2, kExperts);
    MoeOffloadSessionPolicy policy = StaticPolicy(3 * kFullNodeBytes);
    policy.elastic_reclaim_bytes = 18 * kDeviceSlotBytes;
    ASSERT_TRUE(PlanSession(policy, {&l0, &l1, &l2}).IsOK());
    EXPECT_EQ(l0.Plan().core_resident_slots, 16);
    EXPECT_EQ(l1.Plan().core_resident_slots, 10);
    EXPECT_EQ(l2.Plan().core_resident_slots, 4);
  }

  // Mixed MoEPacked + QMoE session: MoEPacked can drain down to 0, while QMoE retains its 4-expert floor.
  {
    MockOffloadNode qmoe0(0, kExperts), qmoe1(1, kExperts), packed2(2, kExperts);
    qmoe0.Descriptor().op_type = "QMoE";
    qmoe1.Descriptor().op_type = "QMoE";
    packed2.Descriptor().op_type = "MoEPacked";
    MoeOffloadSessionPolicy policy = StaticPolicy(3 * kFullNodeBytes);
    policy.elastic_reclaim_bytes = 30 * kDeviceSlotBytes;
    ASSERT_TRUE(PlanSession(policy, {&qmoe0, &qmoe1, &packed2}).IsOK());
    EXPECT_EQ(packed2.Plan().core_resident_slots, 0);
    EXPECT_EQ(qmoe1.Plan().core_resident_slots, 4);
    EXPECT_EQ(qmoe0.Plan().core_resident_slots, 14);
  }
}

TEST(QMoEOffloadAdmissionTest, ElasticBalancedShrinkAndRuntimeEvictionForAlreadyPartialQMoELayers) {
  constexpr int32_t kExperts = 128;
  constexpr int32_t kAdmittedPerLayer = 64;
  MockOffloadNode l0(0, kExperts), l1(1, kExperts);
  l0.Descriptor().op_type = "QMoE";
  l1.Descriptor().op_type = "QMoE";

  const uint64_t budget = 2 * (kFixedTableBytes + kAdmittedPerLayer * kDeviceSlotBytes);
  MoeOffloadSessionPolicy policy = StaticPolicy(budget);
  policy.elastic_reclaim_bytes = 60 * kDeviceSlotBytes;

  QMoESessionController controller(/*device_id=*/0);
  int32_t idx0 = 0, idx1 = 1;
  controller.RegisterMoeOffloadNode(&l0, policy, idx0);
  controller.RegisterMoeOffloadNode(&l1, policy, idx1);
  QMoESessionController::SessionPlanReport report;
  ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());

  ASSERT_EQ(l0.Plan().resident_slots, 64);
  ASSERT_EQ(l1.Plan().resident_slots, 64);
  // Already-partial QMoE layers must shrink balanced ([34, 34]) instead of greedy ([64, 4]).
  EXPECT_EQ(l0.Plan().core_resident_slots, 34);
  EXPECT_EQ(l1.Plan().core_resident_slots, 34);

  uint64_t evicted = 0;
  bool has_elastic = false;
  ASSERT_TRUE(controller.TrySetSessionElasticReclaimBytes(20 * kDeviceSlotBytes, evicted, false, &has_elastic).IsOK());
  EXPECT_TRUE(has_elastic);
  EXPECT_EQ(evicted, 20 * kDeviceSlotBytes);
  EXPECT_EQ(l0.CurrentElasticEvictedBytes(), 10 * kDeviceSlotBytes);
  EXPECT_EQ(l1.CurrentElasticEvictedBytes(), 10 * kDeviceSlotBytes);

  ASSERT_TRUE(controller.TrySetSessionElasticReclaimBytes(0, evicted).IsOK());
  EXPECT_EQ(evicted, 0u);
  EXPECT_EQ(l0.CurrentElasticEvictedBytes(), 0u);
  EXPECT_EQ(l1.CurrentElasticEvictedBytes(), 0u);
}

TEST(QMoEOffloadAdmissionTest, ElasticVictimOrderRespectsSharedLayersFormatPriorityAndReverseOrderTies) {
  constexpr int32_t kExperts = 16;
  const uint64_t kFullNodeBytes = kFixedTableBytes + kExperts * kDeviceSlotBytes;
  const std::vector<uint8_t> sentinel_shared_bank(static_cast<size_t>(kExperts) * 256, 0x5Au);

  auto configure_nodes = [&](MockOffloadNode& shared_prim,
                             MockOffloadNode& shared_foll,
                             MockOffloadNode& hi_prio,
                             MockOffloadNode& tie_early,
                             MockOffloadNode& tie_late,
                             QMoESessionController& controller,
                             const MoeOffloadSessionPolicy& policy) {
    for (MockOffloadNode* n : {&shared_prim, &shared_foll, &hi_prio, &tie_early, &tie_late}) {
      n->Descriptor().op_type = "QMoE";
    }
    moe_offload::MoeExpertBankSlice bank;
    bank.kind = moe_offload::ExpertBankKind::kFc1Weights;
    bank.bytes_per_expert = 256;
    bank.host_data = sentinel_shared_bank.data();
    bank.total_bytes = sentinel_shared_bank.size();
    shared_prim.Descriptor().banks[static_cast<size_t>(moe_offload::ExpertBankKind::kFc1Weights)] = bank;
    shared_foll.Descriptor().banks[static_cast<size_t>(moe_offload::ExpertBankKind::kFc1Weights)] = bank;

    int32_t i0 = 0, i1 = 1, i2 = 2, i3 = 3, i4 = 4;
    controller.RegisterMoeOffloadNode(&shared_prim, policy, i0);
    controller.RegisterMoeOffloadNode(&shared_foll, policy, i1);
    controller.RegisterMoeOffloadNode(&hi_prio, policy, i2);
    controller.RegisterMoeOffloadNode(&tie_early, policy, i3);
    controller.RegisterMoeOffloadNode(&tie_late, policy, i4);
    controller.SetNodeFormatPriority(&shared_prim, 0);
    controller.SetNodeFormatPriority(&hi_prio, 20);
    controller.SetNodeFormatPriority(&tie_early, 5);
    controller.SetNodeFormatPriority(&tie_late, 5);
  };

  // 4 unique primary slabs (shared_prim, hi_prio, tie_early, tie_late), each 16/16 with 12 shrinkable QMoE slots.
  // Reclaiming 30 slots must drain tie_late (12) -> tie_early (12) -> hi_prio (6) while leaving shared_prim 16/16.
  {
    MockOffloadNode shared_prim(0, kExperts), shared_foll(1, kExperts), hi_prio(2, kExperts),
        tie_early(3, kExperts), tie_late(4, kExperts);
    MoeOffloadSessionPolicy policy = StaticPolicy(4 * kFullNodeBytes);
    policy.elastic_reclaim_bytes = 30 * kDeviceSlotBytes;
    QMoESessionController controller(/*device_id=*/0);
    configure_nodes(shared_prim, shared_foll, hi_prio, tie_early, tie_late, controller, policy);
    QMoESessionController::SessionPlanReport report;
    ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());

    EXPECT_EQ(tie_late.Plan().core_resident_slots, 4);
    EXPECT_EQ(tie_early.Plan().core_resident_slots, 4);
    EXPECT_EQ(hi_prio.Plan().core_resident_slots, 10);
    EXPECT_EQ(shared_prim.Plan().core_resident_slots, 16);
    EXPECT_EQ(shared_foll.Plan().core_resident_slots, 16);

    // Verify identical victim order at runtime: reclaiming 15 slots drains tie_late (12) + tie_early (3),
    // leaving hi_prio and shared_prim untouched.
    uint64_t evicted = 0;
    ASSERT_TRUE(controller.TrySetSessionElasticReclaimBytes(15 * kDeviceSlotBytes, evicted).IsOK());
    EXPECT_EQ(evicted, 15 * kDeviceSlotBytes);
    EXPECT_EQ(tie_late.CurrentElasticEvictedBytes(), 12 * kDeviceSlotBytes);
    EXPECT_EQ(tie_early.CurrentElasticEvictedBytes(), 3 * kDeviceSlotBytes);
    EXPECT_EQ(hi_prio.CurrentElasticEvictedBytes(), 0u);
    EXPECT_EQ(hi_prio.EvictCalls(), 0);
    EXPECT_EQ(shared_prim.CurrentElasticEvictedBytes(), 0u);
  }
}

TEST(QMoEOffloadAdmissionTest, RuntimeElasticReclaimStopsAtTargetContinuesOnPartialNodeAndRestoresZero) {
  constexpr int32_t kExperts = 16;
  const uint64_t kFullNodeBytes = kFixedTableBytes + kExperts * kDeviceSlotBytes;

  MockOffloadNode l0(0, kExperts), l1(1, kExperts), l2(2, kExperts);
  l0.Descriptor().op_type = "QMoE";
  l1.Descriptor().op_type = "QMoE";
  l2.Descriptor().op_type = "QMoE";
  MoeOffloadSessionPolicy policy = StaticPolicy(3 * kFullNodeBytes);
  policy.elastic_reclaim_bytes = 36 * kDeviceSlotBytes;  // 12 elastic slots (1200B) on each of the 3 layers

  QMoESessionController controller(/*device_id=*/0);
  int32_t i0 = 0, i1 = 1, i2 = 2;
  controller.RegisterMoeOffloadNode(&l0, policy, i0);
  controller.RegisterMoeOffloadNode(&l1, policy, i1);
  controller.RegisterMoeOffloadNode(&l2, policy, i2);
  QMoESessionController::SessionPlanReport report;
  ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());
  ASSERT_EQ(l0.Plan().core_resident_slots, 4);
  ASSERT_EQ(l1.Plan().core_resident_slots, 4);
  ASSERT_EQ(l2.Plan().core_resident_slots, 4);

  // 1) Target 800B (< 1200B single slab): l2 satisfies the request alone; l1 and l0 are never called.
  uint64_t evicted = 0;
  ASSERT_TRUE(controller.TrySetSessionElasticReclaimBytes(8 * kDeviceSlotBytes, evicted).IsOK());
  EXPECT_EQ(evicted, 8 * kDeviceSlotBytes);
  EXPECT_EQ(l2.EvictCalls(), 1);
  EXPECT_EQ(l1.EvictCalls(), 0);
  EXPECT_EQ(l0.EvictCalls(), 0);

  // 2) Restore to 0B.
  ASSERT_TRUE(controller.TrySetSessionElasticReclaimBytes(0, evicted).IsOK());
  EXPECT_EQ(evicted, 0u);
  EXPECT_EQ(l2.CurrentElasticEvictedBytes(), 0u);

  // 3) Cap l2 to free at most 500B (less than requested 1400B): controller continues to l1 for the remaining 900B
  //    and still stops before touching l0.
  l0.ResetElasticCallCounts();
  l1.ResetElasticCallCounts();
  l2.ResetElasticCallCounts();
  l2.SetRuntimeEvictCapBytes(5 * kDeviceSlotBytes);
  ASSERT_TRUE(controller.TrySetSessionElasticReclaimBytes(14 * kDeviceSlotBytes, evicted).IsOK());
  EXPECT_EQ(evicted, 14 * kDeviceSlotBytes);
  EXPECT_EQ(l2.CurrentElasticEvictedBytes(), 5 * kDeviceSlotBytes);
  EXPECT_EQ(l1.CurrentElasticEvictedBytes(), 9 * kDeviceSlotBytes);
  EXPECT_EQ(l0.CurrentElasticEvictedBytes(), 0u);
  EXPECT_EQ(l0.EvictCalls(), 0);

  // 4) Target 0 restores all elastic memory.
  ASSERT_TRUE(controller.TrySetSessionElasticReclaimBytes(0, evicted).IsOK());
  EXPECT_EQ(evicted, 0u);
  EXPECT_EQ(l2.CurrentElasticEvictedBytes(), 0u);
  EXPECT_EQ(l1.CurrentElasticEvictedBytes(), 0u);
}

TEST(QMoEOffloadAdmissionTest, CudaVmmMultiBankBufferShrinkAndGrowPreservesCoreAndBasePointers) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    GTEST_SKIP() << "No CUDA device available.";
  }
  constexpr size_t kSlotBytes = 512 * 1024;  // 512 KiB/slot -> 4 slots per 2 MiB page
  const size_t bank_slot_bytes[3] = {kSlotBytes, kSlotBytes, kSlotBytes};
  auto vmm = CudaVmmMultiBankBuffer::TryCreate(/*device_id=*/0, bank_slot_bytes, 3, /*max_slots=*/16, /*min_slots=*/4);
  if (!vmm) {
    GTEST_SKIP() << "CUDA Driver VMM API not available on this host.";
  }
  uint8_t* const b0 = vmm->BankPtr(0);
  uint8_t* const b1 = vmm->BankPtr(1);
  uint8_t* const b2 = vmm->BankPtr(2);
  const size_t full_bytes = vmm->MappedBytes();
  EXPECT_EQ(vmm->ActiveSlots(), 16);
  EXPECT_GE(full_bytes, 3 * 16 * kSlotBytes);

  ASSERT_EQ(cudaMemset(b0, 0x5A, 4 * kSlotBytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(b1, 0x3C, 4 * kSlotBytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(b2, 0xA5, 4 * kSlotBytes), cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const size_t freed = vmm->ShrinkToSlots(4);
  EXPECT_GT(freed, 0u);
  EXPECT_EQ(vmm->ActiveSlots(), 4);
  EXPECT_EQ(vmm->BankPtr(0), b0);
  EXPECT_EQ(vmm->BankPtr(1), b1);
  EXPECT_EQ(vmm->BankPtr(2), b2);

  uint8_t host_check[16]{};
  ASSERT_EQ(cudaMemcpy(host_check, b0, sizeof(host_check), cudaMemcpyDeviceToHost), cudaSuccess);
  for (uint8_t v : host_check) EXPECT_EQ(v, 0x5Au);

  EXPECT_EQ(vmm->GrowToSlots(16), 16);
  EXPECT_EQ(vmm->MappedBytes(), full_bytes);
  EXPECT_EQ(vmm->EvictedBytes(), 0u);
}

TEST(QMoEOffloadAdmissionTest, PeerDevicePolicyParsingAndValidation) {
  {
    ConfigOptions cfg;
    ASSERT_TRUE(cfg.AddConfigEntry("session.moe.offload.mode", "required").IsOK());
    ASSERT_TRUE(cfg.AddConfigEntry("session.moe.offload.peer_device_ids", "auto").IsOK());
    ASSERT_TRUE(cfg.AddConfigEntry("session.moe.offload.peer_device_expert_bytes", "1048576").IsOK());
    MoeOffloadSessionPolicy parsed{};
    ASSERT_TRUE(MoeOffloadSessionPolicy::ParseFromConfigOptions(cfg, {}, parsed).IsOK());
    EXPECT_TRUE(parsed.peer_devices_auto);
    EXPECT_TRUE(parsed.peer_device_ids.empty());
    EXPECT_FALSE(parsed.peer_device_expert_bytes.is_auto);
    EXPECT_EQ(parsed.peer_device_expert_bytes.bytes, 1048576u);
  }
  {
    // Up to 7 peer GPUs (= 8 GPUs total including primary) is valid.
    ConfigOptions cfg8;
    ASSERT_TRUE(cfg8.AddConfigEntry("session.moe.offload.peer_device_ids", "1,2,3,4,5,6,7").IsOK());
    MoeOffloadSessionPolicy parsed{};
    ASSERT_TRUE(MoeOffloadSessionPolicy::ParseFromConfigOptions(cfg8, {}, parsed).IsOK());
    ASSERT_EQ(parsed.peer_device_ids.size(), 7u);
    EXPECT_EQ(parsed.peer_device_ids[0], 1);
    EXPECT_EQ(parsed.peer_device_ids[6], 7);
  }
  {
    // >7 peer GPUs (9+ GPUs total) or duplicate ordinals must fail validation.
    ConfigOptions too_many;
    ASSERT_TRUE(too_many.AddConfigEntry("session.moe.offload.peer_device_ids", "1,2,3,4,5,6,7,8").IsOK());
    MoeOffloadSessionPolicy parsed{};
    EXPECT_FALSE(MoeOffloadSessionPolicy::ParseFromConfigOptions(too_many, {}, parsed).IsOK());

    ConfigOptions dup;
    ASSERT_TRUE(dup.AddConfigEntry("session.moe.offload.peer_device_ids", "1,2,1").IsOK());
    EXPECT_FALSE(MoeOffloadSessionPolicy::ParseFromConfigOptions(dup, {}, parsed).IsOK());
  }
  {
    ConfigOptions bad;
    ASSERT_TRUE(bad.AddConfigEntry("session.moe.offload.peer_device_ids", "gpuX").IsOK());
    MoeOffloadSessionPolicy parsed{};
    EXPECT_FALSE(MoeOffloadSessionPolicy::ParseFromConfigOptions(bad, {}, parsed).IsOK());

    // Singular `session.moe.offload.peer_device_id` is not supported and must be rejected as an unknown key.
    ConfigOptions singular_key;
    ASSERT_TRUE(singular_key.AddConfigEntry("session.moe.offload.peer_device_id", "1").IsOK());
    EXPECT_FALSE(MoeOffloadSessionPolicy::ParseFromConfigOptions(singular_key, {}, parsed).IsOK());
  }
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count >= 1) {
    MockOffloadNode n0(0, 8);
    MoeOffloadSessionPolicy policy = StaticPolicy(kFixedTableBytes + 2 * kDeviceSlotBytes);
    policy.peer_device_ids = {0};  // same as primary device_id=0 -> must fail
    QMoESessionController controller(0);
    int32_t l0 = 0;
    controller.RegisterMoeOffloadNode(&n0, policy, l0);
    QMoESessionController::SessionPlanReport report;
    EXPECT_FALSE(controller.PlanAndAdmitSession(report).IsOK());
  }
}

TEST(QMoEOffloadAdmissionTest, PeerDeviceAdmitsDisjointTier1ExpertsOnTwoGpus) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
    GTEST_SKIP() << "Requires at least 2 visible CUDA devices.";
  }
  class PeerMockNode final : public MockOffloadNode {
   public:
    using MockOffloadNode::MockOffloadNode;
    int NumPeerDevices() const noexcept override { return static_cast<int>(Plan().peers.size()); }
    int PeerDeviceId(int idx = 0) const noexcept override {
      return (idx >= 0 && static_cast<size_t>(idx) < Plan().peers.size())
                 ? Plan().peers[static_cast<size_t>(idx)].device_id
                 : -1;
    }
  };

  PeerMockNode n0(0, 16);
  PeerMockNode n1(1, 16);
  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 8 * kDeviceSlotBytes);
  policy.peer_device_ids = {1};
  policy.peer_device_expert_bytes.is_auto = false;
  policy.peer_device_expert_bytes.bytes = 2 * kFixedTableBytes + 12 * kDeviceSlotBytes;

  QMoESessionController controller(0);
  int32_t l0 = 0, l1 = 1;
  controller.RegisterMoeOffloadNode(&n0, policy, l0);
  controller.RegisterMoeOffloadNode(&n1, policy, l1);
  QMoESessionController::SessionPlanReport report;
  ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());

  EXPECT_EQ(controller.NumPeerDevices(), 1);
  EXPECT_EQ(controller.PeerDeviceId(0), 1);
  EXPECT_NE(controller.PeerDecodeStream(0), nullptr);
  EXPECT_EQ(n0.Plan().resident_slots, 4);
  EXPECT_EQ(n1.Plan().resident_slots, 4);
  ASSERT_EQ(n0.Plan().peers.size(), 1u);
  ASSERT_EQ(n1.Plan().peers.size(), 1u);
  EXPECT_EQ(n0.Plan().peers[0].device_id, 1);
  EXPECT_EQ(n1.Plan().peers[0].device_id, 1);
  EXPECT_EQ(n0.Plan().TotalPeerResidentSlots(), 6);
  EXPECT_EQ(n1.Plan().TotalPeerResidentSlots(), 6);

  for (const PeerMockNode* node : {&n0, &n1}) {
    for (int32_t pe : node->Plan().peers[0].initial_resident_experts) {
      EXPECT_EQ(std::find(node->Plan().initial_resident_experts.begin(),
                          node->Plan().initial_resident_experts.end(), pe),
                node->Plan().initial_resident_experts.end())
          << "Peer expert " << pe << " duplicated primary GPU resident expert!";
    }
  }
}

TEST(QMoEOffloadAdmissionTest, PeerBudgetExcludesNodesWithoutPeerResidency) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    GTEST_SKIP() << "Requires at least 1 visible CUDA device.";
  }
  MockOffloadNode primary_only(0, 16);
  primary_only.Capabilities().supports_peer_residency = false;
  MockOffloadNode peer_capable(1, 16);
  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 8 * kDeviceSlotBytes);
  policy.peer_devices_auto = true;
  policy.peer_device_expert_bytes = BudgetSpec{false, kFixedTableBytes + 4 * kDeviceSlotBytes};

  QMoESessionController controller(0);
  QMoESessionController::PeerDeviceProbeInfo peer{};
  peer.device_id = 1;
  peer.compute_major = 8;
  peer.usable_free_bytes = 8ULL << 30;
  peer.total_vram_bytes = 16ULL << 30;
  peer.mock_only = true;
  controller.SetPeerTopologyForTesting({peer});
  int32_t l0 = 0, l1 = 1;
  controller.RegisterMoeOffloadNode(&primary_only, policy, l0);
  controller.RegisterMoeOffloadNode(&peer_capable, policy, l1);

  QMoESessionController::SessionPlanReport report;
  ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());
  EXPECT_TRUE(primary_only.Plan().peers.empty());
  EXPECT_EQ(peer_capable.Plan().TotalPeerResidentSlots(), 4);
  EXPECT_EQ(peer_capable.Plan().TotalAdmittedPeerBytes(), policy.peer_device_expert_bytes.bytes);
}

TEST(QMoEOffloadAdmissionTest, MultiPeerUpToEightGpusAdmitsGloballyDisjointExperts) {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    GTEST_SKIP() << "Requires at least 1 visible CUDA device.";
  }
  class MultiPeerMockNode final : public MockOffloadNode {
   public:
    using MockOffloadNode::MockOffloadNode;
    int NumPeerDevices() const noexcept override { return static_cast<int>(Plan().peers.size()); }
    int PeerDeviceId(int idx = 0) const noexcept override {
      return (idx >= 0 && static_cast<size_t>(idx) < Plan().peers.size())
                 ? Plan().peers[static_cast<size_t>(idx)].device_id
                 : -1;
    }
  };

  // 2 layers x 64 experts = 128 experts total. Primary GPU admits 4/layer, each of 7 peer GPUs admits 8/layer ->
  // 4 + 7 * 8 = 60 experts/layer across 8 GPUs, all pairwise disjoint.
  MultiPeerMockNode n0(0, 64);
  MultiPeerMockNode n1(1, 64);
  MoeOffloadSessionPolicy policy = StaticPolicy(2 * kFixedTableBytes + 8 * kDeviceSlotBytes);
  policy.peer_devices_auto = true;
  policy.peer_device_expert_bytes.is_auto = false;
  policy.peer_device_expert_bytes.bytes = 2 * kFixedTableBytes + 16 * kDeviceSlotBytes;

  QMoESessionController controller(0);
  std::vector<QMoESessionController::PeerDeviceProbeInfo> mock_peers;
  for (int d = 1; d <= 7; ++d) {
    QMoESessionController::PeerDeviceProbeInfo info{};
    info.device_id = d;
    info.compute_major = 8;
    info.usable_free_bytes = (8ULL + static_cast<uint64_t>(8 - d)) << 30;
    info.total_vram_bytes = 16ULL << 30;
    info.sm_count = 36;
    info.clock_khz = 2000000;
    info.mock_only = true;
    mock_peers.push_back(info);
  }
  controller.SetPeerTopologyForTesting(mock_peers);
  int32_t l0 = 0, l1 = 1;
  controller.RegisterMoeOffloadNode(&n0, policy, l0);
  controller.RegisterMoeOffloadNode(&n1, policy, l1);

  QMoESessionController::SessionPlanReport report;
  ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());
  EXPECT_EQ(controller.NumPeerDevices(), 7);

  for (const MultiPeerMockNode* node : {&n0, &n1}) {
    ASSERT_EQ(node->Plan().peers.size(), 7u);
    EXPECT_EQ(node->Plan().resident_slots, 4);
    EXPECT_EQ(node->Plan().TotalPeerResidentSlots(), 56);
    std::vector<uint8_t> seen(64, 0);
    for (int32_t e : node->Plan().initial_resident_experts) {
      ASSERT_GE(e, 0);
      ASSERT_LT(e, 64);
      EXPECT_EQ(seen[static_cast<size_t>(e)], 0u);
      seen[static_cast<size_t>(e)] = 1;
    }
    for (size_t p = 0; p < node->Plan().peers.size(); ++p) {
      EXPECT_EQ(node->Plan().peers[p].device_id, static_cast<int32_t>(p + 1));
      EXPECT_EQ(node->Plan().peers[p].resident_slots, 8);
      for (int32_t pe : node->Plan().peers[p].initial_resident_experts) {
        ASSERT_GE(pe, 0);
        ASSERT_LT(pe, 64);
        EXPECT_EQ(seen[static_cast<size_t>(pe)], 0u)
            << "Duplicate expert " << pe << " admitted on peer index " << p;
        seen[static_cast<size_t>(pe)] = 1;
      }
    }
  }
  EXPECT_NE(report.summary.find("peer_devices=1,2,3,4,5,6,7"), std::string::npos);
  EXPECT_NE(report.summary.find("peer_resident_slots=112"), std::string::npos);
}

#if !defined(DISABLE_CONTRIB_OPS) && !defined(USE_CUDA_MINIMAL) && ORT_MOE_PACKED_CPU_X86_64
TEST(QMoEOffloadAdmissionTest, Avx2SituSmallInputAndNanRegression) {
  if (!onnxruntime::contrib::qmoe_shared::CpuHasAvx2FmaF16c()) {
    GTEST_SKIP() << "Requires AVX2 + FMA + F16C";
  }
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  alignas(32) const float gate_in[8] = {1.0f, -1.0f, 1e-4f, -1e-4f, 0.0f, 0.5f, nan_v, 1.0f};
  alignas(32) const float up_in[8] = {1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1e-3f, 1.0f, nan_v};
  alignas(32) float out[8] = {};
  constexpr float kBeta = 4.0f;
  constexpr float kLinearBeta = 1e8f;
  onnxruntime::contrib::cuda::moe_packed_cpu::ApplyFc1ActBf16Avx2(
      gate_in, up_in, out, 8, /*gu_scale=*/1.0f, /*situ=*/true, kBeta, kLinearBeta);

  auto eval_ref = [](float gd, float ud) -> float {
    const float gv = BFloat16(gd).ToFloat();
    const float uv = BFloat16(ud).ToFloat();
    const float sig = 1.0f / (1.0f + std::exp(-gv));
    const float g_act = (kBeta * std::tanh(gv / kBeta)) * sig;
    const float u_act = (kLinearBeta * std::tanh(uv / kLinearBeta));
    return BFloat16(g_act * u_act).ToFloat();
  };

  EXPECT_FLOAT_EQ(out[0], 0.71484375f);
  for (int i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(out[i], eval_ref(gate_in[i], up_in[i])) << "i=" << i;
  }
  EXPECT_TRUE(std::isnan(out[6]));
  EXPECT_TRUE(std::isnan(out[7]));
}

TEST(QMoEOffloadAdmissionTest, Q8_0Fc2BatchMatchesSingleTokenUnderExtremeCancellation) {
  if (!onnxruntime::contrib::qmoe_shared::CpuHasAvx2FmaF16c()) {
    GTEST_SKIP() << "Requires AVX2 + FMA + F16C";
  }
  constexpr int kTypeQ8_0 = 8;
  constexpr int kK = 32;
  constexpr size_t kRowBytes = 34;
  constexpr int kNRows = 4;

  std::vector<uint8_t> weights(kNRows * kRowBytes, 0);
  for (int c = 0; c < kNRows; ++c) {
    uint8_t* blk = weights.data() + c * kRowBytes;
    blk[0] = 0x00;
    blk[1] = 0x3C;
    for (int j = 0; j < 32; ++j) {
      blk[2 + j] = 1;
    }
  }

  alignas(32) float x0[kK] = {};
  alignas(32) float x1[kK] = {};
  alignas(32) float x2[kK] = {};
  x0[0] = 0x1p25f;
  x0[8] = -0x1p25f;
  x0[16] = 1.0f;
  x0[24] = 0.0f;

  x1[0] = -0x1p25f;
  x1[8] = 0x1p25f;
  x1[16] = 0.0f;
  x1[24] = 2.0f;

  x2[0] = 0x1p25f;
  x2[8] = -0x1p25f;
  x2[16] = 3.0f;
  x2[24] = 0.0f;

  const float* single_ptrs_0[1] = {x0};
  const float* single_ptrs_1[1] = {x1};
  const float* single_ptrs_2[1] = {x2};
  const float* paired_ptrs[2] = {x0, x1};
  const float* triple_ptrs[3] = {x0, x1, x2};

  float single_0[4] = {}, single_1[4] = {}, single_2[4] = {};
  float paired[8] = {};
  float triple[12] = {};

  ASSERT_EQ(onnxruntime::contrib::cuda::moe_packed_cpu::GgufDotRowsBy4Avx2(
                weights.data(), kRowBytes, kNRows, kTypeQ8_0, kK, single_ptrs_0, 1, single_0, 4),
            kNRows);
  ASSERT_EQ(onnxruntime::contrib::cuda::moe_packed_cpu::GgufDotRowsBy4Avx2(
                weights.data(), kRowBytes, kNRows, kTypeQ8_0, kK, single_ptrs_1, 1, single_1, 4),
            kNRows);
  ASSERT_EQ(onnxruntime::contrib::cuda::moe_packed_cpu::GgufDotRowsBy4Avx2(
                weights.data(), kRowBytes, kNRows, kTypeQ8_0, kK, single_ptrs_2, 1, single_2, 4),
            kNRows);
  ASSERT_EQ(onnxruntime::contrib::cuda::moe_packed_cpu::GgufDotRowsBy4Avx2(
                weights.data(), kRowBytes, kNRows, kTypeQ8_0, kK, paired_ptrs, 2, paired, 4),
            kNRows);
  ASSERT_EQ(onnxruntime::contrib::cuda::moe_packed_cpu::GgufDotRowsBy4Avx2(
                weights.data(), kRowBytes, kNRows, kTypeQ8_0, kK, triple_ptrs, 3, triple, 4),
            kNRows);

  for (int c = 0; c < kNRows; ++c) {
    EXPECT_FLOAT_EQ(single_0[c], 1.0f) << "c=" << c;
    EXPECT_FLOAT_EQ(single_1[c], 2.0f) << "c=" << c;
    EXPECT_FLOAT_EQ(single_2[c], 3.0f) << "c=" << c;
    EXPECT_FLOAT_EQ(paired[0 * 4 + c], single_0[c]) << "c=" << c;
    EXPECT_FLOAT_EQ(paired[1 * 4 + c], single_1[c]) << "c=" << c;
    EXPECT_FLOAT_EQ(triple[0 * 4 + c], single_0[c]) << "c=" << c;
    EXPECT_FLOAT_EQ(triple[1 * 4 + c], single_1[c]) << "c=" << c;
    EXPECT_FLOAT_EQ(triple[2 * 4 + c], single_2[c]) << "c=" << c;
  }
}
#endif

TEST(QMoEOffloadAdmissionTest, HomogeneousFourByteStrpBalancesLayersWhileHeterogeneousPreservesGlobalRank) {
  constexpr uint32_t kStrpMagic = 0x50525453u;
  constexpr int32_t kLayers = 24;
  constexpr int32_t kExperts = 32;
  const auto strp_path = std::filesystem::temp_directory_path() / "ort_qmoe_skewed_4b_strp_test.bin";
  struct TempFileGuard {
    std::filesystem::path p;
    ~TempFileGuard() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } guard{strp_path};

  // Write a layer-major skewed 4-byte STRP profile where all experts of early layers precede late layers,
  // with reversed within-layer expert order (kExperts - 1 down to 0) to verify per-layer rank preservation.
  {
    std::ofstream out(strp_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.good());
    const uint32_t n_ranked = static_cast<uint32_t>(kLayers * kExperts);
    const uint32_t hdr[6] = {kStrpMagic, 1u, static_cast<uint32_t>(kLayers), static_cast<uint32_t>(kExperts),
                             n_ranked, n_ranked};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (int32_t l = 0; l < kLayers; ++l) {
      for (int32_t e = kExperts - 1; e >= 0; --e) {
        const uint16_t pair[2] = {static_cast<uint16_t>(l), static_cast<uint16_t>(e)};
        out.write(reinterpret_cast<const char*>(pair), sizeof(pair));
      }
    }
    ASSERT_TRUE(out.good());
  }

  // 1) Homogeneous 24-layer QMoE (identical slot bytes and expert counts): balanced across layers,
  //    preserving each layer's within-layer expert ranking and shrinking elastic cores evenly.
  {
    std::vector<MockOffloadNode> nodes;
    nodes.reserve(kLayers);
    for (int32_t l = 0; l < kLayers; ++l) {
      nodes.emplace_back(l, kExperts);
      nodes.back().Descriptor().op_type = "QMoE";
    }
    constexpr int32_t kTargetSlotsPerLayer = 16;
    const uint64_t budget =
        static_cast<uint64_t>(kLayers) * (kFixedTableBytes + kTargetSlotsPerLayer * kDeviceSlotBytes);
    MoeOffloadSessionPolicy policy = StaticPolicy(budget);
    policy.popularity_file = strp_path;
    policy.popularity_file_explicit = true;
    policy.elastic_reclaim_bytes = static_cast<uint64_t>(kLayers) * 4 * kDeviceSlotBytes;

    QMoESessionController controller(/*device_id=*/0);
    for (int32_t l = 0; l < kLayers; ++l) {
      int32_t idx = l;
      controller.RegisterMoeOffloadNode(&nodes[static_cast<size_t>(l)], policy, idx);
    }
    QMoESessionController::SessionPlanReport report;
    ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());
    for (int32_t l = 0; l < kLayers; ++l) {
      const auto& plan = nodes[static_cast<size_t>(l)].Plan();
      EXPECT_EQ(plan.resident_slots, kTargetSlotsPerLayer) << "layer=" << l;
      EXPECT_EQ(plan.core_resident_slots, kTargetSlotsPerLayer - 4) << "layer=" << l;
      ASSERT_EQ(plan.initial_resident_experts.size(), static_cast<size_t>(kTargetSlotsPerLayer));
      EXPECT_EQ(plan.initial_resident_experts.front(), kExperts - 1) << "layer=" << l;
      EXPECT_EQ(plan.initial_resident_experts.back(), kExperts - kTargetSlotsPerLayer) << "layer=" << l;
    }
  }

  // 2) Heterogeneous 24-layer QMoE (mixed slot byte sizes across layers): preserves global STRP ordering.
  {
    std::vector<MockOffloadNode> nodes;
    nodes.reserve(kLayers);
    uint64_t total_fixed = 0;
    uint64_t half_slots_budget = 0;
    for (int32_t l = 0; l < kLayers; ++l) {
      nodes.emplace_back(l, kExperts);
      nodes.back().Descriptor().op_type = "QMoE";
      const uint64_t slot_bytes = (l < kLayers / 2) ? kDeviceSlotBytes : (2 * kDeviceSlotBytes);
      nodes.back().Capabilities().gpu_slot_bytes = slot_bytes;
      total_fixed += kFixedTableBytes;
      half_slots_budget += 12 * slot_bytes;
    }
    MoeOffloadSessionPolicy policy = StaticPolicy(total_fixed + half_slots_budget);
    policy.popularity_file = strp_path;
    policy.popularity_file_explicit = true;

    QMoESessionController controller(/*device_id=*/0);
    for (int32_t l = 0; l < kLayers; ++l) {
      int32_t idx = l;
      controller.RegisterMoeOffloadNode(&nodes[static_cast<size_t>(l)], policy, idx);
    }
    QMoESessionController::SessionPlanReport report;
    ASSERT_TRUE(controller.PlanAndAdmitSession(report).IsOK());
    // Early layers follow global STRP order and take full residency while late layers stay at the 4-slot floor.
    EXPECT_EQ(nodes[0].Plan().resident_slots, kExperts);
    EXPECT_EQ(nodes[kLayers - 1].Plan().resident_slots, 4);
  }

  // With one slot less than full residency, all but one layer can drop their adaptive spares and become full.
  {
    constexpr uint64_t kBudget = kLayers * kFixedTableBytes + (kLayers * kExperts - 1) * kDeviceSlotBytes;
    MoeOffloadSessionPolicy policy = StaticPolicy(kBudget);
    policy.placement = moe_offload::PlacementPolicy::kAdaptive;
    policy.popularity_file = strp_path;
    policy.popularity_file_explicit = true;

    std::vector<MockOffloadNode> nodes;
    nodes.reserve(kLayers);
    QMoESessionController controller(/*device_id=*/0);
    for (int32_t l = 0; l < kLayers; ++l) {
      nodes.emplace_back(l, kExperts);
      nodes.back().Descriptor().op_type = "QMoE";
      int32_t idx = l;
      controller.RegisterMoeOffloadNode(&nodes.back(), policy, idx);
    }

    QMoESessionController::SessionPlanReport report;
    const auto status = controller.PlanAndAdmitSession(report);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    int32_t full_layers = 0;
    uint64_t admitted_bytes = 0;
    for (const auto& node : nodes) {
      const auto& plan = node.Plan();
      const bool full = plan.resident_slots == kExperts;
      full_layers += full ? 1 : 0;
      admitted_bytes += plan.admitted_gpu_expert_bytes;
      EXPECT_EQ(plan.resident_slots, full ? kExperts : kExperts - 3);
      EXPECT_EQ(plan.spare_slots, full ? 0 : 2);
      ASSERT_EQ(plan.initial_resident_experts.size(), static_cast<size_t>(plan.resident_slots));
      for (int32_t rank = 0; rank < plan.resident_slots; ++rank) {
        EXPECT_EQ(plan.initial_resident_experts[static_cast<size_t>(rank)], kExperts - 1 - rank);
      }
    }
    EXPECT_EQ(full_layers, kLayers - 1);
    EXPECT_EQ(admitted_bytes, kBudget);
  }
}

}  // namespace test
}  // namespace cuda
}  // namespace onnxruntime
