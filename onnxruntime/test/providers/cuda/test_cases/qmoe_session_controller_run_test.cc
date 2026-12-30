// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Run bookkeeping of QMoESessionController. An invocation record stands for one logical execution of an offload node.
// These tests drive the records directly, so they need neither a model nor a stream nor a GPU.

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "gtest/gtest.h"

#include "core/common/status.h"
#include "core/providers/cuda/cuda_vmm_buffer.h"
#include "core/providers/cuda/kv_block_store.h"
#include "core/providers/cuda/qmoe_session_controller.h"

namespace onnxruntime {
namespace cuda {
namespace test {
namespace {

std::shared_ptr<QMoEInvocationRecord> MakeRecord(const std::string& node_name) {
  auto record = std::make_shared<QMoEInvocationRecord>();
  record->node_name = node_name;
  return record;
}

void StageObservation(QMoEInvocationRecord& record, int* commits) {
  std::lock_guard<std::mutex> lock(record.mutex);
  record.commit_observation = [commits]() { ++*commits; };
}

class QMoESessionControllerRunTest : public ::testing::Test {
 protected:
  void SetUp() override { controller_.RegisterOffloadNode(); }

  void StartRun() {
    const common::Status status = controller_.OnRunStart();
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  }

  common::Status EndRun(bool run_succeeded = true) {
    return controller_.OnRunEnd(/*sync_stream=*/true, run_succeeded);
  }

  QMoESessionController controller_{/*device_id=*/0};
};

}  // namespace

// A run that captures a CUDA graph registers the record while capturing and again when the captured graph is replayed
// right away. No controller run starts in between, and the replay is what produces the observation.
TEST_F(QMoESessionControllerRunTest, CaptureAndImmediateReplayCommitOneObservation) {
  StartRun();
  auto record = MakeRecord("moe_0");
  controller_.RegisterInvocation(record);  // while capturing
  controller_.RegisterInvocation(record);  // when the captured graph is replayed

  int commits = 0;
  StageObservation(*record, &commits);  // the CPU side records it while the replay runs

  const common::Status status = EndRun();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(commits, 1);
}

TEST_F(QMoESessionControllerRunTest, CaptureAndImmediateReplayDrainTheDeviceOnce) {
  StartRun();
  auto record = MakeRecord("moe_0");
  int drains = 0;
  record->drain_device = [&drains]() {
    ++drains;
    return common::Status::OK();
  };
  controller_.RegisterInvocation(record);
  controller_.RegisterInvocation(record);

  const common::Status status = EndRun();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(drains, 1);
}

TEST_F(QMoESessionControllerRunTest, ReRegistrationKeepsTheFirstInvocationId) {
  StartRun();
  auto record = MakeRecord("moe_0");
  controller_.RegisterInvocation(record);
  const uint64_t invocation_id = record->invocation_id;
  const uint64_t run_id = record->run_id;
  EXPECT_NE(invocation_id, 0u);

  controller_.RegisterInvocation(record);
  EXPECT_EQ(record->invocation_id, invocation_id);
  EXPECT_EQ(record->run_id, run_id);
  ASSERT_TRUE(EndRun().IsOK());
}

TEST_F(QMoESessionControllerRunTest, DistinctInvocationsEachCommitTheirOwnObservation) {
  StartRun();
  auto first = MakeRecord("moe_0");
  auto second = MakeRecord("moe_1");
  int first_commits = 0;
  int second_commits = 0;
  controller_.RegisterInvocation(first);
  controller_.RegisterInvocation(second);
  controller_.RegisterInvocation(first);
  controller_.RegisterInvocation(second);
  StageObservation(*first, &first_commits);
  StageObservation(*second, &second_commits);
  EXPECT_NE(first->invocation_id, second->invocation_id);

  const common::Status status = EndRun();
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_EQ(first_commits, 1);
  EXPECT_EQ(second_commits, 1);
}

// Replaying a captured graph reuses one record per node, so each run has to register it again.
TEST_F(QMoESessionControllerRunTest, RecordReusedAcrossRunsContributesOncePerRun) {
  auto record = MakeRecord("moe_0");
  int commits = 0;
  uint64_t previous_run_id = 0;
  for (int run = 1; run <= 3; ++run) {
    StartRun();
    controller_.RegisterInvocation(record);
    StageObservation(*record, &commits);
    EXPECT_GT(record->run_id, previous_run_id);
    previous_run_id = record->run_id;

    const common::Status status = EndRun();
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    EXPECT_EQ(commits, run);
  }
}

TEST_F(QMoESessionControllerRunTest, ObservationOfAnUnsuccessfulRunIsDiscardedAndNotCarriedOver) {
  auto record = MakeRecord("moe_0");
  int commits = 0;

  StartRun();
  controller_.RegisterInvocation(record);
  StageObservation(*record, &commits);
  ASSERT_TRUE(EndRun(/*run_succeeded=*/false).IsOK());
  EXPECT_EQ(commits, 0);

  // The next run registers the same record without staging anything. It must not inherit the discarded observation.
  StartRun();
  controller_.RegisterInvocation(record);
  ASSERT_TRUE(EndRun().IsOK());
  EXPECT_EQ(commits, 0);
}

TEST_F(QMoESessionControllerRunTest, FailedInvocationDiscardsTheObservationsOfTheWholeRun) {
  StartRun();
  auto healthy = MakeRecord("moe_0");
  auto failed = MakeRecord("moe_1");
  int healthy_commits = 0;
  int failed_commits = 0;
  controller_.RegisterInvocation(healthy);
  controller_.RegisterInvocation(failed);
  StageObservation(*healthy, &healthy_commits);
  StageObservation(*failed, &failed_commits);
  failed->MarkFailed("injected failure");

  const common::Status status = EndRun();
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("injected failure"), std::string::npos) << status.ErrorMessage();
  EXPECT_EQ(healthy_commits, 0);
  EXPECT_EQ(failed_commits, 0);
}

namespace {

// The lookup a Run's config entries provide.
auto RunEntries(std::map<std::string, std::string> entries) {
  return [entries = std::move(entries)](const char* key, std::string& value) {
    const auto it = entries.find(key);
    if (it == entries.end()) return false;
    value = it->second;
    return true;
  };
}

}  // namespace

TEST_F(QMoESessionControllerRunTest, RunControlsAreScopedToTheRunThatCarriesThem) {
  StartRun();
  ASSERT_TRUE(controller_.ApplyRunControls(RunEntries({{kQMoERunInWarmupConfig, "1"},
                                                       {kQMoERunPrefillNewTurnConfig, "1"},
                                                       {kQMoERunPrefillTotalTokensConfig, "512"}}))
                  .IsOK());
  EXPECT_TRUE(controller_.RunControls().InWarmup());
  EXPECT_EQ(controller_.RunControls().PrefillTotalTokens(0), 512);

  ASSERT_TRUE(EndRun().IsOK());
  EXPECT_FALSE(controller_.RunControls().InWarmup());
  EXPECT_FALSE(controller_.RunControls().ConsumePrefillNewTurn());
  EXPECT_EQ(controller_.RunControls().PrefillTotalTokens(0), 512);  // the total persists on the session
}

TEST_F(QMoESessionControllerRunTest, RunControlsAreClearedWhenTheRunFails) {
  StartRun();
  ASSERT_TRUE(controller_.ApplyRunControls(RunEntries({{kQMoERunInWarmupConfig, "1"}})).IsOK());
  ASSERT_TRUE(EndRun(/*run_succeeded=*/false).IsOK());
  EXPECT_FALSE(controller_.RunControls().InWarmup());
}

TEST_F(QMoESessionControllerRunTest, MalformedRunControlFailsTheRunAndLeavesTheSessionUsable) {
  StartRun();
  const common::Status status =
      controller_.ApplyRunControls(RunEntries({{kQMoERunPrefillTotalTokensConfig, "many"}, {kQMoERunInWarmupConfig, "1"}}));
  ASSERT_FALSE(status.IsOK());
  EXPECT_EQ(status.Code(), common::INVALID_ARGUMENT);
  EXPECT_NE(status.ErrorMessage().find(kQMoERunPrefillTotalTokensConfig), std::string::npos) << status.ErrorMessage();
  EXPECT_FALSE(controller_.RunControls().InWarmup()) << "a rejected set of entries applies nothing";

  // The execution provider ends the controller run when OnRunStart fails after the controller started it.
  ASSERT_TRUE(EndRun(/*run_succeeded=*/false).IsOK());
  StartRun();
  ASSERT_TRUE(EndRun().IsOK());
}

TEST_F(QMoESessionControllerRunTest, HandoffRequestIsPendingOnlyAfterTheRunCompletes) {
  StartRun();
  ASSERT_TRUE(controller_.ApplyRunControls(RunEntries({{kQMoERunPrefillHandoffDoneConfig, "1"}})).IsOK());
  EXPECT_FALSE(controller_.RunControls().HandoffDonePending());

  ASSERT_TRUE(EndRun().IsOK());
  EXPECT_TRUE(controller_.RunControls().HandoffDonePending());
  EXPECT_TRUE(controller_.RunControls().ConsumeHandoffDone());
  EXPECT_FALSE(controller_.RunControls().HandoffDonePending());
}

TEST_F(QMoESessionControllerRunTest, HandoffRequestIsDroppedWhenTheRunFails) {
  StartRun();
  ASSERT_TRUE(controller_.ApplyRunControls(RunEntries({{kQMoERunPrefillHandoffDoneConfig, "1"}})).IsOK());
  ASSERT_TRUE(EndRun(/*run_succeeded=*/false).IsOK());
  EXPECT_FALSE(controller_.RunControls().HandoffDonePending());
}

TEST_F(QMoESessionControllerRunTest, HandoffRequestIsDroppedWhenAnInvocationFails) {
  StartRun();
  auto record = MakeRecord("moe_0");
  controller_.RegisterInvocation(record);
  ASSERT_TRUE(controller_.ApplyRunControls(RunEntries({{kQMoERunPrefillHandoffDoneConfig, "1"}})).IsOK());
  record->MarkFailed("injected failure");

  EXPECT_FALSE(EndRun().IsOK());
  EXPECT_FALSE(controller_.RunControls().HandoffDonePending());
}

TEST_F(QMoESessionControllerRunTest, RunControlsOfOneSessionDoNotReachAnotherSession) {
  QMoESessionController other{/*device_id=*/0};
  other.RegisterOffloadNode();

  StartRun();
  ASSERT_TRUE(controller_.ApplyRunControls(RunEntries({{kQMoERunInWarmupConfig, "1"},
                                                       {kQMoERunPrefillNewTurnConfig, "1"},
                                                       {kQMoERunPrefillTotalTokensConfig, "64"},
                                                       {kQMoERunPrefillHandoffDoneConfig, "1"}}))
                  .IsOK());
  EXPECT_FALSE(other.RunControls().InWarmup());
  EXPECT_FALSE(other.RunControls().ConsumePrefillNewTurn());
  EXPECT_EQ(other.RunControls().PrefillTotalTokens(0), 0);

  ASSERT_TRUE(EndRun().IsOK());
  EXPECT_FALSE(other.RunControls().ConsumeHandoffDone());
  EXPECT_TRUE(controller_.RunControls().ConsumeHandoffDone());
}

TEST_F(QMoESessionControllerRunTest, PendingWarmupTrimIsConsumedOnlyByTheSessionThatWarmedUp) {
  QMoESessionController other{/*device_id=*/0};
  other.RegisterOffloadNode();

  EXPECT_FALSE(controller_.ConsumeWarmupTouchedHostPages());
  controller_.MarkWarmupTouchedHostPages();
  EXPECT_FALSE(other.ConsumeWarmupTouchedHostPages());
  EXPECT_TRUE(controller_.ConsumeWarmupTouchedHostPages());
  EXPECT_FALSE(controller_.ConsumeWarmupTouchedHostPages());
}

TEST_F(QMoESessionControllerRunTest, SharedExpertBridgeDeferConsumeFlushDropAndErrors) {
  struct EventLog {
    struct Call {
      int id;
      cudaStream_t stream;
      int trigger;
    };
    std::vector<Call> calls;
    int rc_to_return{0};
  };
  struct EntryCtx {
    EventLog* log;
    int id;
    int rc;
  };
  auto cb = [](void* raw, cudaStream_t stream, void* /*shared_out*/, int trigger) -> int {
    auto* c = static_cast<EntryCtx*>(raw);
    c->log->calls.push_back({c->id, stream, trigger});
    return c->rc;
  };

  MoeSharedExpertBridge& bridge = controller_.SharedExpertBridge();
  bridge.DropAll();
  EXPECT_FALSE(bridge.HasPending());

  const auto s1 = reinterpret_cast<cudaStream_t>(uintptr_t{0x100});
  const auto s2 = reinterpret_cast<cudaStream_t>(uintptr_t{0x200});
  const auto s3 = reinterpret_cast<cudaStream_t>(uintptr_t{0x300});
  int buf_a = 0, buf_b = 0, buf_c = 0, buf_other = 0;

  EventLog log;
  EntryCtx ctx1{&log, 1, 0};
  EntryCtx ctx2{&log, 2, 0};
  EntryCtx ctx3{&log, 3, 7};

  // Defer on s1, then replace on the same stream s1 -> previous entry (1) flushes with trigger=0 on s1.
  EXPECT_EQ(bridge.Defer(s1, &buf_a, cb, &ctx1), 0);
  EXPECT_TRUE(bridge.HasPending());
  EXPECT_EQ(bridge.Defer(s1, &buf_b, cb, &ctx2), 0);
  ASSERT_EQ(log.calls.size(), 1u);
  EXPECT_EQ(log.calls[0].id, 1);
  EXPECT_EQ(log.calls[0].stream, s1);
  EXPECT_EQ(log.calls[0].trigger, 0);

  // Defer an unrelated entry on s2, then consume &buf_b via y on s3 -> entry 2 runs on s3 with trigger=1, entry 3 stays.
  EXPECT_EQ(bridge.Defer(s2, &buf_c, cb, &ctx3), 0);
  EXPECT_EQ(bridge.Consume(s3, &buf_other, &buf_b), 0);
  ASSERT_EQ(log.calls.size(), 2u);
  EXPECT_EQ(log.calls[1].id, 2);
  EXPECT_EQ(log.calls[1].stream, s3);
  EXPECT_EQ(log.calls[1].trigger, 1);
  EXPECT_TRUE(bridge.HasPending());

  // FlushAll invokes remaining entry 3 on its own stream s2 with trigger=0 and propagates its non-zero error code.
  EXPECT_EQ(bridge.FlushAll(), 7);
  EXPECT_FALSE(bridge.HasPending());
  ASSERT_EQ(log.calls.size(), 3u);
  EXPECT_EQ(log.calls[2].id, 3);
  EXPECT_EQ(log.calls[2].stream, s2);
  EXPECT_EQ(log.calls[2].trigger, 0);

  // DropAll clears pending entries without invoking callbacks.
  EXPECT_EQ(bridge.Defer(s1, &buf_a, cb, &ctx1), 0);
  bridge.DropAll();
  EXPECT_FALSE(bridge.HasPending());
  EXPECT_EQ(log.calls.size(), 3u);
}

TEST_F(QMoESessionControllerRunTest, FailedBeforeReplayRollsBackHooksAndAllowsNextRunAndReclaim) {
  int hook0_active = 0;
  int hook0_after_calls = 0;
  int hook1_after_calls = 0;
  bool fail_hook1 = true;

  const int owner0 = 0;
  const int owner1 = 1;
  controller_.RegisterGraphReplayHook(
      &owner0,
      [&](cudaStream_t) {
        ++hook0_active;
        return common::Status::OK();
      },
      [&](cudaStream_t, bool) {
        --hook0_active;
        ++hook0_after_calls;
        return common::Status::OK();
      });
  controller_.RegisterGraphReplayHook(
      &owner1,
      [&](cudaStream_t) {
        if (fail_hook1) {
          return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "injected before_replay failure");
        }
        return common::Status::OK();
      },
      [&](cudaStream_t, bool) {
        ++hook1_after_calls;
        return common::Status::OK();
      });

  // Run 1: before_replay fails on hook 1; hook 0 must be rolled back via after_replay before replay count drops.
  StartRun();
  const common::Status prep_err = controller_.OnBeforeGraphReplay(/*stream=*/nullptr, /*graph_annotation_id=*/0);
  ASSERT_FALSE(prep_err.IsOK());
  EXPECT_EQ(hook0_active, 0);
  EXPECT_EQ(hook0_after_calls, 1);
  EXPECT_EQ(hook1_after_calls, 0);
  ASSERT_TRUE(EndRun(/*run_succeeded=*/false).IsOK());

  // Subsequent normal run and elastic reclaim must both succeed without hanging or seeing leaked state.
  fail_hook1 = false;
  StartRun();
  ASSERT_TRUE(controller_.OnBeforeGraphReplay(/*stream=*/nullptr, /*graph_annotation_id=*/0).IsOK());
  EXPECT_EQ(hook0_active, 1);
  ASSERT_TRUE(controller_.OnAfterGraphReplay(/*stream=*/nullptr, /*sync_stream=*/false).IsOK());
  EXPECT_EQ(hook0_active, 0);
  EXPECT_EQ(hook0_after_calls, 2);
  EXPECT_EQ(hook1_after_calls, 1);
  ASSERT_TRUE(EndRun().IsOK());

  uint64_t evicted = 123;
  const common::Status reclaim_st = controller_.TrySetSessionElasticReclaimBytes(0, evicted);
  EXPECT_TRUE(reclaim_st.IsOK()) << reclaim_st.ErrorMessage();
  EXPECT_EQ(evicted, 0u);
}

TEST(CudaVmmMultiBankBufferTest, RetainsHandleAndBudgetChargeOnMapAndAccessFailureReleaseErrors) {
  struct FakeVmmState {
    size_t granularity = 2u << 20;
    CUmemGenericAllocationHandle next_handle = 1;
    int live_handles = 0;
    bool fail_map = false;
    bool fail_access = false;
    bool fail_release = false;
    static FakeVmmState*& Current() {
      static FakeVmmState* s = nullptr;
      return s;
    }
  };

  auto make_api = []() {
    CudaDriverVmmApi api{};
    api.available = true;
    api.get_granularity = [](size_t* gran, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) -> CUresult {
      *gran = FakeVmmState::Current()->granularity;
      return CUDA_SUCCESS;
    };
    api.address_reserve = [](CUdeviceptr* ptr, size_t, size_t, CUdeviceptr, unsigned long long) -> CUresult {
      *ptr = static_cast<CUdeviceptr>(0x10000000ULL);
      return CUDA_SUCCESS;
    };
    api.address_free = [](CUdeviceptr, size_t) -> CUresult { return CUDA_SUCCESS; };
    api.mem_create = [](CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*,
                        unsigned long long) -> CUresult {
      auto* s = FakeVmmState::Current();
      *h = s->next_handle++;
      ++s->live_handles;
      return CUDA_SUCCESS;
    };
    api.mem_release = [](CUmemGenericAllocationHandle) -> CUresult {
      auto* s = FakeVmmState::Current();
      if (s->fail_release) return CUDA_ERROR_UNKNOWN;
      --s->live_handles;
      return CUDA_SUCCESS;
    };
    api.mem_map = [](CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) -> CUresult {
      return FakeVmmState::Current()->fail_map ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
    };
    api.mem_unmap = [](CUdeviceptr, size_t) -> CUresult { return CUDA_SUCCESS; };
    api.mem_set_access = [](CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) -> CUresult {
      return FakeVmmState::Current()->fail_access ? CUDA_ERROR_NOT_SUPPORTED : CUDA_SUCCESS;
    };
    return api;
  };

  const CudaDriverVmmApi api = make_api();
  constexpr size_t kGran = 2u << 20;
  const size_t bank_slot_bytes[1] = {kGran};

  for (const bool inject_access_failure : {false, true}) {
    SCOPED_TRACE(inject_access_failure ? "access_failure_branch" : "map_failure_branch");
    FakeVmmState state{};
    FakeVmmState::Current() = &state;
    auto physical = std::make_shared<CudaDeviceMemoryBudget>();
    auto account = std::make_shared<SessionBudgetAccount>(physical);

    auto buf = CudaVmmMultiBankBuffer::TryCreateWithApi(
        api, /*device_id=*/0, bank_slot_bytes, /*num_banks=*/1, /*max_slots=*/2, /*min_slots=*/1,
        account, /*manage_cuda_device=*/false);
    ASSERT_NE(buf, nullptr);
    EXPECT_EQ(buf->ActiveSlots(), 2);
    EXPECT_EQ(buf->MappedBytes(), 2 * kGran);
    EXPECT_EQ(physical->GetStats().committed, 2 * kGran);

    // Shrink to 1 slot so growing back to 2 allocates a fresh page.
    bool all_unmapped = false;
    EXPECT_EQ(buf->ShrinkToSlots(1, &all_unmapped), kGran);
    EXPECT_TRUE(all_unmapped);
    EXPECT_EQ(buf->MappedBytes(), kGran);
    EXPECT_EQ(state.live_handles, 1);

    // Inject map-failure or access-failure TOGETHER WITH a failed cuMemRelease.
    state.fail_map = !inject_access_failure;
    state.fail_access = inject_access_failure;
    state.fail_release = true;
    EXPECT_EQ(buf->GrowToSlots(2), 1);
    EXPECT_EQ(buf->PendingReleaseCount(), 1u);
    EXPECT_EQ(state.live_handles, 2);
    EXPECT_EQ(buf->MappedBytes(), 2 * kGran);
    EXPECT_EQ(physical->GetStats().committed, 2 * kGran);

    // Once cuMemRelease recovers, retry via ShrinkToSlots(1) drains the retained handle and drops the charge.
    state.fail_map = false;
    state.fail_access = false;
    state.fail_release = false;
    EXPECT_EQ(buf->ShrinkToSlots(1, &all_unmapped), kGran);
    EXPECT_TRUE(all_unmapped);
    EXPECT_EQ(buf->PendingReleaseCount(), 0u);
    EXPECT_EQ(state.live_handles, 1);
    EXPECT_EQ(buf->MappedBytes(), kGran);
    EXPECT_EQ(physical->GetStats().committed, kGran);

    buf->ReleaseAll();
    EXPECT_EQ(state.live_handles, 0);
    EXPECT_EQ(buf->MappedBytes(), 0u);
    EXPECT_EQ(physical->GetStats().committed, 0u);
    FakeVmmState::Current() = nullptr;
  }
}

// An aliased page belongs to the buffer that created it: the borrower neither charges nor releases it.
TEST(CudaVmmMultiBankBufferTest, AliasedPagesStayOwnedByTheirDonor) {
  struct FakeVmmState {
    CUmemGenericAllocationHandle next_handle = 1;
    std::map<CUmemGenericAllocationHandle, int> releases;  // by created handle
    std::map<CUdeviceptr, CUmemGenericAllocationHandle> mapped;
    CUdeviceptr next_va = 0x10000000ULL;
    int creates_left = 6;  // mem_create fails after this many calls
    int Live() const {
      int live = 0;
      for (const auto& [handle, count] : releases) live += count == 0;
      return live;
    }
    static FakeVmmState*& Current() {
      static FakeVmmState* s = nullptr;
      return s;
    }
  };
  constexpr size_t kGran = size_t{2} << 20;
  FakeVmmState state{};
  FakeVmmState::Current() = &state;

  CudaDriverVmmApi api{};
  api.available = true;
  api.get_granularity = [](size_t* gran, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) -> CUresult {
    *gran = size_t{2} << 20;
    return CUDA_SUCCESS;
  };
  api.address_reserve = [](CUdeviceptr* ptr, size_t size, size_t, CUdeviceptr, unsigned long long) -> CUresult {
    *ptr = FakeVmmState::Current()->next_va;
    FakeVmmState::Current()->next_va += size;
    return CUDA_SUCCESS;
  };
  api.address_free = [](CUdeviceptr, size_t) -> CUresult { return CUDA_SUCCESS; };
  api.mem_create = [](CUmemGenericAllocationHandle* h, size_t, const CUmemAllocationProp*,
                      unsigned long long) -> CUresult {
    if (FakeVmmState::Current()->creates_left-- <= 0) return CUDA_ERROR_OUT_OF_MEMORY;
    *h = FakeVmmState::Current()->next_handle++;
    FakeVmmState::Current()->releases[*h] = 0;
    return CUDA_SUCCESS;
  };
  api.mem_release = [](CUmemGenericAllocationHandle h) -> CUresult {
    ++FakeVmmState::Current()->releases[h];
    return CUDA_SUCCESS;
  };
  api.mem_map = [](CUdeviceptr va, size_t, size_t, CUmemGenericAllocationHandle h, unsigned long long) -> CUresult {
    FakeVmmState::Current()->mapped[va] = h;
    return CUDA_SUCCESS;
  };
  api.mem_unmap = [](CUdeviceptr va, size_t) -> CUresult {
    return FakeVmmState::Current()->mapped.erase(va) == 1 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
  };
  api.mem_set_access = [](CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) -> CUresult { return CUDA_SUCCESS; };

  auto physical = std::make_shared<CudaDeviceMemoryBudget>();
  auto account = std::make_shared<SessionBudgetAccount>(physical);
  const size_t bank_slot_bytes[1] = {kGran};
  auto donor = CudaVmmMultiBankBuffer::TryCreateWithApi(api, /*device_id=*/0, bank_slot_bytes, /*num_banks=*/1,
                                                        /*max_slots=*/4, /*min_slots=*/1, account,
                                                        /*manage_cuda_device=*/false);
  auto borrower = CudaVmmMultiBankBuffer::TryCreateWithApi(api, /*device_id=*/0, bank_slot_bytes, /*num_banks=*/1,
                                                           /*max_slots=*/5, /*min_slots=*/0, account,
                                                           /*manage_cuda_device=*/false, /*initial_slots=*/0);
  ASSERT_NE(donor, nullptr);
  ASSERT_NE(borrower, nullptr);
  EXPECT_EQ(borrower->ActiveSlots(), 0);
  EXPECT_EQ(state.Live(), 4);

  // Only the donor's pages above min_slots are offered; the borrower creates the pages they do not cover.
  const auto tail = donor->TailPageHandles();
  ASSERT_EQ(tail.size(), 3u);
  auto donors = tail;
  EXPECT_EQ(borrower->GrowToSlotsAliased(5, donors), 5);
  EXPECT_TRUE(donors.empty());
  EXPECT_EQ(borrower->AliasedBytes(), 3 * kGran);
  EXPECT_EQ(borrower->ForeignHandles().size(), 3u);
  EXPECT_EQ(borrower->MappedBytes(), 2 * kGran);
  EXPECT_EQ(borrower->TailPageHandles().size(), 2u);
  EXPECT_EQ(state.Live(), 6);
  EXPECT_EQ(physical->GetStats().committed, 6 * kGran);

  // Shrinking unmaps the aliases but frees only the borrower's own pages.
  bool all_unmapped = false;
  EXPECT_EQ(borrower->ShrinkToSlots(0, &all_unmapped), 2 * kGran);
  EXPECT_TRUE(all_unmapped);
  EXPECT_EQ(borrower->AliasedBytes(), 0u);
  EXPECT_TRUE(borrower->ForeignHandles().empty());
  EXPECT_EQ(state.Live(), 4);
  EXPECT_EQ(physical->GetStats().committed, 4 * kGran);

  donors = tail;
  EXPECT_EQ(borrower->GrowToSlotsAliased(3, donors), 3);
  borrower.reset();
  EXPECT_EQ(state.Live(), 4);
  EXPECT_EQ(donor->MappedBytes(), 4 * kGran);

  // The first bank borrows all three pages, but the second one gets memory for a single slot. The growth then unmaps the
  // borrowed pages above that slot, and only the page still borrowed is reported.
  const size_t two_bank_slot_bytes[2] = {kGran, kGran};
  borrower = CudaVmmMultiBankBuffer::TryCreateWithApi(api, /*device_id=*/0, two_bank_slot_bytes, /*num_banks=*/2,
                                                      /*max_slots=*/3, /*min_slots=*/0, account,
                                                      /*manage_cuda_device=*/false, /*initial_slots=*/0);
  ASSERT_NE(borrower, nullptr);
  state.creates_left = 1;
  donors = tail;
  EXPECT_EQ(borrower->GrowToSlotsAliased(3, donors), 1);
  EXPECT_TRUE(donors.empty());
  EXPECT_EQ(borrower->ForeignHandles(), std::vector<CUmemGenericAllocationHandle>{tail.back()});
  borrower.reset();
  EXPECT_EQ(state.Live(), 4);
  donor.reset();
  EXPECT_TRUE(state.mapped.empty());
  for (const auto& [handle, count] : state.releases) EXPECT_EQ(count, 1) << "handle " << handle;
  EXPECT_EQ(physical->GetStats().committed, 0u);
  FakeVmmState::Current() = nullptr;
}

namespace {
std::function<std::string(const char*)> KvConfigGetter(std::map<std::string, std::string> values) {
  return [values = std::move(values)](const char* key) {
    const auto it = values.find(key);
    return it == values.end() ? std::string() : it->second;
  };
}
}  // namespace

TEST(KvBlockStoreConfigTest, ParsesBothSettings) {
  KvBlockStoreConfig cfg;
  std::string err;
  ASSERT_TRUE(ParseKvBlockStoreConfig(KvConfigGetter({{kKvStreamHostPinnedBytesKey, "18446744073709551615"},
                                                      {kKvStreamHotCacheTokensKey, "2147483647"}}),
                                      cfg, err, /*env_hot_cache_tokens=*/""))
      << err;
  EXPECT_EQ(cfg.host_pinned_bytes, UINT64_MAX);
  EXPECT_EQ(cfg.hot_cache_tokens, 2147483647);

  ASSERT_TRUE(ParseKvBlockStoreConfig(KvConfigGetter({}), cfg, err, ""));
  EXPECT_EQ(cfg.host_pinned_bytes, 0u);
  EXPECT_EQ(cfg.hot_cache_tokens, 0);
}

TEST(KvBlockStoreConfigTest, RejectsMalformedAndOverflowingIntegers) {
  for (const char* bad : {"-1", "1e3", " 12", "12 ", "0x10", "18446744073709551616"}) {
    SCOPED_TRACE(bad);
    KvBlockStoreConfig cfg;
    std::string err;
    EXPECT_FALSE(ParseKvBlockStoreConfig(KvConfigGetter({{kKvStreamHostPinnedBytesKey, bad}}), cfg, err, ""));
    EXPECT_NE(err.find(kKvStreamHostPinnedBytesKey), std::string::npos) << err;
    err.clear();
    EXPECT_FALSE(ParseKvBlockStoreConfig(KvConfigGetter({{kKvStreamHotCacheTokensKey, bad}}), cfg, err, ""));
    EXPECT_NE(err.find(kKvStreamHotCacheTokensKey), std::string::npos) << err;
  }
}

TEST(KvBlockStoreConfigTest, HotCacheTokensMustFitInInt) {
  KvBlockStoreConfig cfg;
  std::string err;
  EXPECT_FALSE(ParseKvBlockStoreConfig(KvConfigGetter({{kKvStreamHotCacheTokensKey, "2147483648"}}), cfg, err, ""));
  EXPECT_NE(err.find("out of range"), std::string::npos) << err;
  err.clear();
  EXPECT_FALSE(ParseKvBlockStoreConfig(KvConfigGetter({}), cfg, err, "2147483648"));
  EXPECT_NE(err.find(kKvStreamHotCacheTokensEnv), std::string::npos) << err;
}

TEST(KvBlockStoreConfigTest, SessionConfigTakesPrecedenceOverEnvironment) {
  KvBlockStoreConfig cfg;
  std::string err;
  ASSERT_TRUE(ParseKvBlockStoreConfig(KvConfigGetter({{kKvStreamHotCacheTokensKey, "64"}}), cfg, err, "128")) << err;
  EXPECT_EQ(cfg.hot_cache_tokens, 64);
  // A valid session value wins even when the environment value is malformed.
  ASSERT_TRUE(ParseKvBlockStoreConfig(KvConfigGetter({{kKvStreamHotCacheTokensKey, "32"}}), cfg, err, "bad")) << err;
  EXPECT_EQ(cfg.hot_cache_tokens, 32);
  ASSERT_TRUE(ParseKvBlockStoreConfig(KvConfigGetter({}), cfg, err, "128")) << err;
  EXPECT_EQ(cfg.hot_cache_tokens, 128);
}

// Whichever of Configure / ConfigureHostPinnedBytes runs first sets the pinned bytes forwarded to QMoE.
TEST(KvBlockStoreTest, ForwardsPinnedBytesOnceInEitherOrder) {
  {
    auto qmoe = std::make_shared<QMoESessionController>(/*device_id=*/0);
    KvBlockStore store(/*device_id=*/0, qmoe);
    store.Configure(KvBlockStoreConfig{/*hot_cache_tokens=*/16, /*host_pinned_bytes=*/1024});
    store.ConfigureHostPinnedBytes(2048);
    EXPECT_TRUE(store.IsConfigured());
    EXPECT_EQ(store.Config().hot_cache_tokens, 16);
    EXPECT_EQ(store.Config().host_pinned_bytes, 1024u);
    EXPECT_EQ(qmoe->StreamedHostKvBytes(), 1024u);
  }
  {
    auto qmoe = std::make_shared<QMoESessionController>(/*device_id=*/0);
    KvBlockStore store(/*device_id=*/0, qmoe);
    store.ConfigureHostPinnedBytes(2048);
    EXPECT_FALSE(store.IsConfigured());
    EXPECT_EQ(qmoe->StreamedHostKvBytes(), 2048u);
    store.Configure(KvBlockStoreConfig{/*hot_cache_tokens=*/16, /*host_pinned_bytes=*/1024});
    store.Configure(KvBlockStoreConfig{/*hot_cache_tokens=*/32, /*host_pinned_bytes=*/4096});
    EXPECT_TRUE(store.IsConfigured());
    EXPECT_EQ(store.Config().hot_cache_tokens, 16);
    EXPECT_EQ(store.Config().host_pinned_bytes, 2048u);
    EXPECT_EQ(qmoe->StreamedHostKvBytes(), 2048u);
  }
}

}  // namespace test
}  // namespace cuda
}  // namespace onnxruntime
