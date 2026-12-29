// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifdef USE_CUDA

#include <gtest/gtest.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/common/inlined_containers.h"  // InlinedVector
#include "core/framework/allocator.h"        // OrtMemoryInfo, IAllocator, AllocatorStats, onnxruntime::CUDA
#include "core/framework/execution_provider.h"
#include "core/framework/stream_handles.h"  // onnxruntime::Stream (interface)
#include "core/providers/cuda/cuda_provider_options.h"
#include "core/providers/cuda/cuda_provider_factory.h"
#include "core/providers/cuda/cuda_provider_factory_creator.h"
#include "core/framework/TensorSeq.h"
#include "core/graph/onnx_protobuf.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/asserts.h"
#include "test/util/include/inference_session_wrapper.h"
#include "test/util/include/test_environment.h"

namespace onnxruntime {
namespace test {

// --------- Helpers ---------

// cuda errors are sticky and may affect subsequent API calls.
// we want to clear the error if when supported check fails.
void ClearCudaError() {
  ORT_IGNORE_RETURN_VALUE(::cudaGetLastError());
}

static bool IsCudaMemPoolSupported() {
  int ort_cuda_rt_version = 0;
  cudaError_t cuda_status = cudaRuntimeGetVersion(&ort_cuda_rt_version);
  if (cuda_status != cudaSuccess) {
    ClearCudaError();
    return false;
  }

  if (ort_cuda_rt_version < 11020) {
    return false;
  }

  int ort_cuda_driver_version = 0;
  cuda_status = cudaDriverGetVersion(&ort_cuda_driver_version);
  if (cuda_status != cudaSuccess) {
    ClearCudaError();
    return false;
  }

  if (ort_cuda_driver_version < 11020) {
    return false;
  }

  // Check if the driver version supports the runtime version
  if (ort_cuda_rt_version >= 12000 && ort_cuda_driver_version < 12000) {
    return false;
  }

  if (ort_cuda_rt_version >= 13000 && ort_cuda_driver_version < 13000) {
    return false;
  }

  // Creating a cuda mempool in some pipelines fails with
  // CUDA failure 801: operation not supported ; GPU=0 ; hostname=af14bbb1c000000 ;
  // Even though CUDA version may be 12.8 possibly due to the driver.
  cudaMemPoolProps props{};
  // Pinned is not the same as pinned allocator, cudaMemLocationTypeDevice actually does not exist
  // even though is present in some internet docs.
  props.allocType = cudaMemAllocationTypePinned;
  props.handleTypes = cudaMemHandleTypeNone;        // local to process
  props.location.type = cudaMemLocationTypeDevice;  // Device memory
  props.location.id = 0;                            // test device 0
  cudaMemPool_t pool;
  auto cuda_error = cudaMemPoolCreate(&pool, &props);
  if (cuda_error != cudaSuccess) {
    ClearCudaError();
    return false;
  }
  ORT_IGNORE_RETURN_VALUE(cudaMemPoolDestroy(pool));

  return true;
}

static ::cudaStream_t NewCudaStream() {
  ::cudaStream_t s{};
  const cudaError_t st = ::cudaStreamCreate(&s);
  EXPECT_EQ(st, cudaSuccess);
  return s;
}

static void DestroyCudaStream(::cudaStream_t s) {
  if (s) {
    EXPECT_EQ(cudaSuccess, ::cudaStreamDestroy(s));
  }
}

static void TouchDevice(void* p, size_t bytes, ::cudaStream_t s, unsigned char value = 0xAB) {
  ASSERT_NE(p, nullptr);
  ASSERT_EQ(::cudaSuccess, ::cudaMemsetAsync(p, static_cast<int>(value), bytes, s));
}

// Keeps the stream busy, so that work queued on it afterwards is still pending when the caller continues.
static void DelayStream(::cudaStream_t s) {
  ASSERT_EQ(::cudaSuccess, ::cudaLaunchHostFunc(
                               s, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }, nullptr));
}

// --------- Test parameters ---------

struct MPArenaParams {
  uint64_t release_threshold = 1ull << 20;  // 1 MB (recommended in allocator docs)
  size_t bytes_to_keep = 4ull << 20;        // 4 MB (small trim target for tests)
};

OrtArenaCfg CreateArenaCfgFromParams(const MPArenaParams& params) {
  OrtArenaCfg cfg;
  cfg.initial_chunk_size_bytes = 0;  // Make BFCArena for CUDAPinned not to allocate anything here
  cfg.use_cuda_mempool = 1;          // Key switch
  cfg.cuda_mempool_release_threshold = params.release_threshold;
  cfg.cuda_mempool_bytes_to_keep_on_shrink = params.bytes_to_keep;
  return cfg;
}

std::unique_ptr<IExecutionProvider> CreateCudaExecutionProvider(OrtArenaCfg& arena_cfg,
                                                                bool use_ep_level_unified_stream = false,
                                                                ::cudaStream_t user_compute_stream = nullptr) {
  OrtCUDAProviderOptionsV2 cuda_options;
  cuda_options.device_id = 0;  // single-device tests
  cuda_options.default_memory_arena_cfg = &arena_cfg;
  cuda_options.do_copy_in_default_stream = true;
  cuda_options.use_tf32 = false;
  cuda_options.use_ep_level_unified_stream = use_ep_level_unified_stream;
  cuda_options.has_user_compute_stream = user_compute_stream != nullptr;
  cuda_options.user_compute_stream = user_compute_stream;
  if (auto factory = CudaProviderFactoryCreator::Create(&cuda_options))
    return factory->CreateProvider();
  return nullptr;
}

AllocatorPtr GetCudaMempoolArena(IExecutionProvider& cuda_ep) {
  auto allocators = cuda_ep.CreatePreferredAllocators();
  EXPECT_EQ(allocators.size(), 2u);
  const auto& mem_info = allocators[0]->Info();
  EXPECT_EQ("CUDAMemPoolArena", mem_info.name);
  return allocators[0];
}

// --------- Minimal test Stream adapter ---------
//
// Adapts a cudaStream_t to ORT's Stream interface.
// If your Stream interface has additional pure virtuals on the work branch,
// add trivial overrides here (returning defaults / no-ops) so tests compile.
class TestCudaStream final : public onnxruntime::Stream {
 public:
  TestCudaStream(::cudaStream_t s, const OrtDevice& device) : Stream(s, device) {}

  ~TestCudaStream() {
    DestroyCudaStream(static_cast<::cudaStream_t>(GetHandle()));
  }

  void* GetHandle() const {
    // ORT expects GetHandle() to return the native handle (cast to void*).
    return Stream::GetHandle();
  }
};

// --------- Test fixture ---------

class CudaMempoolArenaTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!IsCudaMemPoolSupported()) {
      GTEST_SKIP() << "CUDA memory pools not supported on this device/driver.";
    }

    const auto& logger = onnxruntime::logging::LoggingManager::DefaultLogger();
    orig_severity_ = logger.GetSeverity();
    orig_verbosity_ = logger.VLOGMaxLevel();
    logging::LoggingManager::SetDefaultLoggerSeverity(logging::Severity::kVERBOSE);
    logging::LoggingManager::SetDefaultLoggerVerbosity(0);
    cuda_ep_ = CreateCudaExecutionProvider(arena_cfg_);
    cuda_ep_->SetLogger(&logger);
    arena_ = GetCudaMempoolArena(*cuda_ep_);
    mem_info_ = arena_->Info();
  }

  void TearDown() override {
    arena_.reset();
    cuda_ep_.reset();
    ::cudaDeviceSynchronize();
    logging::LoggingManager::SetDefaultLoggerSeverity(orig_severity_);
    logging::LoggingManager::SetDefaultLoggerVerbosity(orig_verbosity_);
  }

  logging::Severity orig_severity_;
  int orig_verbosity_;
  OrtArenaCfg arena_cfg_ = CreateArenaCfgFromParams(MPArenaParams());
  std::unique_ptr<IExecutionProvider> cuda_ep_;
  AllocatorPtr arena_;
  OrtMemoryInfo mem_info_;
};

// --------- Tests ---------

TEST_F(CudaMempoolArenaTest, AllocAndFree_OnDefaultStream) {
  const size_t kBytes = 1 << 20;  // 1 MB
  void* p = arena_->Alloc(kBytes);
  ASSERT_NE(p, nullptr);

  // default (legacy) stream 0
  ASSERT_EQ(::cudaSuccess, ::cudaMemsetAsync(p, 0xCD, kBytes, /*stream=*/0));

  onnxruntime::AllocatorStats stats_during{};
  arena_->GetStats(&stats_during);
  EXPECT_GE(stats_during.num_allocs, 1u);
  EXPECT_GE(stats_during.bytes_in_use, static_cast<int64_t>(kBytes));
  // Mempool has no internal padding, so requested == in_use.
  EXPECT_EQ(stats_during.bytes_requested_in_use, stats_during.bytes_in_use);

  arena_->Free(p);

  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());

  onnxruntime::AllocatorStats stats_after{};
  arena_->GetStats(&stats_after);
  EXPECT_EQ(stats_after.bytes_requested_in_use, 0);
  EXPECT_EQ(stats_after.bytes_in_use, 0);
}

TEST_F(CudaMempoolArenaTest, AllocOnTwoStreams_OrderedFree) {
  const size_t kBytes = 2 << 20;  // 2 MB

  ::cudaStream_t s0 = NewCudaStream();
  ::cudaStream_t s1 = NewCudaStream();
  {
    TestCudaStream ort_s0(s0, mem_info_.device);
    TestCudaStream ort_s1(s1, mem_info_.device);

    void* p0 = arena_->AllocOnStream(kBytes, &ort_s0);
    void* p1 = arena_->AllocOnStream(kBytes, &ort_s1);
    ASSERT_NE(p0, nullptr);
    ASSERT_NE(p1, nullptr);

    TouchDevice(p0, kBytes, s0, 0x11);
    TouchDevice(p1, kBytes, s1, 0x22);

    // Enqueue ordered frees (no sync needed here).
    arena_->Free(p0);
    arena_->Free(p1);

    // Ensure queued frees completed on each stream.
    ASSERT_EQ(::cudaSuccess, ::cudaStreamSynchronize(s0));
    ASSERT_EQ(::cudaSuccess, ::cudaStreamSynchronize(s1));

    // Destroy streams here
  }

  ASSERT_EQ(::cudaSuccess, ::cudaGetLastError());
}

// Concurrent runs, and the parent and subgraphs of one run, can share a native stream through separate
// Stream objects. Cleaning up after one of them must not detach the memory of the others from the stream.
TEST_F(CudaMempoolArenaTest, ReleaseStreamBuffers_KeepsFreeOrderOnSharedStream) {
  const size_t kBytes = 4 << 20;
  // Non-blocking, like the streams the CUDA EP creates.
  ::cudaStream_t s{};
  ASSERT_EQ(::cudaSuccess, ::cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  TestCudaStream active_run(s, mem_info_.device);
  onnxruntime::Stream finished_run(s, mem_info_.device);

  void* copy = arena_->Alloc(kBytes);
  void* p = arena_->AllocOnStream(kBytes, &active_run);
  TouchDevice(p, kBytes, s, 0x5A);
  IArena::SafeArenaCast(arena_.get())->ReleaseStreamBuffers(&finished_run);

  DelayStream(s);
  ASSERT_EQ(::cudaSuccess, ::cudaMemcpyAsync(copy, p, kBytes, cudaMemcpyDeviceToDevice, s));
  arena_->Free(p);

  // If the free did not wait for the copy, this reuses the memory and overwrites it first.
  void* other = arena_->Alloc(kBytes);
  TouchDevice(other, kBytes, /*stream=*/0, 0xEE);
  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());

  std::vector<unsigned char> host(kBytes);
  ASSERT_EQ(::cudaSuccess, ::cudaMemcpy(host.data(), copy, kBytes, cudaMemcpyDeviceToHost));
  EXPECT_EQ(std::count(host.begin(), host.end(), 0x5A), static_cast<std::ptrdiff_t>(kBytes));

  arena_->Free(other);
  arena_->Free(copy);
}

#if !defined(USE_CUDA_MINIMAL)
// Y = A + B, S = [A, B]
static std::string TensorAndSequenceModelBytes() {
  ONNX_NAMESPACE::ModelProto model;
  model.set_ir_version(ONNX_NAMESPACE::IR_VERSION);
  auto* opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(17);
  auto* graph = model.mutable_graph();
  graph->set_name("tensor_and_sequence");
  auto set_float_tensor = [](ONNX_NAMESPACE::TypeProto* type) {
    type->mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  };
  for (const char* name : {"A", "B"}) {
    auto* input = graph->add_input();
    input->set_name(name);
    set_float_tensor(input->mutable_type());
  }
  auto* tensor_output = graph->add_output();
  tensor_output->set_name("Y");
  set_float_tensor(tensor_output->mutable_type());
  auto* sequence_output = graph->add_output();
  sequence_output->set_name("S");
  set_float_tensor(sequence_output->mutable_type()->mutable_sequence_type()->mutable_elem_type());
  for (const auto& [op_type, output] : {std::pair{"Add", "Y"}, std::pair{"SequenceConstruct", "S"}}) {
    auto* node = graph->add_node();
    node->set_name(op_type);
    node->set_op_type(op_type);
    node->add_input("A");
    node->add_input("B");
    node->add_output(output);
  }
  return model.SerializeAsString();
}

// Loads TensorAndSequenceModelBytes() into `session` and runs it with both outputs on the device.
static void RunWithDeviceOutputs(InferenceSession& session, std::unique_ptr<IExecutionProvider> cuda_ep,
                                 const OrtDevice& device, const std::vector<float>& a, const std::vector<float>& b,
                                 std::vector<OrtValue>& outputs) {
  const std::string model_bytes = TensorAndSequenceModelBytes();
  ASSERT_STATUS_OK(session.RegisterExecutionProvider(std::move(cuda_ep)));
  ASSERT_STATUS_OK(session.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(session.Initialize());

  std::unique_ptr<IOBinding> binding;
  ASSERT_STATUS_OK(session.NewIOBinding(&binding));
  const std::vector<int64_t> dims{static_cast<int64_t>(a.size())};
  OrtValue a_value;
  OrtValue b_value;
  CreateMLValue<float>(CPUAllocator::DefaultInstance(), dims, a, &a_value);
  CreateMLValue<float>(CPUAllocator::DefaultInstance(), dims, b, &b_value);
  ASSERT_STATUS_OK(binding->BindInput("A", a_value));
  ASSERT_STATUS_OK(binding->BindInput("B", b_value));
  ASSERT_STATUS_OK(binding->BindOutput("Y", device));
  ASSERT_STATUS_OK(binding->BindOutput("S", device));
  ASSERT_STATUS_OK(session.Run(RunOptions{}, *binding));
  outputs = binding->GetOutputs();
  ASSERT_EQ(outputs.size(), 2u);
}

// Device outputs, a tensor and a sequence, are released after the session and its streams are gone, both
// for streams owned by the runs and for one owned by the EP.
TEST_F(CudaMempoolArenaTest, DeviceOutputsOutliveSession) {
  const std::vector<float> a{1.f, 2.f, 3.f};
  const std::vector<float> b{10.f, 20.f, 30.f};
  auto read = [this](const Tensor& tensor) {
    EXPECT_EQ(tensor.Location().device, mem_info_.device);
    EXPECT_EQ(tensor.Location().name, mem_info_.name);
    std::vector<float> values(static_cast<size_t>(tensor.Shape().Size()));
    EXPECT_EQ(::cudaSuccess, ::cudaMemcpy(values.data(), tensor.DataRaw(), tensor.SizeInBytes(),
                                          cudaMemcpyDeviceToHost));
    return values;
  };

  for (bool unified_stream : {false, true}) {
    SCOPED_TRACE(unified_stream ? "EP level unified stream" : "stream per run");
    std::vector<OrtValue> outputs;
    {
      InferenceSession session(SessionOptions{}, GetEnvironment());
      ASSERT_NO_FATAL_FAILURE(RunWithDeviceOutputs(session, CreateCudaExecutionProvider(arena_cfg_, unified_stream),
                                                   mem_info_.device, a, b, outputs));
    }

    EXPECT_EQ(read(outputs[0].Get<Tensor>()), (std::vector<float>{11.f, 22.f, 33.f}));
    const auto& sequence = outputs[1].Get<TensorSeq>();
    ASSERT_EQ(sequence.Size(), 2u);
    EXPECT_EQ(read(sequence.Get(0)), a);
    EXPECT_EQ(read(sequence.Get(1)), b);

    outputs.clear();
    EXPECT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());
    EXPECT_EQ(::cudaSuccess, ::cudaGetLastError());
  }
}

// The user can queue work that reads an output on their own stream and release the output right away.
TEST_F(CudaMempoolArenaTest, OutputReleaseIsOrderedOnUserStream) {
  const size_t kCount = 1 << 20;
  const size_t kBytes = kCount * sizeof(float);
  ::cudaStream_t s{};
  ASSERT_EQ(::cudaSuccess, ::cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto destroy_stream = gsl::finally([s] { DestroyCudaStream(s); });
  void* copy = arena_->Alloc(kBytes);
  auto free_copy = gsl::finally([&] { arena_->Free(copy); });

  // The arena logs through the session's logger, so the session has to stay alive while the arena is used.
  InferenceSessionWrapper session(SessionOptions{}, GetEnvironment());
  std::vector<OrtValue> outputs;
  ASSERT_NO_FATAL_FAILURE(RunWithDeviceOutputs(
      session, CreateCudaExecutionProvider(arena_cfg_, /*use_ep_level_unified_stream*/ false, s), mem_info_.device,
      std::vector<float>(kCount, 1.f), std::vector<float>(kCount, 2.f), outputs));
  AllocatorPtr session_arena = session.GetSessionState().GetAllocator(mem_info_.device);
  ASSERT_NE(session_arena, nullptr);

  DelayStream(s);
  ASSERT_EQ(::cudaSuccess, ::cudaMemcpyAsync(copy, outputs[0].Get<Tensor>().DataRaw(), kBytes,
                                             cudaMemcpyDeviceToDevice, s));
  outputs.clear();

  // If the free did not wait for the copy, one of these reuses the memory and overwrites it first. There are
  // more of them than the run made allocations, since they can also reuse its input copies.
  InlinedVector<void*> others;
  for (int i = 0; i < 8; ++i) {
    others.push_back(session_arena->Alloc(kBytes));
    TouchDevice(others.back(), kBytes, /*stream=*/0, 0xEE);
  }
  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());

  std::vector<float> host(kCount);
  ASSERT_EQ(::cudaSuccess, ::cudaMemcpy(host.data(), copy, kBytes, cudaMemcpyDeviceToHost));
  EXPECT_EQ(std::count(host.begin(), host.end(), 3.f), static_cast<std::ptrdiff_t>(kCount));

  for (void* other : others) {
    session_arena->Free(other);
  }
}
#endif  // !defined(USE_CUDA_MINIMAL)

TEST_F(CudaMempoolArenaTest, Shrink_TrimsPool_And_AllowsFurtherUse) {
  const size_t kBytes = 2 << 20;

  InlinedVector<void*> ptrs;
  for (size_t i = 0; i < ptrs.capacity(); ++i) {
    void* p = arena_->Alloc(kBytes);
    ASSERT_NE(p, nullptr);
    ASSERT_EQ(::cudaSuccess, ::cudaMemsetAsync(p, 0xEF, kBytes, /*stream=*/0));
    ptrs.push_back(p);
  }
  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());

  for (void* p : ptrs) {
    arena_->Free(p);
  }
  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());

  // Trim and sanity-check future allocations still work.
  auto* arena_cast = IArena::SafeArenaCast(arena_.get());
  ASSERT_STATUS_OK(arena_cast->Shrink());

  void* p_check = arena_->Alloc(kBytes);
  ASSERT_NE(p_check, nullptr);
  arena_->Free(p_check);
  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());
}

TEST_F(CudaMempoolArenaTest, Reserve_DelegatesToAlloc) {
  const size_t kBytes = 512 * 1024;
  void* p = arena_->Reserve(kBytes);
  ASSERT_NE(p, nullptr);
  arena_->Free(p);
  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());
}

// Validates allocator dtor guarantees completion of queued frees even when
// streams are destroyed prior to allocator destruction.
TEST_F(CudaMempoolArenaTest, Destructor_CompletesQueuedFrees_EvenIfStreamDestroyed) {
  const size_t kBytes = 1 << 20;
  ::cudaStream_t s = NewCudaStream();

  {
    auto cuda_prov = CreateCudaExecutionProvider(arena_cfg_);
    cuda_prov->SetLogger(&onnxruntime::logging::LoggingManager::DefaultLogger());
    auto alloc = GetCudaMempoolArena(*cuda_ep_);
    {
      TestCudaStream ort_s(s, mem_info_.device);

      InlinedVector<void*> ptrs;
      for (size_t i = 0; i < ptrs.capacity(); ++i) {
        void* p = alloc->AllocOnStream(kBytes, &ort_s);
        ASSERT_NE(p, nullptr);
        TouchDevice(p, kBytes, s);
        ptrs.push_back(p);
      }

      for (void* p : ptrs) {
        alloc->Free(p);
      }

      // Destroy the stream *before* the frees have a chance to run.
    }

    // arena goes out of scope here; its destructor must:
    //   - sync known streams (best-effort),
    //   - device-wide synchronize as a safety net,
    //   - then trim and destroy the pool.
  }

  ASSERT_EQ(::cudaSuccess, ::cudaGetLastError());
  ASSERT_EQ(::cudaSuccess, ::cudaDeviceSynchronize());
}

}  // namespace test
}  // namespace onnxruntime

#endif  // USE_CUDA
