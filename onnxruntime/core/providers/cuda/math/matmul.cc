// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cuda/math/matmul.h"

#include <string>
#include <type_traits>

#include "core/platform/env_var_utils.h"
#include "core/providers/cuda/shared_inc/fpgeneric.h"
#include "core/providers/cuda/cuda_allocator.h"
#include "core/providers/cuda/math/matmul_small_n_gemv.h"
#include "core/providers/cuda/math/tinygemm2.h"
#include "core/session/onnxruntime_session_options_config_keys.h"
#ifndef BUILD_CUDA_EP_AS_PLUGIN
#include "core/providers/cuda/tunable/math/matmul.h"
#endif

namespace onnxruntime {
namespace cuda {

GemmDispatchPolicy GetGemmDispatchPolicy(const OpKernelInfo& info) {
  return ResolveGemmDispatchPolicy(
      ParseEnvironmentVariable<std::string>(kSmallNGemvEnvVar),
      info.GetConfigOptions().GetConfigEntry(kOrtSessionOptionsCudaEnableGemmAutoTune),
      ParseEnvironmentVariable<std::string>(kGemmAutoTuneEnvVar));
}

bool GetGemmGraphReplayTuning(const OpKernelInfo& info) {
  const bool enabled = ParseGemmOnOffOption(ParseEnvironmentVariable<std::string>(kGemmGraphReplayTuneEnvVar),
                                            kGemmGraphReplayTuneEnvVar)
                           .value_or(true);
#ifdef BUILD_CUDA_EP_AS_PLUGIN
  return enabled && detail::GetCudaKernelAdapterRuntimeConfigForProvider(info.GetExecutionProvider())->enable_cuda_graph;
#else
  return enabled && static_cast<const CUDAExecutionProvider*>(info.GetExecutionProvider())->IsGraphCaptureEnabled();
#endif
}

bool GetSmallMClusterGemvEnabled(const OpKernelInfo& info) {
  std::optional<bool> enabled =
      ParseGemmOnOffOption(info.GetConfigOptions().GetConfigEntry(kSmallMClusterGemvConfig), kSmallMClusterGemvConfig);
  if (!enabled.has_value()) {
    enabled = ParseGemmOnOffOption(ParseEnvironmentVariable<std::string>(kSmallMClusterGemvEnvVar),
                                   kSmallMClusterGemvEnvVar);
  }
  return enabled.value_or(false);
}

#define REGISTER_KERNEL_TYPED(T)                                  \
  ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_EX(                        \
      MatMul,                                                     \
      kOnnxDomain,                                                \
      1, 8,                                                       \
      T,                                                          \
      kCudaExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      MatMul<T>);                                                 \
  ONNX_OPERATOR_VERSIONED_TYPED_KERNEL_EX(                        \
      MatMul,                                                     \
      kOnnxDomain,                                                \
      9, 12,                                                      \
      T,                                                          \
      kCudaExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      MatMul<T>);                                                 \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                  \
      MatMul,                                                     \
      kOnnxDomain,                                                \
      13,                                                         \
      T,                                                          \
      kCudaExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      MatMul<T>);

REGISTER_KERNEL_TYPED(float)
REGISTER_KERNEL_TYPED(double)
REGISTER_KERNEL_TYPED(MLFloat16)
REGISTER_KERNEL_TYPED(BFloat16)

// Returns true if both operands have the same batch dimensions, ignoring leading 1s.
// Comparing only the number of matrices is not enough: [1,n] and [n,1] both hold n matrices but broadcast to n*n.
static bool HasSameBatchDims(const TensorShape& left_shape, const TensorShape& right_shape,
                             bool trans_batch_a, bool trans_batch_b) {
  // With trans_batch the leading dim is a matrix dim and the batch dims are [1, rank - 1), otherwise [0, rank - 2).
  size_t left_begin = trans_batch_a ? 1 : 0;
  size_t right_begin = trans_batch_b ? 1 : 0;
  const size_t left_end = left_shape.NumDimensions() - 2 + left_begin;
  const size_t right_end = right_shape.NumDimensions() - 2 + right_begin;
  while (left_begin < left_end && left_shape[left_begin] == 1) ++left_begin;
  while (right_begin < right_end && right_shape[right_begin] == 1) ++right_begin;
  if (left_end - left_begin != right_end - right_begin) {
    return false;
  }
  for (; left_begin < left_end; ++left_begin, ++right_begin) {
    if (left_shape[left_begin] != right_shape[right_begin]) {
      return false;
    }
  }
  return true;
}

// StridedBatchedGemm can be used for the following GEMM computation
// C[pnm] = A[pnk]*B[km] or C[pnm] = A[pnk]*B[pkm]
static bool CanUseStridedBatchedGemm(const TensorShape& left_shape, const TensorShape& right_shape,
                                     bool transa, bool transb, bool trans_batch_a, bool trans_batch_b,
                                     int64_t& stride_A, int64_t& stride_B, int64_t& stride_C, int64_t& batch_count) {
  size_t left_num_dims = left_shape.NumDimensions();
  size_t right_num_dims = right_shape.NumDimensions();

  if (!(left_num_dims >= 3 && right_num_dims >= 2)) {
    return false;
  }

  size_t left_leading_axis = trans_batch_a ? 0 : left_num_dims - 2;
  size_t right_leading_axis = trans_batch_b ? 0 : right_num_dims - 2;
  int64_t left_p = left_shape.SizeToDimension(left_num_dims - 2);
  if (trans_batch_a) {
    left_p = left_p * left_shape[left_num_dims - 2] / left_shape[0];
  }
  int64_t left_k = transa ? left_shape[left_leading_axis] : left_shape[left_num_dims - 1];

  if (right_num_dims >= 3) {
    int64_t right_p = right_shape.SizeToDimension(right_num_dims - 2);
    if (trans_batch_b) {
      right_p = right_p * right_shape[right_num_dims - 2] / right_shape[0];
    }
    if (left_p != right_p || !HasSameBatchDims(left_shape, right_shape, trans_batch_a, trans_batch_b)) {
      return false;
    }
  }

  int64_t right_k = transb ? right_shape[right_num_dims - 1] : right_shape[right_leading_axis];
  if (left_k != right_k) {
    return false;
  }

  int64_t n = transa ? left_shape[left_num_dims - 1] : left_shape[left_leading_axis];
  int64_t m = transb ? right_shape[right_leading_axis] : right_shape[right_num_dims - 1];
  stride_A = n * left_k / (trans_batch_a ? left_shape[0] : 1);
  stride_B = right_num_dims == 2 ? 0 : right_k * m / (trans_batch_b ? right_shape[0] : 1);
  stride_C = n * m;
  batch_count = left_p;
  return true;
}

template <typename T>
Status MatMul<T>::ComputeInternal(OpKernelContext* ctx) const {
  const Tensor* left_X = ctx->Input<Tensor>(0);
  const Tensor* right_X = ctx->Input<Tensor>(1);

  // Ignore the transpose flag if rank of input being 1.
  // Be noted: numpy.transpose on vector does not change anything.
  bool trans_a = trans_A_;
  bool trans_b = trans_B_;
  if (left_X->Shape().NumDimensions() == 1) {
    trans_a = false;
  }
  if (right_X->Shape().NumDimensions() == 1) {
    trans_b = false;
  }

  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(
      helper.Compute(left_X->Shape(), right_X->Shape(), trans_a, trans_b, trans_batch_a_, trans_batch_b_, false));

  Tensor* Y = ctx->Output(0, helper.OutputShape());
  // Bail out early if the output is going to be empty
  const auto output_size = Y->Shape().Size();
  if (output_size == 0) return Status::OK();

  if (helper.K() == 0) {
    // When we have (M, 0, N) then the inputs are empty, but the output should
    // be filled out with zeros.
    using CudaT = typename ToCudaType<T>::MappedType;
    Fill<CudaT>(Stream(ctx), reinterpret_cast<CudaT*>(Y->MutableData<T>()), CudaT(0.f), narrow<int64_t>(output_size));
    return Status::OK();
  }

#ifndef BUILD_CUDA_EP_AS_PLUGIN
  if (GetTuningContext()->IsTunableOpEnabled()) {
    return tunable::TunableMatMul<T>(alpha_, trans_a, trans_b, trans_batch_a_, trans_batch_b_, helper, this, ctx);
  }
#endif

  return ComputeDefault(ctx, helper);
}

template <typename T>
Status FuncMatMul(
    const CudaKernel* cuda_kernel,
    OpKernelContext* ctx,
    const Tensor* A,
    const Tensor* B,
    float alpha,
    bool trans_A,
    bool trans_B,
    bool trans_batch_A,
    bool trans_batch_B,
    Tensor* Y) {
  typedef typename ToCudaType<T>::MappedType CudaT;

  // Ignore the transpose flag if rank of input being 1.
  // Be noted: numpy.transpose on vector does not change anything.
  if (A->Shape().NumDimensions() == 1) {
    trans_A = false;
  }
  if (B->Shape().NumDimensions() == 1) {
    trans_B = false;
  }

  const CudaT cuda_alpha = ToCudaType<T>::FromFloat(alpha);
  const CudaT cuda_zero = ToCudaType<T>::FromFloat(0.0f);

  cublasOperation_t cuda_trans_A = trans_A ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t cuda_trans_B = trans_B ? CUBLAS_OP_T : CUBLAS_OP_N;

  MatMulComputeHelper helper;
  ORT_RETURN_IF_ERROR(
      helper.Compute(A->Shape(), B->Shape(), trans_A, trans_B, trans_batch_A, trans_batch_B, false));
  const int lda = helper.Lda(trans_A);
  const int ldb = helper.Ldb(trans_B);
  const int ldc = helper.Ldc();
  int64_t stride_A, stride_B, stride_C, batch_count;
  auto& device_prop = cuda_kernel->GetDeviceProp();

  if (helper.OutputOffsets().size() == 1) {
    CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
        cuda_kernel->GetCublasHandle(ctx),
        cuda_trans_B,
        cuda_trans_A,
        static_cast<int>(helper.N()),
        static_cast<int>(helper.M()),
        static_cast<int>(helper.K()),
        &cuda_alpha,
        reinterpret_cast<const CudaT*>(B->Data<T>()),
        ldb,
        reinterpret_cast<const CudaT*>(A->Data<T>()),
        lda,
        &cuda_zero,
        reinterpret_cast<CudaT*>(Y->MutableData<T>()),
        ldc,
        device_prop,
        cuda_kernel->UseTF32()));
    return Status::OK();
  } else if (CanUseStridedBatchedGemm(A->Shape(), B->Shape(),
                                      trans_A, trans_B, trans_batch_B, trans_batch_B, stride_A, stride_B, stride_C, batch_count)) {
    CUBLAS_RETURN_IF_ERROR(cublasGemmStridedBatchedHelper(cuda_kernel->GetCublasHandle(ctx),
                                                          cuda_trans_B,
                                                          cuda_trans_A,
                                                          static_cast<int>(helper.N()),
                                                          static_cast<int>(helper.M()),
                                                          static_cast<int>(helper.K()),
                                                          &cuda_alpha,
                                                          reinterpret_cast<const CudaT*>(B->Data<T>()),
                                                          ldb,
                                                          stride_B,
                                                          reinterpret_cast<const CudaT*>(A->Data<T>()),
                                                          lda,
                                                          stride_A,
                                                          &cuda_zero,
                                                          reinterpret_cast<CudaT*>(Y->MutableData<T>()),
                                                          ldc,
                                                          stride_C,
                                                          static_cast<int>(batch_count),
                                                          device_prop,
                                                          cuda_kernel->UseTF32()));

    return Status::OK();
  }

  // Fill offsets when needed.
  helper.FillOffsets();
  CudaKernel::CudaAsyncBuffer<const CudaT*> A_arrays(cuda_kernel, helper.LeftOffsets().size());
  CudaKernel::CudaAsyncBuffer<const CudaT*> B_arrays(cuda_kernel, helper.RightOffsets().size());
  CudaKernel::CudaAsyncBuffer<CudaT*> Y_arrays(cuda_kernel, helper.OutputOffsets().size());
  MatMulComputeHelper::OffsetToArrays(reinterpret_cast<const CudaT*>(A->Data<T>()), helper.LeftOffsets(), A_arrays.CpuSpan());
  MatMulComputeHelper::OffsetToArrays(reinterpret_cast<const CudaT*>(B->Data<T>()), helper.RightOffsets(), B_arrays.CpuSpan());
  MatMulComputeHelper::OffsetToArrays(reinterpret_cast<CudaT*>(Y->MutableData<T>()), helper.OutputOffsets(), Y_arrays.CpuSpan());
  ORT_RETURN_IF_ERROR(A_arrays.CopyToGpu(cuda_kernel->GetComputeStream(ctx)));
  ORT_RETURN_IF_ERROR(B_arrays.CopyToGpu(cuda_kernel->GetComputeStream(ctx)));
  ORT_RETURN_IF_ERROR(Y_arrays.CopyToGpu(cuda_kernel->GetComputeStream(ctx)));

  // TF32 provides a huge performance gain for training and inference while preserving FP32 levels of accuracy.
  // It requires Ampere or newer GPU, and pointers of matrices shall be aligned (ideal alignment is 16-byte).
  // Assume that start memory of input/output tensor is aligned, we only check offsets of sub-matrix per batch here.
  bool use_tf32 = std::is_same<T, float>::value &&
                  cuda_kernel->UseTF32() &&
                  device_prop.major >= 8 &&
                  helper.IsBatchedGemmAligned();

  // note that onnxruntime OrtValue is row major, while cublas is column major,
  // so swap left/right operands
  CUBLAS_RETURN_IF_ERROR(cublasGemmBatchedHelper(
      cuda_kernel->GetCublasHandle(ctx),
      cuda_trans_B,
      cuda_trans_A,
      static_cast<int>(helper.N()),
      static_cast<int>(helper.M()),
      static_cast<int>(helper.K()),
      &cuda_alpha,
      B_arrays.GpuPtr(),
      ldb,
      A_arrays.GpuPtr(),
      lda,
      &cuda_zero,
      Y_arrays.GpuPtr(),
      ldc,
      static_cast<int>(helper.OutputOffsets().size()),
      device_prop,
      use_tf32));
  return Status::OK();
}

template Status FuncMatMul<float>(
    // Use OpKernel and do a pointer cast to unify functional calls with other eps.
    // TODO: remove CudaKernel and OpKernelContext.
    const CudaKernel* cuda_kernel,
    // Do NOT use ctx to access inputs and outputs.
    // Inputs and outputs are passed in as function arguments.
    OpKernelContext* ctx,
    const Tensor* A,
    const Tensor* B,
    float alpha,
    bool trans_A,
    bool trans_B,
    bool trans_batch_A,
    bool trans_batch_B,
    Tensor* Y);

template Status FuncMatMul<MLFloat16>(
    // Use OpKernel and do a pointer cast to unify functional calls with other eps.
    // TODO: remove CudaKernel and OpKernelContext.
    const CudaKernel* cuda_kernel,
    // Do NOT use ctx to access inputs and outputs.
    // Inputs and outputs are passed in as function arguments.
    OpKernelContext* ctx,
    const Tensor* A,
    const Tensor* B,
    float alpha,
    bool trans_A,
    bool trans_B,
    bool trans_batch_A,
    bool trans_batch_B,
    Tensor* Y);

template <typename T>
Status MatMul<T>::RunGemmKernel(OpKernelContext* ctx, GemmKernel kernel, const void* a, const void* b, void* c,
                                int m, int n, int k) const {
  using ElementT = std::conditional_t<std::is_same_v<T, MLFloat16>, half, nv_bfloat16>;
  if (kernel == GemmKernel::kTinyGemm2) {
    return LaunchTinyGemm2(Stream(ctx), static_cast<const ElementT*>(a), static_cast<const ElementT*>(b),
                           static_cast<ElementT*>(c), m, n, k, b_is_constant_);
  }
  ORT_RETURN_IF_NOT(kernel == GemmKernel::kSmallNGemv, "Unexpected GEMM kernel ", GemmKernelName(kernel));
  auto counter = GetScratchBuffer<unsigned int>(SmallNGemvCounterElements(n), GetComputeStream(ctx));
  auto workspace = GetScratchBuffer<float>(SmallNGemvWorkspaceElements(m, n, k), GetComputeStream(ctx));
  return LaunchSmallNGemv(Stream(ctx), static_cast<const ElementT*>(a), static_cast<const ElementT*>(b),
                          static_cast<ElementT*>(c), m, n, k, workspace.get(), counter.get());
}

template <typename T>
template <typename RunCublas>
Status MatMul<T>::SelectGemmKernel(OpKernelContext* ctx, const void* a, const void* b, void* c,
                                   int m, int n, int k, uint8_t candidates, const RunCublas& run_cublas,
                                   GemmKernel& selected) const {
  const cudaDeviceProp& device_prop = GetDeviceProp();
  GemmTuneKey key;
  key.device_uuid = GetDeviceUuid(device_prop);
  key.data_type = std::is_same_v<T, MLFloat16> ? GemmDataType::kFloat16 : GemmDataType::kBFloat16;
  key.m = m;
  key.n = n;
  key.k = k;
  key.small_n_vectorized = SmallNGemvUsesVectorizedKernel(n, k, a, b);
  key.candidates = candidates;
  key.tinygemm2_b_is_constant = (candidates & GemmKernelBit(GemmKernel::kTinyGemm2)) && b_is_constant_;
  key.cuda_graph_replay = graph_replay_tuning_;

  std::optional<GemmKernel> kernel = GemmAutoTuneCache::Instance().Lookup(key);
  if (!kernel.has_value()) {
    cudaStream_t stream = Stream(ctx);
    bool capturing = false;
    ORT_RETURN_IF_ERROR(IsCudaStreamCapturing(stream, capturing));
    // Timing needs a stream sync, so an untuned shape met during capture keeps the default kernel.
    if (!capturing) {
      GemmTuneL2State l2;
      l2.flush_bytes = GemmAutoTuneFlushBytes(device_prop);
      auto flush_buffer = GetScratchBuffer<void>(l2.flush_bytes, GetComputeStream(ctx));
      l2.flush_buffer = flush_buffer.get();
      l2.hot_buffer = a;
      l2.hot_bytes = static_cast<size_t>(m) * k * sizeof(T);
      using ElementT = std::conditional_t<std::is_same_v<T, MLFloat16>, half, nv_bfloat16>;
      std::vector<GemmTuneCandidate> tune_candidates;
      tune_candidates.push_back({GemmKernel::kCublas, run_cublas});
      IAllocatorUniquePtr<unsigned int> counter;
      IAllocatorUniquePtr<float> workspace;
      if (candidates & GemmKernelBit(GemmKernel::kSmallNGemv)) {
        counter = GetScratchBuffer<unsigned int>(SmallNGemvCounterElements(n), GetComputeStream(ctx));
        workspace = GetScratchBuffer<float>(SmallNGemvWorkspaceElements(m, n, k), GetComputeStream(ctx));
        tune_candidates.push_back({GemmKernel::kSmallNGemv, [&]() {
                                     return LaunchSmallNGemv(stream, static_cast<const ElementT*>(a),
                                                             static_cast<const ElementT*>(b),
                                                             static_cast<ElementT*>(c), m, n, k, workspace.get(),
                                                             counter.get());
                                   }});
      }
      if (candidates & GemmKernelBit(GemmKernel::kTinyGemm2)) {
        tune_candidates.push_back({GemmKernel::kTinyGemm2, [&]() {
                                     return LaunchTinyGemm2(stream, static_cast<const ElementT*>(a),
                                                            static_cast<const ElementT*>(b),
                                                            static_cast<ElementT*>(c), m, n, k, b_is_constant_);
                                   }});
      }
      GemmKernel tuned = GemmKernel::kCublas;
      ORT_RETURN_IF_ERROR(TuneGemmKernel(key, stream, tune_candidates, l2, tuned));
      kernel = tuned;
    }
  }
  selected = kernel.value_or(GemmKernel::kCublas);
  return Status::OK();
}

template <typename T>
Status MatMul<T>::ComputeDefault(OpKernelContext* ctx, MatMulComputeHelper& helper) const {
  typedef typename ToCudaType<T>::MappedType CudaT;

  const Tensor* left_X = ctx->Input<Tensor>(0);
  const Tensor* right_X = ctx->Input<Tensor>(1);

  // Ignore the transpose flag if rank of input being 1.
  // Be noted: numpy.transpose on vector does not change anything.
  bool transa = trans_A_;
  bool transb = trans_B_;
  if (left_X->Shape().NumDimensions() == 1) {
    transa = false;
  }
  if (right_X->Shape().NumDimensions() == 1) {
    transb = false;
  }

  Tensor* Y = ctx->Output(0, helper.OutputShape());

  const CudaT alpha = ToCudaType<T>::FromFloat(alpha_);
  const CudaT zero = ToCudaType<T>::FromFloat(0.0f);

  cublasOperation_t transA = transa ? CUBLAS_OP_T : CUBLAS_OP_N;
  cublasOperation_t transB = transb ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int lda = helper.Lda(transa);
  const int ldb = helper.Ldb(transb);
  const int ldc = helper.Ldc();
  int64_t stride_A, stride_B, stride_C, batch_count;
  auto& device_prop = GetDeviceProp();

  if (helper.OutputOffsets().size() == 1) {
    auto run_cublas = [&]() -> Status {
      CUBLAS_RETURN_IF_ERROR(cublasGemmHelper(
          GetCublasHandle(ctx),
          transB,
          transA,
          static_cast<int>(helper.N()),
          static_cast<int>(helper.M()),
          static_cast<int>(helper.K()),
          &alpha,
          reinterpret_cast<const CudaT*>(right_X->Data<T>()),
          ldb,
          reinterpret_cast<const CudaT*>(left_X->Data<T>()),
          lda,
          &zero,
          reinterpret_cast<CudaT*>(Y->MutableData<T>()),
          ldc,
          device_prop,
          UseTF32()));
      return Status::OK();
    };

    if constexpr (std::is_same_v<T, MLFloat16> || std::is_same_v<T, BFloat16>) {
      if (small_m_cluster_gemv_ && b_is_constant_ && !transa && !transb && alpha_ == 1.0f &&
          static_cast<int64_t>(lda) == helper.K() && static_cast<int64_t>(ldb) == helper.N() &&
          static_cast<int64_t>(ldc) == helper.N() && !small_m_cluster_failed_.load(std::memory_order_relaxed)) {
        const void* a = left_X->DataRaw();
        const void* b = right_X->DataRaw();
        void* c = Y->MutableDataRaw();
        const int cluster = SmallMClusterGemvClusterSize(helper.M(), helper.N(), helper.K(), a, b, c);
        if (cluster > 0) {
          using ElementT = std::conditional_t<std::is_same_v<T, MLFloat16>, half, nv_bfloat16>;
          const Status status = LaunchSmallMClusterGemv(
              Stream(ctx), static_cast<const ElementT*>(a), static_cast<const ElementT*>(b), static_cast<ElementT*>(c),
              static_cast<int>(helper.M()), static_cast<int>(helper.N()), static_cast<int>(helper.K()), cluster);
          if (status.IsOK()) {
            return status;
          }
          static_cast<void>(cudaGetLastError());
          small_m_cluster_failed_.store(true, std::memory_order_relaxed);
        }
      }
      if (gemm_policy_ != GemmDispatchPolicy::kCublas && !transa && !transb && alpha_ == 1.0f &&
          static_cast<int64_t>(lda) == helper.K() && static_cast<int64_t>(ldb) == helper.N() &&
          static_cast<int64_t>(ldc) == helper.N()) {
        const void* a = left_X->DataRaw();
        const void* b = right_X->DataRaw();
        void* c = Y->MutableDataRaw();
        uint8_t candidates = 0;
        if (CanUseSmallNGemv(helper.M(), helper.N(), helper.K(), a, b, c)) {
          candidates |= GemmKernelBit(GemmKernel::kSmallNGemv);
        }
        if (gemm_policy_ == GemmDispatchPolicy::kAutoTune && CanUseTinyGemm2(helper.M(), helper.N(), helper.K(), a, b)) {
          std::call_once(tinygemm2_init_flag_, [this]() {
            tinygemm2_supported_ = IsTinyGemm2Supported(GetDeviceProp());
          });
          if (tinygemm2_supported_) {
            candidates |= GemmKernelBit(GemmKernel::kTinyGemm2);
          }
        }
        if (candidates != 0) {
          const int m = static_cast<int>(helper.M());
          const int n = static_cast<int>(helper.N());
          const int k = static_cast<int>(helper.K());
          GemmKernel kernel = GemmKernel::kSmallNGemv;
          if (gemm_policy_ == GemmDispatchPolicy::kAutoTune) {
            ORT_RETURN_IF_ERROR(SelectGemmKernel(ctx, a, b, c, m, n, k, candidates, run_cublas, kernel));
          }
          if (kernel != GemmKernel::kCublas) {
            return RunGemmKernel(ctx, kernel, a, b, c, m, n, k);
          }
        }
      }
    }
    return run_cublas();
  } else if (CanUseStridedBatchedGemm(left_X->Shape(), right_X->Shape(),
                                      transa, transb, trans_batch_a_, trans_batch_b_, stride_A, stride_B, stride_C, batch_count)) {
    CUBLAS_RETURN_IF_ERROR(cublasGemmStridedBatchedHelper(GetCublasHandle(ctx),
                                                          transB,
                                                          transA,
                                                          static_cast<int>(helper.N()),
                                                          static_cast<int>(helper.M()),
                                                          static_cast<int>(helper.K()),
                                                          &alpha,
                                                          reinterpret_cast<const CudaT*>(right_X->Data<T>()),
                                                          ldb,
                                                          stride_B,
                                                          reinterpret_cast<const CudaT*>(left_X->Data<T>()),
                                                          lda,
                                                          stride_A,
                                                          &zero,
                                                          reinterpret_cast<CudaT*>(Y->MutableData<T>()),
                                                          ldc,
                                                          stride_C,
                                                          static_cast<int>(batch_count),
                                                          device_prop,
                                                          UseTF32()));

    return Status::OK();
  }

  // Fill offsets when needed.
  helper.FillOffsets();
  CudaAsyncBuffer<const CudaT*> left_arrays(this, helper.LeftOffsets().size());
  CudaAsyncBuffer<const CudaT*> right_arrays(this, helper.RightOffsets().size());
  CudaAsyncBuffer<CudaT*> output_arrays(this, helper.OutputOffsets().size());
  MatMulComputeHelper::OffsetToArrays(reinterpret_cast<const CudaT*>(left_X->Data<T>()), helper.LeftOffsets(), left_arrays.CpuSpan());
  MatMulComputeHelper::OffsetToArrays(reinterpret_cast<const CudaT*>(right_X->Data<T>()), helper.RightOffsets(), right_arrays.CpuSpan());
  MatMulComputeHelper::OffsetToArrays(reinterpret_cast<CudaT*>(Y->MutableData<T>()), helper.OutputOffsets(), output_arrays.CpuSpan());
  ORT_RETURN_IF_ERROR(left_arrays.CopyToGpu(this->GetComputeStream(ctx)));
  ORT_RETURN_IF_ERROR(right_arrays.CopyToGpu(this->GetComputeStream(ctx)));
  ORT_RETURN_IF_ERROR(output_arrays.CopyToGpu(this->GetComputeStream(ctx)));

  // TF32 provides a huge performance gain for training and inference while preserving FP32 levels of accuracy.
  // It requires Ampere or newer GPU, and pointers of matrices shall be aligned (ideal alignment is 16-byte).
  // Assume that start memory of input/output tensor is aligned, we only check offsets of sub-matrix per batch here.
  bool use_tf32 = std::is_same<T, float>::value &&
                  this->UseTF32() &&
                  device_prop.major >= 8 &&
                  helper.IsBatchedGemmAligned();

  // note that onnxruntime OrtValue is row major, while cublas is column major,
  // so swap left/right operands
  CUBLAS_RETURN_IF_ERROR(cublasGemmBatchedHelper(
      GetCublasHandle(ctx),
      transB,
      transA,
      static_cast<int>(helper.N()),
      static_cast<int>(helper.M()),
      static_cast<int>(helper.K()),
      &alpha,
      right_arrays.GpuPtr(),
      ldb,
      left_arrays.GpuPtr(),
      lda,
      &zero,
      output_arrays.GpuPtr(),
      ldc,
      static_cast<int>(helper.OutputOffsets().size()),
      device_prop,
      use_tf32));

  return Status::OK();
}

}  // namespace cuda
}  // namespace onnxruntime
