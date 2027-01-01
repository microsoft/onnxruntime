// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/math/draft_candidate_scores.h"

#include <cstdint>
#include <type_traits>

#include "contrib_ops/cuda/math/draft_candidate_scores_impl.h"
#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/cuda_type_conversion.h"

using namespace onnxruntime::cuda;

namespace onnxruntime {
namespace contrib {
namespace cuda {

#define REGISTER_KERNEL_TYPED(T)                                  \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                  \
      DraftCandidateScores,                                       \
      kMSDomain,                                                  \
      1,                                                          \
      T,                                                          \
      kCudaExecutionProvider,                                     \
      (*KernelDefBuilder::Create())                               \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      DraftCandidateScores<T>);

REGISTER_KERNEL_TYPED(BFloat16)
REGISTER_KERNEL_TYPED(MLFloat16)

#undef REGISTER_KERNEL_TYPED

template <typename T>
DraftCandidateScores<T>::DraftCandidateScores(const OpKernelInfo& info) : CudaKernel(info) {
  top_k_ = info.GetAttrOrDefault<int64_t>("top_k", 0);
  ORT_ENFORCE(top_k_ == 16 || top_k_ == 32, "DraftCandidateScores supports a top_k of 16 or 32, got ", top_k_);
}

template <typename T>
Status DraftCandidateScores<T>::ComputeInternal(OpKernelContext* context) const {
  using CudaT = std::conditional_t<std::is_same_v<T, MLFloat16>, half, __nv_bfloat16>;
  const Tensor* logits = context->Input<Tensor>(0);
  const Tensor* hidden = context->Input<Tensor>(1);
  const Tensor* input_ids = context->Input<Tensor>(2);
  const Tensor* predecessors = context->Input<Tensor>(3);
  const Tensor* successors = context->Input<Tensor>(4);
  const Tensor* unary_scale = context->Input<Tensor>(5);
  const Tensor* pair_scale = context->Input<Tensor>(6);
  const Tensor* token_ids = context->InputCount() > 7 ? context->Input<Tensor>(7) : nullptr;

  ORT_RETURN_IF_NOT(draft_scores::IsSupported(), "DraftCandidateScores needs an sm_80 or later device");
  const int64_t drafts = unary_scale->Shape().Size();
  ORT_RETURN_IF_NOT(drafts > 0 && pair_scale->Shape().Size() == drafts,
                    "unary_scale and pair_scale must have one value per draft");
  const TensorShape& shape = logits->Shape();
  ORT_RETURN_IF_NOT(shape.NumDimensions() == 2 && shape[0] % drafts == 0, "logits must have shape (batch * D, V)");
  const int64_t rows = shape[0], vocab = shape[1], batch = rows / drafts;
  constexpr int64_t kMaxVocab = int64_t{draft_scores::kMaxSlices} * draft_scores::kSlice;
  ORT_RETURN_IF_NOT(rows < 65536, "DraftCandidateScores supports at most 65535 rows");
  ORT_RETURN_IF_NOT(vocab >= top_k_ && vocab <= kMaxVocab, "DraftCandidateScores supports ", top_k_, " to ", kMaxVocab,
                    " logits per row, got ", vocab);
  ORT_RETURN_IF_NOT(hidden->Shape().NumDimensions() == 2 && hidden->Shape()[0] == rows,
                    "hidden must have shape (batch * D, R)");
  const int64_t rank = hidden->Shape()[1];
  ORT_RETURN_IF_NOT(rank > 0 && rank % draft_scores::kRankTile == 0 && rank <= draft_scores::kMaxRank,
                    "DraftCandidateScores supports a rank that is a multiple of 16 up to ", draft_scores::kMaxRank);
  ORT_RETURN_IF_NOT(predecessors->Shape().NumDimensions() == 2 && predecessors->Shape()[1] == rank &&
                        predecessors->Shape()[0] > 0 && successors->Shape() == predecessors->Shape(),
                    "the codebooks must have shape (N, R)");
  ORT_RETURN_IF_NOT(token_ids == nullptr || token_ids->Shape().Size() == vocab, "token_ids must have V values");
  ORT_RETURN_IF_NOT(token_ids != nullptr || vocab <= predecessors->Shape()[0], "the codebooks need a row per token");

  // The kernels load pairs of values.
  for (const Tensor* tensor : {hidden, predecessors, successors}) {
    ORT_RETURN_IF_NOT(reinterpret_cast<uintptr_t>(tensor->DataRaw()) % 4 == 0,
                      "hidden and the codebooks must start at a multiple of 4 bytes");
  }

  Tensor* candidate_ids = context->Output(0, TensorShape({batch, drafts, top_k_}));
  Tensor* scores = context->Output(1, TensorShape({batch, drafts, top_k_, top_k_}));
  if (rows == 0) return Status::OK();
  ORT_RETURN_IF_NOT(input_ids->Shape().Size() > 0 && input_ids->Shape().Size() % batch == 0,
                    "input_ids must have the same number of tokens for every batch");

  draft_scores::Args<CudaT> args{};
  args.slices = narrow<int>((vocab + draft_scores::kSlice - 1) / draft_scores::kSlice);
  const size_t partial_size = static_cast<size_t>(rows * args.slices * top_k_);
  auto partial = GetScratchBuffer<uint32_t>(partial_size, GetComputeStream(context));
  args.logits = reinterpret_cast<const CudaT*>(logits->Data<T>());
  args.hidden = reinterpret_cast<const CudaT*>(hidden->Data<T>());
  args.input_ids = input_ids->Data<int64_t>();
  args.predecessors = reinterpret_cast<const CudaT*>(predecessors->Data<T>());
  args.successors = reinterpret_cast<const CudaT*>(successors->Data<T>());
  args.unary_scale = unary_scale->Data<float>();
  args.pair_scale = pair_scale->Data<float>();
  args.token_ids = token_ids != nullptr ? token_ids->Data<int64_t>() : nullptr;
  args.candidate_ids = candidate_ids->MutableData<int32_t>();
  args.scores = scores->MutableData<float>();
  args.partial = partial.get();
  args.vocab = vocab;
  args.ids = predecessors->Shape()[0];
  args.batch = narrow<int>(batch);
  args.drafts = narrow<int>(drafts);
  args.block_length = narrow<int>(input_ids->Shape().Size() / batch);
  args.rank = narrow<int>(rank);
  args.top_k = narrow<int>(top_k_);
  return draft_scores::Launch<CudaT>(Stream(context), args);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
