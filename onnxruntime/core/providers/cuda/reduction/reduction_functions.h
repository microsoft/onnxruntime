// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/providers/cuda/cuda_common.h"
#include "core/providers/cuda/shared_inc/accumulation_type.h"

namespace onnxruntime {
namespace cuda {

namespace detail {
size_t compute_reduce_matrix_columns_intermediate_buffer_size(
    int element_size, int num_rows, int num_cols);

size_t compute_arg_min_max_last_axis_intermediate_buffer_size(
    int element_size, int num_rows, int num_cols);

size_t compute_reduce_matrix_rows_intermediate_buffer_size(
    int element_size, int num_rows, int num_cols);
}  // namespace detail

/**
 * Computes the size in bytes of the intermediate buffer needed by reduce_matrix_columns().
 * @tparam TIn The input data type.
 * @param m The number of matrix rows.
 * @param n The number of matrix columns.
 * @return The size of the intermediate buffer.
 */
template <typename TIn>
size_t compute_reduce_matrix_columns_buffer_size(int m, int n) {
  using TBuf = AccumulationType_t<TIn>;
  return detail::compute_reduce_matrix_columns_intermediate_buffer_size(
      sizeof(TBuf), m, n);
}

/**
 * Computes the size in bytes of the intermediate buffer needed by reduce_matrix_rows_mean() and
 * reduce_matrix_rows_log_sum().
 * @tparam TIn The input data type.
 * @tparam TOut The output data type.
 * @param m The number of matrix rows.
 * @param n The number of matrix columns.
 * @return The size of the intermediate buffer. Zero when no buffer is needed.
 */
template <typename TIn, typename TOut>
size_t compute_reduce_matrix_rows_buffer_size(int m, int n) {
  using TBuf = AccumulationType_t<TIn>;
  if constexpr (std::is_same<TOut, TBuf>::value) {
    return 0;
  } else {
    return detail::compute_reduce_matrix_rows_intermediate_buffer_size(sizeof(TBuf), m, n);
  }
}

/**
 * Computes the size in bytes of the intermediate buffer needed by the reduce_x() functions.
 * @tparam TIn The input data type.
 * @param size The number of elements.
 * @return The size of the intermediate buffer.
 */
template <typename TIn>
size_t compute_reduction_buffer_size(int size) {
  using TBuf = AccumulationType_t<TIn>;
  return detail::compute_reduce_matrix_columns_intermediate_buffer_size(
      sizeof(TBuf), 1, size);
}

/** Computes the sum of the given elements. */
template <typename TIn, typename TOut>
Status reduce_sum(cudaStream_t stream, const TIn* input, TOut* output, int size, void* buffer, size_t buffer_size);

/** Computes the sum of the squares of the given elements. */
template <typename TIn, typename TOut>
Status reduce_square_sum(cudaStream_t stream, const TIn* input, TOut* output, int size, void* buffer, size_t buffer_size);

/** Computes the L2 norm of the given elements. */
template <typename TIn, typename TOut>
Status reduce_l2_norm(cudaStream_t stream, const TIn* input, TOut* output, int size, void* buffer, size_t buffer_size);

/** Computes the mean of the given elements. */
template <typename TIn, typename TOut>
Status reduce_mean(cudaStream_t stream, const TIn* input, TOut* output, int size, void* buffer, size_t buffer_size);

enum class ApplicableMatrixReduction {
  // can use reduce_matrix_rows()
  Rows,
  // can use reduce_matrix_columns()
  Columns,
  // no optimized matrix reduction function applies
  None,
};

/**
 * Determines whether a cuDNN reduction can be computed by an optimized matrix reduction function.
 * @param cudnn_reduce_op The cuDNN reduction op type.
 * @param dims The input dimensions.
 * @param axes The reduction axes.
 * @param[out] m If matrix reduction is possible, the number of matrix rows to use.
 * @param[out] n If matrix reduction is possible, the number of matrix columns to use.
 * @return The type of matrix reduction that can be done.
 */
ApplicableMatrixReduction get_applicable_matrix_reduction(
    const cudnnReduceTensorOp_t cudnn_reduce_op,
    gsl::span<const int64_t> dims, gsl::span<const int64_t> axes,
    int& m, int& n);

/**
 * Reduces the rows in a row-major matrix to a single row containing the sum of each column.
 * @param input The input data.
 * @param output The output data.
 * @param m The number of matrix rows.
 * @param n The number of matrix columns.
 * @param reset_initial_output Whether to reset (i.e., zero) the output values first.
 */
template <typename TIn, typename TOut>
Status reduce_matrix_rows(cudaStream_t stream, const TIn* input, TOut* output, int m, int n, bool reset_initial_output = true);

/**
 * Like reduce_matrix_rows(), but outputs the mean of each column. The sum and the division use the
 * accumulation type, and only the result is converted to TOut.
 * @param buffer The intermediate buffer, may be nullptr if the required size is 0.
 * @param buffer_size The size of the intermediate buffer in bytes, see compute_reduce_matrix_rows_buffer_size().
 */
template <typename TIn, typename TOut>
Status reduce_matrix_rows_mean(cudaStream_t stream, const TIn* input, TOut* output, int m, int n,
                               void* buffer, size_t buffer_size);

/** Like reduce_matrix_rows_mean(), but outputs the log of the sum of each column. */
template <typename TIn, typename TOut>
Status reduce_matrix_rows_log_sum(cudaStream_t stream, const TIn* input, TOut* output, int m, int n,
                                  void* buffer, size_t buffer_size);

/**
 * Reduces the columns in a row-major matrix to a single column containing the sum of each row.
 * @param input The input data.
 * @param output The output data.
 * @param m The number of matrix rows.
 * @param n The number of matrix columns.
 * @param buffer The intermediate buffer.
 * @param buffer_size The size of the intermediate buffer in bytes.
 */
template <typename TIn, typename TOut>
Status reduce_matrix_columns(cudaStream_t stream, const TIn* input, TOut* output, int m, int n, void* buffer, size_t buffer_size);

/** Like reduce_matrix_columns(), but outputs the mean of each row. */
template <typename TIn, typename TOut>
Status reduce_matrix_columns_mean(cudaStream_t stream, const TIn* input, TOut* output, int m, int n,
                                  void* buffer, size_t buffer_size);

/** Like reduce_matrix_columns_mean(), but outputs the log of the sum of each row. */
template <typename TIn, typename TOut>
Status reduce_matrix_columns_log_sum(cudaStream_t stream, const TIn* input, TOut* output, int m, int n,
                                     void* buffer, size_t buffer_size);

/**
 * Computes ReduceSum or ReduceMean for an arbitrary set of axes. This is the general
 * cuDNN-free kernel path for axis layouts that cannot be flattened into one of the
 * optimized 2D matrix reductions above, plus a vectorized fast path for contiguous
 * middle-axis reductions [outer, reduce_count, inner].
 */
template <typename T>
Status reduce_sum_nd(cudaStream_t stream, const T* input, T* output,
                     gsl::span<const int64_t> dims, gsl::span<const int64_t> axes,
                     bool compute_mean = false);

/** Computes ArgMax/ArgMin indices over the last dimension in a row-major matrix.
 *
 * The reduction keeps the first occurrence of the extreme value, which matches the ONNX
 * `select_last_index == 0` semantics (the CUDA EP falls back to CPU when it is 1).
 *
 * @param input The input data.
 * @param output The output indices, one per row.
 * @param m The number of matrix rows.
 * @param n The number of matrix columns (the reduction length).
 * @param buffer The intermediate buffer, may be nullptr if the required size is 0.
 * @param buffer_size The size of the intermediate buffer in bytes.
 */
template <typename TIn, bool IsArgMax>
Status arg_min_max_last_axis(cudaStream_t stream, const TIn* input, int64_t* output, int m, int n,
                             void* buffer, size_t buffer_size);

/**
 * Computes the size in bytes of the intermediate buffer needed by arg_min_max_last_axis().
 * @tparam TIn The input data type.
 * @param m The number of matrix rows.
 * @param n The number of matrix columns.
 * @return The size of the intermediate buffer. Zero when no buffer is needed.
 */
template <typename TIn>
size_t compute_arg_min_max_last_axis_buffer_size(int m, int n) {
  return detail::compute_arg_min_max_last_axis_intermediate_buffer_size(sizeof(TIn), m, n);
}

/**
 * Saturating absolute value for norm no-op reductions.
 *
 * Unlike Impl_Abs, this handles the minimum value of signed integer types
 * (e.g., INT32_MIN) by saturating to numeric_limits<T>::max() instead of
 * invoking undefined behavior via signed overflow.
 */
template <typename T>
void Impl_SaturatingAbs(cudaStream_t stream, const T* input_data, T* output_data, size_t count);

/**
 * Saturating cast from double to integer type T.
 *
 * Clamps the double value to [numeric_limits<T>::min(), numeric_limits<T>::max()] before
 * casting to T. This avoids undefined behavior from out-of-range float-to-integer conversions
 * (C++ standard [conv.fpint]/1) and provides well-defined saturation semantics matching
 * the CPU reduction's explicit clamping logic.
 */
template <typename T>
void Impl_SaturatingCastFromDouble(cudaStream_t stream, const double* input_data, T* output_data, size_t count);

/**
 * Fix exp results for ReduceLogSumExp after computing exp(X - max).
 *
 * When max is +/-inf, exp(X[i] - max) produces NaN from inf-inf.
 * This kernel corrects:
 *   - X[i] = -inf: set exp_result[i] = 0 (exp(-inf) = 0)
 *   - X[i] = +inf: set exp_result[i] = 1 (exp(+inf - +inf) = exp(0) = 1)
 *   - X[i] = NaN: preserve NaN (propagate)
 */
template <typename T>
void Impl_FixExpForReduceLogSumExp(cudaStream_t stream, const T* original_input,
                                   T* exp_result, size_t count);

}  // namespace cuda
}  // namespace onnxruntime
