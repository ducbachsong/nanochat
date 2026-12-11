// score_head.cuh: the cost model's last step and its backward. The score head's linear layer and GELU run before it
// as one 8-bit product (gelu_8bit.cuh); this file turns each setting's GELU output into its score, a sum of each value
// times its weight plus the bias, in float.
//
//     tensor                                 type in memory   shape
//     readout_input, readout_input_grad      bfloat16         {settings, embedding_dim}: the GELU's input
//     readout_hidden                         bfloat16         {settings, embedding_dim}: the GELU's output
//     score_weight, its gradient             bfloat16         {embedding_dim}
//     score_bias, its gradient               bfloat16         {4}: only the first value is used
//     scores, scores_grad                    float            {settings}
#ifndef SCORE_HEAD_CUH
#define SCORE_HEAD_CUH

#include <cstddef>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cuda_common.h"
#include "../common/tensor.cuh"
#include "gelu.cuh"

// The forward's block size: one warp for each setting.
constexpr int score_head_forward_threads_per_block = 256;
// The input gradient's block size: one thread for each value.
constexpr int score_head_input_grad_threads_per_block = 256;
// The parameter gradients' block size: one block for each weight, its threads across the settings.
constexpr int score_head_weight_grad_threads_per_block = 256;

inline void score_head_forward(const Tensor& scores, const Tensor& readout_hidden, const Tensor& score_weight, const Tensor& score_bias);
inline void score_head_backward(const Tensor& readout_input_grad, const Tensor& score_weight_grad, const Tensor& score_bias_grad, const Tensor& scores_grad, const Tensor& readout_input, const Tensor& readout_hidden, const Tensor& score_weight);
static __global__ void score_head_forward_kernel(float* scores, const nv_bfloat16* readout_hidden, const nv_bfloat16* score_weight, const nv_bfloat16* score_bias, int settings, int embedding_dim);
static __global__ void score_head_input_grad_kernel(nv_bfloat16* readout_input_grad, const float* scores_grad, const nv_bfloat16* readout_input, const nv_bfloat16* score_weight, int settings, int embedding_dim);
static __global__ void score_head_weight_grad_kernel(nv_bfloat16* score_weight_grad, nv_bfloat16* score_bias_grad, const float* scores_grad, const nv_bfloat16* readout_hidden, int settings, int embedding_dim);

/// Writes each setting's score: its readout_hidden times score_weight, added up, plus the first value of score_bias.
///
///   scores           {settings} float: written
///   readout_hidden   {settings, embedding_dim} bfloat16
///   score_weight     {embedding_dim} bfloat16
///   score_bias       bfloat16: its first value is read
inline void score_head_forward(const Tensor& scores, const Tensor& readout_hidden, const Tensor& score_weight, const Tensor& score_bias) {
  const std::size_t settings = readout_hidden.size(0);
  const std::size_t embedding_dim = readout_hidden.size(1);
  const std::size_t settings_per_block = score_head_forward_threads_per_block / HARDWARE_THREADS_PER_WARP;
  const int blocks = static_cast<int>(CEIL_DIV(settings, settings_per_block));
  float* scores_data = scores.data();
  const nv_bfloat16* readout_hidden_data = readout_hidden.data_ptr<nv_bfloat16>();
  const nv_bfloat16* score_weight_data = score_weight.data_ptr<nv_bfloat16>();
  const nv_bfloat16* score_bias_data = score_bias.data_ptr<nv_bfloat16>();
  score_head_forward_kernel<<<blocks, score_head_forward_threads_per_block>>>(scores_data, readout_hidden_data, score_weight_data, score_bias_data, static_cast<int>(settings), static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes the gradient of the GELU's input, and the gradients of score_weight and score_bias, all written over.
///
///   readout_input_grad   {settings, embedding_dim} bfloat16: written
///   score_weight_grad    {embedding_dim} bfloat16: written
///   score_bias_grad      bfloat16: its first value written
///   scores_grad          {settings} float
///   readout_input        {settings, embedding_dim} bfloat16: the GELU's input in the forward
///   readout_hidden       {settings, embedding_dim} bfloat16: the GELU's output in the forward
///   score_weight         {embedding_dim} bfloat16
inline void score_head_backward(const Tensor& readout_input_grad, const Tensor& score_weight_grad, const Tensor& score_bias_grad, const Tensor& scores_grad, const Tensor& readout_input, const Tensor& readout_hidden, const Tensor& score_weight) {
  const std::size_t settings = readout_input.size(0);
  const std::size_t embedding_dim = readout_input.size(1);
  nv_bfloat16* readout_input_grad_data = readout_input_grad.data_ptr<nv_bfloat16>();
  nv_bfloat16* score_weight_grad_data = score_weight_grad.data_ptr<nv_bfloat16>();
  nv_bfloat16* score_bias_grad_data = score_bias_grad.data_ptr<nv_bfloat16>();
  const float* scores_grad_data = scores_grad.data();
  const nv_bfloat16* readout_input_data = readout_input.data_ptr<nv_bfloat16>();
  const nv_bfloat16* readout_hidden_data = readout_hidden.data_ptr<nv_bfloat16>();
  const nv_bfloat16* score_weight_data = score_weight.data_ptr<nv_bfloat16>();

  const std::size_t value_count = readout_input.numel();
  const std::size_t input_grad_threads_per_block = score_head_input_grad_threads_per_block;
  const int input_grad_blocks = static_cast<int>(CEIL_DIV(value_count, input_grad_threads_per_block));
  score_head_input_grad_kernel<<<input_grad_blocks, score_head_input_grad_threads_per_block>>>(readout_input_grad_data, scores_grad_data, readout_input_data, score_weight_data, static_cast<int>(settings), static_cast<int>(embedding_dim));
  const cudaError_t input_grad_status = cudaGetLastError();
  cudaCheck(input_grad_status);

  // One block for each weight, and one more for the bias.
  const int weight_grad_blocks = static_cast<int>(embedding_dim) + 1;
  score_head_weight_grad_kernel<<<weight_grad_blocks, score_head_weight_grad_threads_per_block>>>(score_weight_grad_data, score_bias_grad_data, scores_grad_data, readout_hidden_data, static_cast<int>(settings), static_cast<int>(embedding_dim));
  const cudaError_t weight_grad_status = cudaGetLastError();
  cudaCheck(weight_grad_status);
}

/// Writes one setting's score; one warp for each setting.
///
///   scores           {settings}: written
///   readout_hidden   {settings, embedding_dim}
///   score_weight     {embedding_dim}
///   score_bias       its first value is read
///   settings, embedding_dim   the sizes
static __global__ void score_head_forward_kernel(float* scores, const nv_bfloat16* readout_hidden, const nv_bfloat16* score_weight, const nv_bfloat16* score_bias, int settings, int embedding_dim) {
  const int lane = threadIdx.x % HARDWARE_THREADS_PER_WARP;
  const int setting = (blockIdx.x * blockDim.x + threadIdx.x) / HARDWARE_THREADS_PER_WARP;
  // A whole warp leaves together, so the warp's sum below has every lane.
  if (setting >= settings) return;
  float sum = 0.0f;
  for (int column = lane; column < embedding_dim; column += HARDWARE_THREADS_PER_WARP) {
    const float hidden = __bfloat162float(readout_hidden[static_cast<std::size_t>(setting) * embedding_dim + column]);
    const float weight = __bfloat162float(score_weight[column]);
    sum += hidden * weight;
  }
  sum = warp_reduce_sum(sum);
  if (lane == 0) scores[setting] = sum + __bfloat162float(score_bias[0]);
}

/// Writes one value of the GELU input's gradient: scores_grad x score_weight x the GELU's slope at its input; one
/// thread for each value.
///
///   readout_input_grad   {settings, embedding_dim}: written
///   scores_grad          {settings}
///   readout_input        {settings, embedding_dim}
///   score_weight         {embedding_dim}
///   settings, embedding_dim   the sizes
static __global__ void score_head_input_grad_kernel(nv_bfloat16* readout_input_grad, const float* scores_grad, const nv_bfloat16* readout_input, const nv_bfloat16* score_weight, int settings, int embedding_dim) {
  const std::size_t value_count = static_cast<std::size_t>(settings) * embedding_dim;
  const std::size_t value_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (value_index >= value_count) return;
  const std::size_t setting = value_index / embedding_dim;
  const std::size_t column = value_index % embedding_dim;
  const float slope = gelu_slope(__bfloat162float(readout_input[value_index]));
  const float weight = __bfloat162float(score_weight[column]);
  readout_input_grad[value_index] = __float2bfloat16(scores_grad[setting] * weight * slope);
}

/// Writes one weight's gradient, the sum over the settings of scores_grad x readout_hidden, or the bias's, the sum of
/// scores_grad; one block for each weight and one more for the bias.
///
///   score_weight_grad   {embedding_dim}: written
///   score_bias_grad     its first value written
///   scores_grad         {settings}
///   readout_hidden      {settings, embedding_dim}
///   settings, embedding_dim   the sizes
static __global__ void score_head_weight_grad_kernel(nv_bfloat16* score_weight_grad, nv_bfloat16* score_bias_grad, const float* scores_grad, const nv_bfloat16* readout_hidden, int settings, int embedding_dim) {
  // Each thread takes the settings a fixed stride apart, then the block adds them up in a fixed order: the same bits
  // every run.
  const int column = blockIdx.x;
  const bool is_bias = column == embedding_dim;
  float sum = 0.0f;
  for (int setting = threadIdx.x; setting < settings; setting += blockDim.x) {
    const float hidden = is_bias ? 1.0f : __bfloat162float(readout_hidden[static_cast<std::size_t>(setting) * embedding_dim + column]);
    sum += scores_grad[setting] * hidden;
  }
  sum = block_reduce_sum(sum);
  if (threadIdx.x != 0) return;
  if (is_bias) {
    score_bias_grad[0] = __float2bfloat16(sum);
  } else {
    score_weight_grad[column] = __float2bfloat16(sum);
  }
}

#endif  // SCORE_HEAD_CUH
