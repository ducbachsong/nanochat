// summary_token.cuh: takes the summary token's row out of the cost model's blocks, and puts its gradient back in.
// The summary token is the last of each setting's tokens; through the blocks it takes in every other token, so only its
// row goes on to the score.
//
//     tensor                     type in memory   shape
//     tokens, tokens_grad        bfloat16         {settings, tokens, embedding_dim}: the summary token last
//     summary, summary_grad      bfloat16         {settings, 1, embedding_dim}
#ifndef SUMMARY_TOKEN_CUH
#define SUMMARY_TOKEN_CUH

#include <cstddef>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cuda_common.h"
#include "../common/tensor.cuh"

// One thread for each value written.
constexpr int summary_token_threads_per_block = 256;

inline void summary_token_forward(const Tensor& summary, const Tensor& tokens);
inline void summary_token_backward(const Tensor& tokens_grad, const Tensor& summary_grad);
static __global__ void summary_token_forward_kernel(nv_bfloat16* summary, const nv_bfloat16* tokens, int settings, int token_count, int embedding_dim);
static __global__ void summary_token_backward_kernel(nv_bfloat16* tokens_grad, const nv_bfloat16* summary_grad, int settings, int token_count, int embedding_dim);

/// Copies each setting's last token, the summary token, out of the tokens.
///
///   summary   {settings, 1, embedding_dim} bfloat16: written
///   tokens    {settings, tokens, embedding_dim} bfloat16
inline void summary_token_forward(const Tensor& summary, const Tensor& tokens) {
  const std::size_t settings = tokens.size(0);
  const std::size_t token_count = tokens.size(1);
  const std::size_t embedding_dim = tokens.size(2);
  const std::size_t value_count = summary.numel();
  const std::size_t threads_per_block = summary_token_threads_per_block;
  const int blocks = static_cast<int>(CEIL_DIV(value_count, threads_per_block));
  nv_bfloat16* summary_data = summary.data_ptr<nv_bfloat16>();
  const nv_bfloat16* tokens_data = tokens.data_ptr<nv_bfloat16>();
  summary_token_forward_kernel<<<blocks, summary_token_threads_per_block>>>(summary_data, tokens_data, static_cast<int>(settings), static_cast<int>(token_count), static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes the tokens' gradient: the summary's at the summary token, and 0 at every other token, which did not reach
/// the score.
///
///   tokens_grad    {settings, tokens, embedding_dim} bfloat16: written
///   summary_grad   {settings, 1, embedding_dim} bfloat16
inline void summary_token_backward(const Tensor& tokens_grad, const Tensor& summary_grad) {
  const std::size_t settings = tokens_grad.size(0);
  const std::size_t token_count = tokens_grad.size(1);
  const std::size_t embedding_dim = tokens_grad.size(2);
  const std::size_t value_count = tokens_grad.numel();
  const std::size_t threads_per_block = summary_token_threads_per_block;
  const int blocks = static_cast<int>(CEIL_DIV(value_count, threads_per_block));
  nv_bfloat16* tokens_grad_data = tokens_grad.data_ptr<nv_bfloat16>();
  const nv_bfloat16* summary_grad_data = summary_grad.data_ptr<nv_bfloat16>();
  summary_token_backward_kernel<<<blocks, summary_token_threads_per_block>>>(tokens_grad_data, summary_grad_data, static_cast<int>(settings), static_cast<int>(token_count), static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Copies one value of the summary; one thread for each.
///
///   summary   {settings, embedding_dim}: written
///   tokens    {settings, token_count, embedding_dim}
///   settings, token_count, embedding_dim   the sizes
static __global__ void summary_token_forward_kernel(nv_bfloat16* summary, const nv_bfloat16* tokens, int settings, int token_count, int embedding_dim) {
  const std::size_t value_count = static_cast<std::size_t>(settings) * embedding_dim;
  const std::size_t value_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (value_index >= value_count) return;
  const std::size_t setting = value_index / embedding_dim;
  const std::size_t column = value_index % embedding_dim;
  const std::size_t summary_token_row = setting * token_count + token_count - 1;
  summary[value_index] = tokens[summary_token_row * embedding_dim + column];
}

/// Writes one value of the tokens' gradient; one thread for each.
///
///   tokens_grad    {settings, token_count, embedding_dim}: written
///   summary_grad   {settings, embedding_dim}
///   settings, token_count, embedding_dim   the sizes
static __global__ void summary_token_backward_kernel(nv_bfloat16* tokens_grad, const nv_bfloat16* summary_grad, int settings, int token_count, int embedding_dim) {
  const std::size_t value_count = static_cast<std::size_t>(settings) * token_count * embedding_dim;
  const std::size_t value_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (value_index >= value_count) return;
  const std::size_t column = value_index % embedding_dim;
  const std::size_t token_index = value_index / embedding_dim;
  const std::size_t token = token_index % token_count;
  const std::size_t setting = token_index / token_count;
  const bool is_summary_token = token == static_cast<std::size_t>(token_count) - 1;
  tokens_grad[value_index] = is_summary_token ? summary_grad[setting * embedding_dim + column] : __float2bfloat16(0.0f);
}

#endif  // SUMMARY_TOKEN_CUH
