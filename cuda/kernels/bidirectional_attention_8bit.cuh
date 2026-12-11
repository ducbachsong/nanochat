// bidirectional_attention_8bit.cuh: attention in which every token of a setting sees every other one, since a
// setting's tokens are a set with no order. Query, key and value are rounded to E4M3 first, as main's causal
// attention_8bit.cuh rounds them, and the sums run in float. A setting has few tokens, so one block holds all of one
// head's tokens in shared memory.
//
//     tensor                                 type in memory          shape
//     qkv, qkv_grad                          bfloat16                {settings, tokens, 3 x heads x head_size}
//     query_8bit, key_8bit, value_8bit       E4M3                    {settings, heads, tokens, head_size}
//     query_scales, key_scales, value_scales float, one for each row {settings, heads, tokens}
//     probabilities                          float                   {settings, heads, tokens, tokens}
//     output, output_grad                    bfloat16                {settings, tokens, heads x head_size}
#ifndef BIDIRECTIONAL_ATTENTION_8BIT_CUH
#define BIDIRECTIONAL_ATTENTION_8BIT_CUH

#include <cfloat>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "cuda_common.h"
#include "../common/tensor.cuh"
#include "attention_8bit.cuh"

// The most tokens a setting can have. The backward keeps four lists of this many rows in shared memory: 47 KB, under
// the 48 KB a block can have without asking for more.
constexpr int bidirectional_attention_8bit_max_tokens = 36;
// One thread for each of a head's columns.
constexpr int bidirectional_attention_8bit_threads_per_block = ATTENTION_8BIT_HEAD_SIZE;

inline void bidirectional_attention_8bit_forward(const Tensor& output, const Tensor& probabilities, const Tensor& query_8bit, const Tensor& key_8bit, const Tensor& value_8bit, const Tensor& query_scales, const Tensor& key_scales, const Tensor& value_scales, const Tensor& qkv);
inline void bidirectional_attention_8bit_backward(const Tensor& qkv_grad, const Tensor& output_grad, const Tensor& probabilities, const Tensor& query_8bit, const Tensor& key_8bit, const Tensor& value_8bit, const Tensor& query_scales, const Tensor& key_scales, const Tensor& value_scales);
static __global__ void bidirectional_attention_8bit_forward_kernel(nv_bfloat16* output, float* probabilities, const __nv_fp8_e4m3* query_8bit, const __nv_fp8_e4m3* key_8bit, const __nv_fp8_e4m3* value_8bit, const float* query_scales, const float* key_scales, const float* value_scales, int head_count, int token_count);
static __global__ void bidirectional_attention_8bit_backward_kernel(nv_bfloat16* qkv_grad, const nv_bfloat16* output_grad, const float* probabilities, const __nv_fp8_e4m3* query_8bit, const __nv_fp8_e4m3* key_8bit, const __nv_fp8_e4m3* value_8bit, const float* query_scales, const float* key_scales, const float* value_scales, int head_count, int token_count);

/// Rounds qkv's query, key and value to E4M3, then writes softmax(query keyᵀ / sqrt(head_size)) value over every
/// token, and keeps the probabilities for the backward.
///
///   output                                   {settings, tokens, heads x head_size} bfloat16: written
///   probabilities                            {settings, heads, tokens, tokens} float: written
///   query_8bit, key_8bit, value_8bit         {settings, heads, tokens, head_size} E4M3: written
///   query_scales, key_scales, value_scales   {settings, heads, tokens} float: written
///   qkv                                      {settings, tokens, 3 x heads x head_size} bfloat16: the qkv product
inline void bidirectional_attention_8bit_forward(const Tensor& output, const Tensor& probabilities, const Tensor& query_8bit, const Tensor& key_8bit, const Tensor& value_8bit, const Tensor& query_scales, const Tensor& key_scales, const Tensor& value_scales, const Tensor& qkv) {
  attention_8bit_round_qkv(query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales, qkv);
  const std::size_t settings = query_8bit.size(0);
  const std::size_t head_count = query_8bit.size(1);
  const std::size_t token_count = query_8bit.size(2);
  const std::size_t head_size = query_8bit.size(3);
  const bool has_too_many_tokens = token_count > bidirectional_attention_8bit_max_tokens;
  const bool has_other_head_size = head_size != ATTENTION_8BIT_HEAD_SIZE;
  if (has_too_many_tokens || has_other_head_size) {
    std::fprintf(stderr, "error: bidirectional_attention_8bit takes at most %d tokens and heads of %d; got %zu, %zu\n", bidirectional_attention_8bit_max_tokens, ATTENTION_8BIT_HEAD_SIZE, token_count, head_size);
    std::exit(EXIT_FAILURE);
  }
  // One block for each (setting, head).
  const unsigned blocks = static_cast<unsigned>(settings * head_count);
  nv_bfloat16* output_data = output.data_ptr<nv_bfloat16>();
  float* probabilities_data = probabilities.data();
  const __nv_fp8_e4m3* query_8bit_data = query_8bit.data_ptr<__nv_fp8_e4m3>();
  const __nv_fp8_e4m3* key_8bit_data = key_8bit.data_ptr<__nv_fp8_e4m3>();
  const __nv_fp8_e4m3* value_8bit_data = value_8bit.data_ptr<__nv_fp8_e4m3>();
  const float* query_scales_data = query_scales.data();
  const float* key_scales_data = key_scales.data();
  const float* value_scales_data = value_scales.data();
  bidirectional_attention_8bit_forward_kernel<<<blocks, bidirectional_attention_8bit_threads_per_block>>>(output_data, probabilities_data, query_8bit_data, key_8bit_data, value_8bit_data, query_scales_data, key_scales_data, value_scales_data, static_cast<int>(head_count), static_cast<int>(token_count));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes qkv_grad, written over, for bidirectional_attention_8bit_forward's attention. The gradient through the
/// rounding to E4M3 is taken as 1, as main's 8-bit attention takes it.
///
///   qkv_grad        {settings, tokens, 3 x heads x head_size} bfloat16: written
///   output_grad     {settings, tokens, heads x head_size} bfloat16
///   probabilities, query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales   the forward's
inline void bidirectional_attention_8bit_backward(const Tensor& qkv_grad, const Tensor& output_grad, const Tensor& probabilities, const Tensor& query_8bit, const Tensor& key_8bit, const Tensor& value_8bit, const Tensor& query_scales, const Tensor& key_scales, const Tensor& value_scales) {
  const std::size_t settings = query_8bit.size(0);
  const std::size_t head_count = query_8bit.size(1);
  const std::size_t token_count = query_8bit.size(2);
  const unsigned blocks = static_cast<unsigned>(settings * head_count);
  nv_bfloat16* qkv_grad_data = qkv_grad.data_ptr<nv_bfloat16>();
  const nv_bfloat16* output_grad_data = output_grad.data_ptr<nv_bfloat16>();
  const float* probabilities_data = probabilities.data();
  const __nv_fp8_e4m3* query_8bit_data = query_8bit.data_ptr<__nv_fp8_e4m3>();
  const __nv_fp8_e4m3* key_8bit_data = key_8bit.data_ptr<__nv_fp8_e4m3>();
  const __nv_fp8_e4m3* value_8bit_data = value_8bit.data_ptr<__nv_fp8_e4m3>();
  const float* query_scales_data = query_scales.data();
  const float* key_scales_data = key_scales.data();
  const float* value_scales_data = value_scales.data();
  bidirectional_attention_8bit_backward_kernel<<<blocks, bidirectional_attention_8bit_threads_per_block>>>(qkv_grad_data, output_grad_data, probabilities_data, query_8bit_data, key_8bit_data, value_8bit_data, query_scales_data, key_scales_data, value_scales_data, static_cast<int>(head_count), static_cast<int>(token_count));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes one (setting, head)'s attention and keeps its probabilities; one block for each (setting, head), one thread
/// for each of the head's columns.
///
///   output                                   {settings, tokens, heads x head_size}: written, this head's columns
///   probabilities                            {settings, heads, tokens, tokens}: written
///   query_8bit, key_8bit, value_8bit         {settings, heads, tokens, head_size}
///   query_scales, key_scales, value_scales   {settings, heads, tokens}
///   head_count, token_count                  the sizes; token_count at most bidirectional_attention_8bit_max_tokens
static __global__ void bidirectional_attention_8bit_forward_kernel(nv_bfloat16* output, float* probabilities, const __nv_fp8_e4m3* query_8bit, const __nv_fp8_e4m3* key_8bit, const __nv_fp8_e4m3* value_8bit, const float* query_scales, const float* key_scales, const float* value_scales, int head_count, int token_count) {
  constexpr int max_tokens = bidirectional_attention_8bit_max_tokens;
  constexpr int head_size = ATTENTION_8BIT_HEAD_SIZE;
  __shared__ float query_or_value_rows[max_tokens][head_size];  // The query first, then the value in its place.
  __shared__ float key_rows[max_tokens][head_size];
  __shared__ float probability_rows[max_tokens][max_tokens];  // The scores first, then their softmax in their place.
  const int column = threadIdx.x;
  // The rows of 8-bit copies are (setting x head_count + head) x token_count + token, so the block's first is this.
  const std::size_t head_first_row = static_cast<std::size_t>(blockIdx.x) * token_count;
  const int setting = blockIdx.x / head_count;
  const int head = blockIdx.x % head_count;
  const std::size_t embedding_dim = static_cast<std::size_t>(head_count) * head_size;
  const float score_scale = rsqrtf(static_cast<float>(head_size));

  // 1. Query and key back to float.
  for (int token = 0; token < token_count; ++token) {
    const std::size_t row = head_first_row + token;
    const std::size_t value_index = row * head_size + column;
    query_or_value_rows[token][column] = static_cast<float>(query_8bit[value_index]) * query_scales[row];
    key_rows[token][column] = static_cast<float>(key_8bit[value_index]) * key_scales[row];
  }
  __syncthreads();

  // 2. The scores, each thread taking pairs of tokens in turn.
  const int pair_count = token_count * token_count;
  for (int pair = threadIdx.x; pair < pair_count; pair += blockDim.x) {
    const int query_token = pair / token_count;
    const int key_token = pair % token_count;
    float score = 0.0f;
    for (int index = 0; index < head_size; ++index) score += query_or_value_rows[query_token][index] * key_rows[key_token][index];
    probability_rows[query_token][key_token] = score * score_scale;
  }
  __syncthreads();

  // 3. Each row's softmax, one thread for each row, kept for the backward.
  if (column < token_count) {
    const int query_token = column;
    float largest_score = -FLT_MAX;
    for (int key_token = 0; key_token < token_count; ++key_token) largest_score = fmaxf(largest_score, probability_rows[query_token][key_token]);
    float exponent_sum = 0.0f;
    for (int key_token = 0; key_token < token_count; ++key_token) {
      const float exponent = expf(probability_rows[query_token][key_token] - largest_score);
      probability_rows[query_token][key_token] = exponent;
      exponent_sum += exponent;
    }
    for (int key_token = 0; key_token < token_count; ++key_token) {
      const float probability = probability_rows[query_token][key_token] / exponent_sum;
      probability_rows[query_token][key_token] = probability;
      probabilities[(head_first_row + query_token) * token_count + key_token] = probability;
    }
  }

  // 4. The value back to float in the query's place, which step 2 was the last to read; then the output.
  for (int token = 0; token < token_count; ++token) {
    const std::size_t row = head_first_row + token;
    query_or_value_rows[token][column] = static_cast<float>(value_8bit[row * head_size + column]) * value_scales[row];
  }
  __syncthreads();
  for (int token = 0; token < token_count; ++token) {
    float sum = 0.0f;
    for (int key_token = 0; key_token < token_count; ++key_token) sum += probability_rows[token][key_token] * query_or_value_rows[key_token][column];
    const std::size_t output_index = (static_cast<std::size_t>(setting) * token_count + token) * embedding_dim + static_cast<std::size_t>(head) * head_size + column;
    output[output_index] = __float2bfloat16(sum);
  }
}

/// Writes one (setting, head)'s query, key and value gradients into qkv_grad; one block for each (setting, head), one
/// thread for each of the head's columns.
///
///   qkv_grad                                 {settings, tokens, 3 x heads x head_size}: written, this head's columns
///   output_grad                              {settings, tokens, heads x head_size}
///   probabilities                            {settings, heads, tokens, tokens}: the forward's
///   query_8bit, ..., value_scales            the forward's
///   head_count, token_count                  the sizes
static __global__ void bidirectional_attention_8bit_backward_kernel(nv_bfloat16* qkv_grad, const nv_bfloat16* output_grad, const float* probabilities, const __nv_fp8_e4m3* query_8bit, const __nv_fp8_e4m3* key_8bit, const __nv_fp8_e4m3* value_8bit, const float* query_scales, const float* key_scales, const float* value_scales, int head_count, int token_count) {
  // probabilities_grad = output_grad valueᵀ, value_grad = probabilitiesᵀ output_grad, then
  // scores_grad = probabilities x (probabilities_grad - each row's sum of probabilities x probabilities_grad),
  // query_grad = scores_grad key / sqrt(head_size) and key_grad = scores_gradᵀ query / sqrt(head_size).
  constexpr int max_tokens = bidirectional_attention_8bit_max_tokens;
  constexpr int head_size = ATTENTION_8BIT_HEAD_SIZE;
  __shared__ float first_rows[max_tokens][head_size];  // output_grad first, then the query.
  __shared__ float second_rows[max_tokens][head_size];  // The value first, then the key.
  __shared__ float probability_rows[max_tokens][max_tokens];
  __shared__ float scores_grad_rows[max_tokens][max_tokens];  // probabilities_grad first, then scores_grad.
  const int column = threadIdx.x;
  const std::size_t head_first_row = static_cast<std::size_t>(blockIdx.x) * token_count;
  const int setting = blockIdx.x / head_count;
  const int head = blockIdx.x % head_count;
  const std::size_t embedding_dim = static_cast<std::size_t>(head_count) * head_size;
  const std::size_t head_column = static_cast<std::size_t>(head) * head_size + column;
  const float score_scale = rsqrtf(static_cast<float>(head_size));
  // qkv_grad's row for a token holds the query's columns, then the key's, then the value's.
  const auto make_qkv_grad_index = [&](int token, int part) {
    return (static_cast<std::size_t>(setting) * token_count + token) * 3 * embedding_dim + static_cast<std::size_t>(part) * embedding_dim + head_column;
  };
  constexpr int query_part = 0;
  constexpr int key_part = 1;
  constexpr int value_part = 2;

  // 1. The probabilities, output_grad and the value.
  const int pair_count = token_count * token_count;
  for (int pair = threadIdx.x; pair < pair_count; pair += blockDim.x) probability_rows[pair / token_count][pair % token_count] = probabilities[head_first_row * token_count + pair];
  for (int token = 0; token < token_count; ++token) {
    const std::size_t row = head_first_row + token;
    first_rows[token][column] = __bfloat162float(output_grad[(static_cast<std::size_t>(setting) * token_count + token) * embedding_dim + head_column]);
    second_rows[token][column] = static_cast<float>(value_8bit[row * head_size + column]) * value_scales[row];
  }
  __syncthreads();

  // 2. probabilities_grad, and value_grad.
  for (int pair = threadIdx.x; pair < pair_count; pair += blockDim.x) {
    const int query_token = pair / token_count;
    const int key_token = pair % token_count;
    float sum = 0.0f;
    for (int index = 0; index < head_size; ++index) sum += first_rows[query_token][index] * second_rows[key_token][index];
    scores_grad_rows[query_token][key_token] = sum;
  }
  for (int key_token = 0; key_token < token_count; ++key_token) {
    float sum = 0.0f;
    for (int query_token = 0; query_token < token_count; ++query_token) sum += probability_rows[query_token][key_token] * first_rows[query_token][column];
    qkv_grad[make_qkv_grad_index(key_token, value_part)] = __float2bfloat16(sum);
  }
  __syncthreads();

  // 3. scores_grad, one thread for each row.
  if (column < token_count) {
    const int query_token = column;
    float dot = 0.0f;
    for (int key_token = 0; key_token < token_count; ++key_token) dot += probability_rows[query_token][key_token] * scores_grad_rows[query_token][key_token];
    for (int key_token = 0; key_token < token_count; ++key_token) scores_grad_rows[query_token][key_token] = probability_rows[query_token][key_token] * (scores_grad_rows[query_token][key_token] - dot);
  }

  // 4. The query and the key back to float in output_grad's and the value's places; then query_grad and key_grad.
  for (int token = 0; token < token_count; ++token) {
    const std::size_t row = head_first_row + token;
    const std::size_t value_index = row * head_size + column;
    first_rows[token][column] = static_cast<float>(query_8bit[value_index]) * query_scales[row];
    second_rows[token][column] = static_cast<float>(key_8bit[value_index]) * key_scales[row];
  }
  __syncthreads();
  for (int token = 0; token < token_count; ++token) {
    float query_sum = 0.0f;
    float key_sum = 0.0f;
    for (int other_token = 0; other_token < token_count; ++other_token) {
      query_sum += scores_grad_rows[token][other_token] * second_rows[other_token][column];
      key_sum += scores_grad_rows[other_token][token] * first_rows[other_token][column];
    }
    qkv_grad[make_qkv_grad_index(token, query_part)] = __float2bfloat16(query_sum * score_scale);
    qkv_grad[make_qkv_grad_index(token, key_part)] = __float2bfloat16(key_sum * score_scale);
  }
}

#endif  // BIDIRECTIONAL_ATTENTION_8BIT_CUH
