// token_embedding.cuh: the cost model's first step and its backward. The forward writes each setting's tokens: the
// embedding table's row for each of its token ids, then the summary token. A knob that is a number, such as a size, has
// one token id whatever its value, and its value, normalized to about -1 to 1, is added to its row times a learned
// row of its own in value_weight. Every value of the knob goes through the same two rows, so a value the model never
// trained on still lands between the values beside it. The backward adds the tokens' gradients back up into the
// table's rows, value_weight's rows and the summary token.
//
// Below, tokens is knob_count + 1, the summary token last.
//
//     tensor                                 type in memory   shape
//     token_ids                              int              {settings, knob_count}
//     token_values                           float            {settings, knob_count}
//     embedding_table, its gradient          bfloat16         {vocab_size, embedding_dim}
//     value_weight, its gradient             bfloat16         {vocab_size, embedding_dim}
//     summary_token, its gradient            bfloat16         {1, embedding_dim}
//     tokens, tokens_grad                    bfloat16         {settings, tokens, embedding_dim}
#ifndef TOKEN_EMBEDDING_CUH
#define TOKEN_EMBEDDING_CUH

#include <cstddef>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cuda_common.h"
#include "../common/tensor.cuh"

// The forward's block size: one thread for each value of the tokens.
constexpr int token_embedding_forward_threads_per_block = 256;
// The backward's block size: one block for each row, its threads across the row's values.
constexpr int token_embedding_backward_threads_per_block = 128;

inline void token_embedding_forward(const Tensor& tokens, const Tensor& token_ids, const Tensor& token_values, const Tensor& embedding_table, const Tensor& value_weight, const Tensor& summary_token);
inline void token_embedding_backward(const Tensor& embedding_table_grad, const Tensor& value_weight_grad, const Tensor& summary_token_grad, const Tensor& tokens_grad, const Tensor& token_ids, const Tensor& token_values);
static __global__ void token_embedding_forward_kernel(nv_bfloat16* tokens, const int* token_ids, const float* token_values, const nv_bfloat16* embedding_table, const nv_bfloat16* value_weight, const nv_bfloat16* summary_token, int settings, int knob_count, int embedding_dim);
static __global__ void token_embedding_backward_kernel(nv_bfloat16* embedding_table_grad, nv_bfloat16* value_weight_grad, nv_bfloat16* summary_token_grad, const nv_bfloat16* tokens_grad, const int* token_ids, const float* token_values, int settings, int knob_count, int vocab_size, int embedding_dim);

/// Writes each setting's tokens: the table's row for each of its token ids, in the setting's order, plus the token's
/// value times its row of value_weight, then the summary token.
///
///   tokens            {settings, knob_count + 1, embedding_dim} bfloat16: written
///   token_ids         {settings, knob_count} int
///   token_values      {settings, knob_count} float: a number knob's normalized value, 0 for a knob read by its value
///   embedding_table   {vocab_size, embedding_dim} bfloat16
///   value_weight      {vocab_size, embedding_dim} bfloat16
///   summary_token     {1, embedding_dim} bfloat16
inline void token_embedding_forward(const Tensor& tokens, const Tensor& token_ids, const Tensor& token_values, const Tensor& embedding_table, const Tensor& value_weight, const Tensor& summary_token) {
  const std::size_t settings = token_ids.size(0);
  const std::size_t knob_count = token_ids.size(1);
  const std::size_t embedding_dim = embedding_table.size(1);
  const std::size_t value_count = tokens.numel();
  const std::size_t threads_per_block = token_embedding_forward_threads_per_block;
  const int blocks = static_cast<int>(CEIL_DIV(value_count, threads_per_block));
  nv_bfloat16* tokens_data = tokens.data_ptr<nv_bfloat16>();
  const int* token_ids_data = token_ids.data_ptr<int>();
  const float* token_values_data = token_values.data();
  const nv_bfloat16* embedding_table_data = embedding_table.data_ptr<nv_bfloat16>();
  const nv_bfloat16* value_weight_data = value_weight.data_ptr<nv_bfloat16>();
  const nv_bfloat16* summary_token_data = summary_token.data_ptr<nv_bfloat16>();
  token_embedding_forward_kernel<<<blocks, token_embedding_forward_threads_per_block>>>(tokens_data, token_ids_data, token_values_data, embedding_table_data, value_weight_data, summary_token_data, static_cast<int>(settings), static_cast<int>(knob_count), static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes the gradients of the table, value_weight and the summary token from the tokens' gradients: each table row's
/// is the sum of the gradients of every token that copied it, and each value_weight row's the same sum with each
/// token's gradient times its value. The gradients are written over, not added onto.
///
///   embedding_table_grad   {vocab_size, embedding_dim} bfloat16: written
///   value_weight_grad      {vocab_size, embedding_dim} bfloat16: written
///   summary_token_grad     {1, embedding_dim} bfloat16: written
///   tokens_grad            {settings, knob_count + 1, embedding_dim} bfloat16
///   token_ids              {settings, knob_count} int: the forward's
///   token_values           {settings, knob_count} float: the forward's
inline void token_embedding_backward(const Tensor& embedding_table_grad, const Tensor& value_weight_grad, const Tensor& summary_token_grad, const Tensor& tokens_grad, const Tensor& token_ids, const Tensor& token_values) {
  const std::size_t settings = token_ids.size(0);
  const std::size_t knob_count = token_ids.size(1);
  const std::size_t vocab_size = embedding_table_grad.size(0);
  const std::size_t embedding_dim = embedding_table_grad.size(1);
  // One block for each row of the table, and one more for the summary token.
  const int blocks = static_cast<int>(vocab_size) + 1;
  nv_bfloat16* embedding_table_grad_data = embedding_table_grad.data_ptr<nv_bfloat16>();
  nv_bfloat16* value_weight_grad_data = value_weight_grad.data_ptr<nv_bfloat16>();
  nv_bfloat16* summary_token_grad_data = summary_token_grad.data_ptr<nv_bfloat16>();
  const nv_bfloat16* tokens_grad_data = tokens_grad.data_ptr<nv_bfloat16>();
  const int* token_ids_data = token_ids.data_ptr<int>();
  const float* token_values_data = token_values.data();
  token_embedding_backward_kernel<<<blocks, token_embedding_backward_threads_per_block>>>(embedding_table_grad_data, value_weight_grad_data, summary_token_grad_data, tokens_grad_data, token_ids_data, token_values_data, static_cast<int>(settings), static_cast<int>(knob_count), static_cast<int>(vocab_size), static_cast<int>(embedding_dim));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes one value of the tokens: from the summary token, or from the table plus the token's value times its row of
/// value_weight; one thread for each value.
///
///   tokens            {settings, knob_count + 1, embedding_dim}: written
///   token_ids         {settings, knob_count}
///   token_values      {settings, knob_count}
///   embedding_table   {vocab_size, embedding_dim}
///   value_weight      {vocab_size, embedding_dim}
///   summary_token     {embedding_dim}
///   settings, knob_count, embedding_dim   the sizes
static __global__ void token_embedding_forward_kernel(nv_bfloat16* tokens, const int* token_ids, const float* token_values, const nv_bfloat16* embedding_table, const nv_bfloat16* value_weight, const nv_bfloat16* summary_token, int settings, int knob_count, int embedding_dim) {
  const int token_count = knob_count + 1;
  const std::size_t value_count = static_cast<std::size_t>(settings) * token_count * embedding_dim;
  const std::size_t value_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (value_index >= value_count) return;
  const int column = static_cast<int>(value_index % embedding_dim);
  const std::size_t token_index = value_index / embedding_dim;
  const int token = static_cast<int>(token_index % token_count);
  const std::size_t setting = token_index / token_count;
  if (token == knob_count) {
    tokens[value_index] = summary_token[column];
    return;
  }
  // No two knobs share a token id, so the row already says which knob the token is: the tokens need no position.
  const std::size_t knob_index = setting * knob_count + token;
  const int token_id = token_ids[knob_index];
  const std::size_t row_index = static_cast<std::size_t>(token_id) * embedding_dim + column;
  const float table_value = __bfloat162float(embedding_table[row_index]);
  const float weight = __bfloat162float(value_weight[row_index]);
  // A knob read by its value has value 0, so its token is its table row alone.
  const float token_value = token_values[knob_index];
  tokens[value_index] = __float2bfloat16(table_value + token_value * weight);
}

/// Adds up one row's gradients: a row of the table and the same row of value_weight, or the summary token after the
/// table's last row; one block for each.
///
///   embedding_table_grad   {vocab_size, embedding_dim}: written
///   value_weight_grad      {vocab_size, embedding_dim}: written
///   summary_token_grad     {embedding_dim}: written
///   tokens_grad            {settings, knob_count + 1, embedding_dim}
///   token_ids              {settings, knob_count}
///   token_values           {settings, knob_count}
///   settings, knob_count, vocab_size, embedding_dim   the sizes
static __global__ void token_embedding_backward_kernel(nv_bfloat16* embedding_table_grad, nv_bfloat16* value_weight_grad, nv_bfloat16* summary_token_grad, const nv_bfloat16* tokens_grad, const int* token_ids, const float* token_values, int settings, int knob_count, int vocab_size, int embedding_dim) {
  // Each thread adds up its values over the settings in a fixed order, with no atomics, so the same tokens give the
  // same gradient to the last bit.
  const int row = blockIdx.x;
  const int token_count = knob_count + 1;
  const bool is_summary_row = row == vocab_size;
  for (int column = threadIdx.x; column < embedding_dim; column += blockDim.x) {
    float gradient_sum = 0.0f;
    float value_gradient_sum = 0.0f;
    for (int setting = 0; setting < settings; ++setting) {
      const std::size_t setting_first_token = static_cast<std::size_t>(setting) * token_count;
      if (is_summary_row) {
        const std::size_t value_index = (setting_first_token + knob_count) * embedding_dim + column;
        gradient_sum += __bfloat162float(tokens_grad[value_index]);
        continue;
      }
      for (int knob = 0; knob < knob_count; ++knob) {
        const std::size_t knob_index = static_cast<std::size_t>(setting) * knob_count + knob;
        const int token_id = token_ids[knob_index];
        if (token_id != row) continue;
        const std::size_t value_index = (setting_first_token + knob) * embedding_dim + column;
        const float token_gradient = __bfloat162float(tokens_grad[value_index]);
        const float token_value = token_values[knob_index];
        gradient_sum += token_gradient;
        value_gradient_sum += token_gradient * token_value;
      }
    }
    const nv_bfloat16 gradient = __float2bfloat16(gradient_sum);
    if (is_summary_row) {
      summary_token_grad[column] = gradient;
      continue;
    }
    const std::size_t row_index = static_cast<std::size_t>(row) * embedding_dim + column;
    embedding_table_grad[row_index] = gradient;
    value_weight_grad[row_index] = __float2bfloat16(value_gradient_sum);
  }
}

#endif  // TOKEN_EMBEDDING_CUH
