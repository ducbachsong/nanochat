// tuner_8bit.cuh — the learned tuner's own kernels, beside main's 8-bit model's: a setting as a set of tokens (no
// order, no padding), attention over the tokens present (a field the setting's kernel does not have is masked: no token
// sees it), the summary token out of the blocks and its gradient back in, the score head, and the ranking loss over each
// group of settings.
//
//     tensor                                       type in memory   shape
//     categorical                                  int              {B, C}: each field's value index (0: unseen, -1: masked)
//     numeric                                      float            {B, N}: each number, scaled
//     value_table                                  bfloat16         {values, D}: every field's values, one after another
//     numeric_directions                           bfloat16         {N, D}: a number times its field's direction
//     summary_token                                bfloat16         {1, D}
//     tokens, tokens_grad                          bfloat16         {B, T, D}: T = C + N + 1, the summary last
//     query, key, value (8-bit)                    E4M3, a scale a row   {B, NH, T, HS}, {B, NH, T}
//     attention probs                              float            {B, NH, T, T}
//     summary, summary_grad                        bfloat16         {B, 1, D}
//     readout_input, readout_hidden                bfloat16         {B, D}: the score head's GELU input and output
//     score_weight, score_bias                     bfloat16         {D}, {8} (value 0 used)
//     scores, scores_grad, labels                  float            {groups x settings a group}
//     losses                                       float            {groups}

#ifndef TUNER_8BIT_CUH
#define TUNER_8BIT_CUH

#include "cuda_common.h"          // cudaCheck, CEIL_DIV, warp_reduce_sum, block_reduce_sum, block_reduce_max
#include "../common/tensor.cuh"
#include "gelu_8bit.cuh"     // gelu_slope: the score head's GELU, the MLP's
#include "attention_8bit.cuh"    // attention_8bit_round_qkv: query, key, value in E4M3, ATTENTION_8BIT_HEAD_SIZE

#define TUNER_THREADS_PER_BLOCK 256                 // the elementwise kernels' block size
#define TUNER_SUM_THREADS_PER_BLOCK 256             // the sums over the batch: one block a row or value, a fixed order
#define TUNER_LOSS_THREADS_PER_BLOCK 256            // the loss: one block a group
#define TUNER_MAX_CATEGORICAL_FIELDS 24             // the field offsets passed by value
#define TUNER_ATTENTION_MAX_TOKENS 36               // a setting's tokens at most: C + N + 1 (the shared dictionary's 33);
                                                    // the backward's shared memory 47 KB, under the 48 KB of static
#define TUNER_ATTENTION_THREADS_PER_BLOCK ATTENTION_8BIT_HEAD_SIZE   // the attention: one thread a head value

/// Where each categorical field's values start in value_table: field f's value v is row offsets[f] + v.
struct TunerFieldOffsets {
    int offsets[TUNER_MAX_CATEGORICAL_FIELDS + 1];   // C + 1 of them: the last is value_table's rows
};

// ── the kernels ───────────────────────────────────────────────────────────────

/// Writes the tokens of each setting, a set: a token a categorical field (its value's embedding, the field's own rows
/// of value_table; 0 for a masked field), a token a number (times its field's direction), the summary token last; no
/// padding, no position.
///
///   tokens_ptr                    {B, T, D}: written, T = C + N + 1
///   categorical_ptr, numeric_ptr  {B, C}, {B, N}
///   value_table_ptr, numeric_directions_ptr, summary_token_ptr   the embeddings
///   offsets_val                   each field's first row of value_table
///   batch_val, seq_len_val, dim_val, categorical_count_val, numeric_count_val   the sizes
__global__ void tuner_encode_kernel(nv_bfloat16* tokens_ptr, const int* categorical_ptr, const float* numeric_ptr,
                                    const nv_bfloat16* value_table_ptr, const nv_bfloat16* numeric_directions_ptr,
                                    const nv_bfloat16* summary_token_ptr, TunerFieldOffsets offsets_val, int batch_val, int seq_len_val,
                                    int dim_val, int categorical_count_val, int numeric_count_val) {
    // One value a thread. A value's embedding row already says which field it is (each field its own rows), and a
    // number's direction which number: the tokens need no position, their order means nothing.
    size_t index_val = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index_val >= (size_t)batch_val * seq_len_val * dim_val) return;
    int d = (int)(index_val % dim_val);
    int t = (int)(index_val / dim_val % seq_len_val);
    int b = (int)(index_val / ((size_t)dim_val * seq_len_val));
    float value_val;
    if (t < categorical_count_val) {
        int value_index_val = categorical_ptr[(size_t)b * categorical_count_val + t];   // -1: masked, attention skips it
        value_val = value_index_val < 0 ? 0.0f : __bfloat162float(value_table_ptr[(size_t)(offsets_val.offsets[t] + value_index_val) * dim_val + d]);
    } else if (t < categorical_count_val + numeric_count_val) {
        int n = t - categorical_count_val;
        value_val = numeric_ptr[(size_t)b * numeric_count_val + n] * __bfloat162float(numeric_directions_ptr[(size_t)n * dim_val + d]);
    } else value_val = __bfloat162float(summary_token_ptr[d]);
    tokens_ptr[index_val] = __float2bfloat16(value_val);
}

/// Writes the embeddings' gradients from the tokens' (written over, not added), one block a row, a fixed order.
///
///   value_table_grad_ptr, numeric_directions_grad_ptr, summary_token_grad_ptr   written
///   tokens_grad_ptr               {B, T, D}
///   categorical_ptr, numeric_ptr  the forward's
///   offsets_val, the sizes        as tuner_encode_kernel's
__global__ void tuner_encode_backward_kernel(nv_bfloat16* value_table_grad_ptr, nv_bfloat16* numeric_directions_grad_ptr,
                                             nv_bfloat16* summary_token_grad_ptr, const nv_bfloat16* tokens_grad_ptr,
                                             const int* categorical_ptr, const float* numeric_ptr, TunerFieldOffsets offsets_val,
                                             int batch_val, int seq_len_val, int dim_val, int categorical_count_val, int numeric_count_val) {
    // Block r is one row of one embedding: value_table's rows, then numeric_directions', then the summary token. Each
    // thread takes values d = threadIdx.x, + blockDim.x, ..., and adds over the batch in order: the same bits every
    // run, no atomics.
    int value_rows_val = offsets_val.offsets[categorical_count_val];
    int row_val = blockIdx.x;
    for (int d = threadIdx.x; d < dim_val; d += blockDim.x) {
        float sum_val = 0.0f;
        auto grad_at = [&](int b, int t) { return __bfloat162float(tokens_grad_ptr[((size_t)b * seq_len_val + t) * dim_val + d]); };
        if (row_val < value_rows_val) {
            int f = 0;
            while (f + 1 < categorical_count_val && offsets_val.offsets[f + 1] <= row_val) f++;
            int value_index_val = row_val - offsets_val.offsets[f];
            for (int b = 0; b < batch_val; b++)
                if (categorical_ptr[(size_t)b * categorical_count_val + f] == value_index_val) sum_val += grad_at(b, f);
            value_table_grad_ptr[(size_t)row_val * dim_val + d] = __float2bfloat16(sum_val);
        } else if (row_val < value_rows_val + numeric_count_val) {
            int n = row_val - value_rows_val;
            for (int b = 0; b < batch_val; b++)
                sum_val += numeric_ptr[(size_t)b * numeric_count_val + n] * grad_at(b, categorical_count_val + n);
            numeric_directions_grad_ptr[(size_t)n * dim_val + d] = __float2bfloat16(sum_val);
        } else {
            for (int b = 0; b < batch_val; b++) sum_val += grad_at(b, seq_len_val - 1);
            summary_token_grad_ptr[d] = __float2bfloat16(sum_val);
        }
    }
}

/// Writes one (setting, head)'s attention, every token seeing every token present (a masked field's token seen by none),
/// from query, key and value in E4M3 (a scale a row), and keeps the probabilities for the backward; one block a
/// (setting, head).
///
///   output_ptr                     {B, T, NH x HS} bfloat16: written, the head's columns
///   probs_ptr                      {B, NH, T, T} float: written (0 at a masked key)
///   query_8bit_ptr, key_8bit_ptr, value_8bit_ptr           {B, NH, T, HS} E4M3
///   query_scales_ptr, key_scales_ptr, value_scales_ptr     {B, NH, T}
///   categorical_ptr                {B, C}: a token t < C with a value index below 0 is masked
///   num_heads_val, seq_len_val, categorical_count_val      NH, T (at most TUNER_ATTENTION_MAX_TOKENS), C
__global__ void tuner_attention_forward_kernel(nv_bfloat16* output_ptr, float* probs_ptr, const __nv_fp8_e4m3* query_8bit_ptr,
                                               const __nv_fp8_e4m3* key_8bit_ptr, const __nv_fp8_e4m3* value_8bit_ptr,
                                               const float* query_scales_ptr, const float* key_scales_ptr, const float* value_scales_ptr,
                                               const int* categorical_ptr, int num_heads_val, int seq_len_val, int categorical_count_val) {
    // softmax(query keyᵀ / sqrt(HS)) value, the sums in float: thread d holds head value d of every token; the T x T
    // scores a pair a thread at a time; the softmax a row a thread, over the keys present. A masked key's probability is
    // 0, so its value reaches no token and the backward (from the kept probabilities) sends it no gradient; the numbers
    // and the summary are never masked, so every row has a key.
    __shared__ float first_list[TUNER_ATTENTION_MAX_TOKENS][ATTENTION_8BIT_HEAD_SIZE];    // query, then value
    __shared__ float second_list[TUNER_ATTENTION_MAX_TOKENS][ATTENTION_8BIT_HEAD_SIZE];   // key
    __shared__ float probs_list[TUNER_ATTENTION_MAX_TOKENS][TUNER_ATTENTION_MAX_TOKENS];
    int T = seq_len_val, d = threadIdx.x;
    size_t head_first_row_val = (size_t)blockIdx.x * T;                  // (batch x NH + head) x T
    int batch_val = blockIdx.x / num_heads_val, head_val = blockIdx.x % num_heads_val;
    size_t dim_val = (size_t)num_heads_val * ATTENTION_8BIT_HEAD_SIZE;
    float inverse_sqrt_val = rsqrtf((float)ATTENTION_8BIT_HEAD_SIZE);
    // 1. query and key back to float
    for (int t = 0; t < T; t++) {
        size_t row_val = head_first_row_val + t;
        first_list[t][d] = (float)query_8bit_ptr[row_val * ATTENTION_8BIT_HEAD_SIZE + d] * query_scales_ptr[row_val];
        second_list[t][d] = (float)key_8bit_ptr[row_val * ATTENTION_8BIT_HEAD_SIZE + d] * key_scales_ptr[row_val];
    }
    __syncthreads();
    // 2. the scores
    for (int pair_val = threadIdx.x; pair_val < T * T; pair_val += blockDim.x) {
        int t = pair_val / T, j = pair_val % T;
        float sum_val = 0.0f;
        for (int k = 0; k < ATTENTION_8BIT_HEAD_SIZE; k++) sum_val += first_list[t][k] * second_list[j][k];
        probs_list[t][j] = sum_val * inverse_sqrt_val;
    }
    __syncthreads();
    // 3. the softmax over the keys present, a row a thread; the probabilities kept
    const int* row_categorical_ptr = categorical_ptr + (size_t)batch_val * categorical_count_val;
    auto masked = [&](int j) { return j < categorical_count_val && row_categorical_ptr[j] < 0; };
    if (d < T) {
        float largest_val = -FLT_MAX, total_val = 0.0f;
        for (int j = 0; j < T; j++)
            if (!masked(j)) largest_val = fmaxf(largest_val, probs_list[d][j]);
        for (int j = 0; j < T; j++) total_val += (probs_list[d][j] = masked(j) ? 0.0f : expf(probs_list[d][j] - largest_val));
        for (int j = 0; j < T; j++) {
            probs_list[d][j] /= total_val;
            probs_ptr[(head_first_row_val + d) * T + j] = probs_list[d][j];
        }
    }
    // 4. value back to float in query's place; the output
    for (int t = 0; t < T; t++) {
        size_t row_val = head_first_row_val + t;
        first_list[t][d] = (float)value_8bit_ptr[row_val * ATTENTION_8BIT_HEAD_SIZE + d] * value_scales_ptr[row_val];
    }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        float sum_val = 0.0f;
        for (int j = 0; j < T; j++) sum_val += probs_list[t][j] * first_list[j][d];
        output_ptr[((size_t)batch_val * T + t) * dim_val + (size_t)head_val * ATTENTION_8BIT_HEAD_SIZE + d] = __float2bfloat16(sum_val);
    }
}

/// Writes qkv_grad (written over) for tuner_attention_forward_kernel's attention; one block a (setting, head).
///
///   qkv_grad_ptr                   {B, T, 3 x NH x HS} bfloat16: written, the head's query, key and value columns
///   output_grad_ptr                {B, T, NH x HS} bfloat16
///   probs_ptr                      the forward's {B, NH, T, T}
///   query_8bit_ptr, ..., value_scales_ptr   the forward's
///   num_heads_val, seq_len_val     NH, T
__global__ void tuner_attention_backward_kernel(nv_bfloat16* qkv_grad_ptr, const nv_bfloat16* output_grad_ptr, const float* probs_ptr,
                                                const __nv_fp8_e4m3* query_8bit_ptr, const __nv_fp8_e4m3* key_8bit_ptr,
                                                const __nv_fp8_e4m3* value_8bit_ptr, const float* query_scales_ptr,
                                                const float* key_scales_ptr, const float* value_scales_ptr, int num_heads_val,
                                                int seq_len_val) {
    // probs_grad = output_grad valueᵀ; value_grad = probsᵀ output_grad; scores_grad = probs (probs_grad - each row's
    // sum of probs x probs_grad); query_grad = scores_grad key / sqrt(HS); key_grad = scores_gradᵀ query / sqrt(HS):
    // the gradient through the rounding taken as 1, as main's 8-bit attention's.
    __shared__ float first_list[TUNER_ATTENTION_MAX_TOKENS][ATTENTION_8BIT_HEAD_SIZE];    // output_grad, then query
    __shared__ float second_list[TUNER_ATTENTION_MAX_TOKENS][ATTENTION_8BIT_HEAD_SIZE];   // value, then key
    __shared__ float probs_list[TUNER_ATTENTION_MAX_TOKENS][TUNER_ATTENTION_MAX_TOKENS];
    __shared__ float scores_grad_list[TUNER_ATTENTION_MAX_TOKENS][TUNER_ATTENTION_MAX_TOKENS];   // probs_grad, then scores_grad
    int T = seq_len_val, d = threadIdx.x;
    size_t head_first_row_val = (size_t)blockIdx.x * T;
    int batch_val = blockIdx.x / num_heads_val, head_val = blockIdx.x % num_heads_val;
    size_t dim_val = (size_t)num_heads_val * ATTENTION_8BIT_HEAD_SIZE;
    size_t head_column_val = (size_t)head_val * ATTENTION_8BIT_HEAD_SIZE + d;
    float inverse_sqrt_val = rsqrtf((float)ATTENTION_8BIT_HEAD_SIZE);
    auto qkv_grad_at = [&](int t, int part_val) -> nv_bfloat16& {        // part 0 query, 1 key, 2 value
        return qkv_grad_ptr[((size_t)batch_val * T + t) * 3 * dim_val + (size_t)part_val * dim_val + head_column_val];
    };
    // 1. the probabilities, output_grad and value
    for (int pair_val = threadIdx.x; pair_val < T * T; pair_val += blockDim.x)
        probs_list[pair_val / T][pair_val % T] = probs_ptr[head_first_row_val * T + pair_val];
    for (int t = 0; t < T; t++) {
        size_t row_val = head_first_row_val + t;
        first_list[t][d] = __bfloat162float(output_grad_ptr[((size_t)batch_val * T + t) * dim_val + head_column_val]);
        second_list[t][d] = (float)value_8bit_ptr[row_val * ATTENTION_8BIT_HEAD_SIZE + d] * value_scales_ptr[row_val];
    }
    __syncthreads();
    // 2. probs_grad; value_grad
    for (int pair_val = threadIdx.x; pair_val < T * T; pair_val += blockDim.x) {
        int t = pair_val / T, j = pair_val % T;
        float sum_val = 0.0f;
        for (int k = 0; k < ATTENTION_8BIT_HEAD_SIZE; k++) sum_val += first_list[t][k] * second_list[j][k];
        scores_grad_list[t][j] = sum_val;
    }
    for (int j = 0; j < T; j++) {
        float sum_val = 0.0f;
        for (int t = 0; t < T; t++) sum_val += probs_list[t][j] * first_list[t][d];
        qkv_grad_at(j, 2) = __float2bfloat16(sum_val);
    }
    __syncthreads();
    // 3. scores_grad, a row a thread
    if (d < T) {
        float dot_val = 0.0f;
        for (int j = 0; j < T; j++) dot_val += probs_list[d][j] * scores_grad_list[d][j];
        for (int j = 0; j < T; j++) scores_grad_list[d][j] = probs_list[d][j] * (scores_grad_list[d][j] - dot_val);
    }
    // 4. query and key back to float in output_grad's and value's places; query_grad and key_grad
    for (int t = 0; t < T; t++) {
        size_t row_val = head_first_row_val + t;
        first_list[t][d] = (float)query_8bit_ptr[row_val * ATTENTION_8BIT_HEAD_SIZE + d] * query_scales_ptr[row_val];
        second_list[t][d] = (float)key_8bit_ptr[row_val * ATTENTION_8BIT_HEAD_SIZE + d] * key_scales_ptr[row_val];
    }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        float query_sum_val = 0.0f, key_sum_val = 0.0f;
        for (int j = 0; j < T; j++) {
            query_sum_val += scores_grad_list[t][j] * second_list[j][d];
            key_sum_val += scores_grad_list[j][t] * first_list[j][d];
        }
        qkv_grad_at(t, 0) = __float2bfloat16(query_sum_val * inverse_sqrt_val);
        qkv_grad_at(t, 1) = __float2bfloat16(key_sum_val * inverse_sqrt_val);
    }
}

/// Copies each setting's last token, the summary, out of the blocks' output.
///
///   summary_ptr   {B, D}: written
///   tokens_ptr    {B, T, D}
///   batch_val, seq_len_val, dim_val   the sizes
__global__ void tuner_take_summary_kernel(nv_bfloat16* summary_ptr, const nv_bfloat16* tokens_ptr, int batch_val, int seq_len_val,
                                          int dim_val) {
    size_t index_val = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index_val >= (size_t)batch_val * dim_val) return;
    size_t b = index_val / dim_val, d = index_val % dim_val;
    summary_ptr[index_val] = tokens_ptr[(b * seq_len_val + seq_len_val - 1) * dim_val + d];
}

/// Writes the blocks' output gradient: the summary's at the last token, 0 at the others.
///
///   tokens_grad_ptr    {B, T, D}: written
///   summary_grad_ptr   {B, D}
///   batch_val, seq_len_val, dim_val   the sizes
__global__ void tuner_put_summary_grad_kernel(nv_bfloat16* tokens_grad_ptr, const nv_bfloat16* summary_grad_ptr, int batch_val,
                                              int seq_len_val, int dim_val) {
    size_t index_val = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index_val >= (size_t)batch_val * seq_len_val * dim_val) return;
    size_t d = index_val % dim_val, t = index_val / dim_val % seq_len_val, b = index_val / ((size_t)dim_val * seq_len_val);
    tokens_grad_ptr[index_val] = t == (size_t)seq_len_val - 1 ? summary_grad_ptr[b * dim_val + d] : __float2bfloat16(0.0f);
}

/// Writes each setting's score: its readout_hidden · score_weight + score_bias, in float; one warp a setting.
///
///   scores_ptr          {B}: written
///   hidden_ptr          {B, D}
///   score_weight_ptr    {D}
///   score_bias_ptr      value 0
///   batch_val, dim_val  the sizes
__global__ void tuner_score_kernel(float* scores_ptr, const nv_bfloat16* hidden_ptr, const nv_bfloat16* score_weight_ptr,
                                   const nv_bfloat16* score_bias_ptr, int batch_val, int dim_val) {
    int lane_index_val = threadIdx.x % HARDWARE_THREADS_PER_WARP;
    int b = (blockIdx.x * blockDim.x + threadIdx.x) / HARDWARE_THREADS_PER_WARP;
    if (b >= batch_val) return;                        // a whole warp leaves together
    float sum_val = 0.0f;
    for (int d = lane_index_val; d < dim_val; d += HARDWARE_THREADS_PER_WARP)
        sum_val += __bfloat162float(hidden_ptr[(size_t)b * dim_val + d]) * __bfloat162float(score_weight_ptr[d]);
    sum_val = warp_reduce_sum(sum_val);
    if (lane_index_val == 0) scores_ptr[b] = sum_val + __bfloat162float(score_bias_ptr[0]);
}

/// Writes the score head's input gradient: scores_grad x score_weight x gelu'(readout_input).
///
///   readout_input_grad_ptr   {B, D}: written
///   scores_grad_ptr          {B}
///   readout_input_ptr        {B, D}: the GELU's input, the forward's
///   score_weight_ptr         {D}
///   batch_val, dim_val       the sizes
__global__ void tuner_score_input_grad_kernel(nv_bfloat16* readout_input_grad_ptr, const float* scores_grad_ptr,
                                              const nv_bfloat16* readout_input_ptr, const nv_bfloat16* score_weight_ptr,
                                              int batch_val, int dim_val) {
    size_t index_val = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index_val >= (size_t)batch_val * dim_val) return;
    size_t b = index_val / dim_val, d = index_val % dim_val;
    float slope_val = gelu_slope(__bfloat162float(readout_input_ptr[index_val]));
    readout_input_grad_ptr[index_val] = __float2bfloat16(scores_grad_ptr[b] * __bfloat162float(score_weight_ptr[d]) * slope_val);
}

/// Writes score_weight's and score_bias's gradients (written over): sums over the batch, one block a value.
///
///   score_weight_grad_ptr    {D}: written
///   score_bias_grad_ptr      {8}: values 0 to 3 written (0 the sum, the rest 0); 4 to 7 left at 0
///   scores_grad_ptr          {B}
///   hidden_ptr               {B, D}: readout_hidden, the forward's
///   batch_val, dim_val       the sizes
__global__ void tuner_score_weight_grad_kernel(nv_bfloat16* score_weight_grad_ptr, nv_bfloat16* score_bias_grad_ptr,
                                               const float* scores_grad_ptr, const nv_bfloat16* hidden_ptr, int batch_val,
                                               int dim_val) {
    // Block d < D: the sum of scores_grad x hidden[:, d]; block D: the sum of scores_grad. Each thread a fixed
    // stride of the batch, then block_reduce_sum: the same bits every run.
    int value_index_val = blockIdx.x;
    float sum_val = 0.0f;
    for (int b = threadIdx.x; b < batch_val; b += blockDim.x)
        sum_val += scores_grad_ptr[b] * (value_index_val < dim_val ? __bfloat162float(hidden_ptr[(size_t)b * dim_val + value_index_val]) : 1.0f);
    sum_val = block_reduce_sum(sum_val);
    if (threadIdx.x == 0) {
        if (value_index_val < dim_val) score_weight_grad_ptr[value_index_val] = __float2bfloat16(sum_val);
        else for (int k = 0; k < 4; k++) score_bias_grad_ptr[k] = __float2bfloat16(k == 0 ? sum_val : 0.0f);
    }
}

/// Writes each group's loss and every score's gradient: ListNet over the group plus a little squared error.
///
///   losses_ptr               {groups}: written
///   scores_grad_ptr          {groups x settings}: written, the mean over the groups' gradient
///   scores_ptr, labels_ptr   {groups x settings}: group-major
///   settings_val             settings a group
///   groups_val               the groups
///   temperature_val          the ranking's softness: 0.05
///   regression_weight_val    the squared error's weight: 0.1
__global__ void tuner_ranking_loss_kernel(float* losses_ptr, float* scores_grad_ptr, const float* scores_ptr, const float* labels_ptr,
                                          int settings_val, int groups_val, float temperature_val, float regression_weight_val) {
    // One block a group. p = softmax(label / temperature), q = softmax(score / temperature):
    //     loss = sum p (log p - log q) + regression_weight x mean (score - label)²
    // the ranking part as KL(p || q), ListNet's -sum p log q less p's own entropy: 0 when the scores rank as the
    // labels do, whatever the group's lines (a step's group repeats lines, so -sum p log q alone never gets near 0)
    //     d loss / d score_i = (q_i - p_i) / temperature + regression_weight x 2 (score_i - label_i) / settings
    // each divided by the groups (the loss is their mean).
    const float* scores_group_ptr = scores_ptr + (size_t)blockIdx.x * settings_val;
    const float* labels_group_ptr = labels_ptr + (size_t)blockIdx.x * settings_val;
    float* grad_group_ptr = scores_grad_ptr + (size_t)blockIdx.x * settings_val;
    // 1. the two softmaxes' largest and their sums of exp
    float label_max_val = -FLT_MAX, score_max_val = -FLT_MAX;
    for (int i = threadIdx.x; i < settings_val; i += blockDim.x) {
        label_max_val = fmaxf(label_max_val, labels_group_ptr[i] / temperature_val);
        score_max_val = fmaxf(score_max_val, scores_group_ptr[i] / temperature_val);
    }
    label_max_val = block_reduce_max(label_max_val);
    score_max_val = block_reduce_max(score_max_val);
    float label_sum_val = 0.0f, score_sum_val = 0.0f;
    for (int i = threadIdx.x; i < settings_val; i += blockDim.x) {
        label_sum_val += expf(labels_group_ptr[i] / temperature_val - label_max_val);
        score_sum_val += expf(scores_group_ptr[i] / temperature_val - score_max_val);
    }
    label_sum_val = block_reduce_sum(label_sum_val);
    score_sum_val = block_reduce_sum(score_sum_val);
    // 2. the loss's two parts and the gradients
    float listwise_val = 0.0f, squared_val = 0.0f;
    float log_score_sum_val = logf(score_sum_val), log_label_sum_val = logf(label_sum_val);
    for (int i = threadIdx.x; i < settings_val; i += blockDim.x) {
        float log_p_val = labels_group_ptr[i] / temperature_val - label_max_val - log_label_sum_val;
        float p_val = expf(log_p_val);
        float log_q_val = scores_group_ptr[i] / temperature_val - score_max_val - log_score_sum_val;
        float difference_val = scores_group_ptr[i] - labels_group_ptr[i];
        listwise_val += p_val * (log_p_val - log_q_val);
        squared_val += difference_val * difference_val;
        grad_group_ptr[i] = ((expf(log_q_val) - p_val) / temperature_val + regression_weight_val * 2.0f * difference_val / settings_val) /
                            groups_val;
    }
    listwise_val = block_reduce_sum(listwise_val);
    squared_val = block_reduce_sum(squared_val);
    if (threadIdx.x == 0) losses_ptr[blockIdx.x] = listwise_val + regression_weight_val * squared_val / settings_val;
}

// ── the launches ──────────────────────────────────────────────────────────────

/// Gives the blocks of TUNER_THREADS_PER_BLOCK for count_val values, one a thread.
///
///   count_val   the values
inline int tuner_blocks(size_t count_val) { return (int)CEIL_DIV(count_val, (size_t)TUNER_THREADS_PER_BLOCK); }

/// Writes attention over the tokens present: query, key and value rounded to E4M3 (main's attention_8bit_round_qkv),
/// then softmax(query keyᵀ / sqrt(HS)) value over every key not masked.
///
///   output                                    {B, T, NH x HS} bfloat16: written
///   probs                                     {B, NH, T, T} float: written, for the backward
///   query_8bit, key_8bit, value_8bit          {B, NH, T, HS} E4M3: written
///   query_scales, key_scales, value_scales    {B, NH, T} float: written
///   qkv                                       {B, T, 3 x NH x HS} bfloat16: the qkv linear's output
///   categorical                               {B, C} int: the masked fields (below 0)
inline void tuner_attention_forward(const Tensor& output, const Tensor& probs, const Tensor& query_8bit, const Tensor& key_8bit,
                                    const Tensor& value_8bit, const Tensor& query_scales, const Tensor& key_scales,
                                    const Tensor& value_scales, const Tensor& qkv, const Tensor& categorical) {
    attention_8bit_round_qkv(query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales, qkv);
    size_t heads_val = query_8bit.size(1), tokens_val = query_8bit.size(2);
    if (tokens_val > TUNER_ATTENTION_MAX_TOKENS || query_8bit.size(3) != ATTENTION_8BIT_HEAD_SIZE) {
        fprintf(stderr, "error: the tuner's attention takes at most %d tokens of heads of %d; got %zu, %zu\n", TUNER_ATTENTION_MAX_TOKENS,
                ATTENTION_8BIT_HEAD_SIZE, tokens_val, query_8bit.size(3));
        exit(EXIT_FAILURE);
    }
    tuner_attention_forward_kernel<<<(unsigned)(query_8bit.size(0) * heads_val), TUNER_ATTENTION_THREADS_PER_BLOCK>>>(
        output.data_ptr<nv_bfloat16>(), probs.data(), reinterpret_cast<const __nv_fp8_e4m3*>(query_8bit.data_ptr()),
        reinterpret_cast<const __nv_fp8_e4m3*>(key_8bit.data_ptr()), reinterpret_cast<const __nv_fp8_e4m3*>(value_8bit.data_ptr()),
        query_scales.data(), key_scales.data(), value_scales.data(), categorical.data_ptr<int>(), (int)heads_val, (int)tokens_val,
        (int)categorical.size(1));
    cudaCheck(cudaGetLastError());
}

/// Writes qkv_grad (written over) for tuner_attention_forward's attention.
///
///   qkv_grad      {B, T, 3 x NH x HS} bfloat16: written
///   output_grad   {B, T, NH x HS} bfloat16
///   probs, query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales   the forward's
inline void tuner_attention_backward(const Tensor& qkv_grad, const Tensor& output_grad, const Tensor& probs, const Tensor& query_8bit,
                                     const Tensor& key_8bit, const Tensor& value_8bit, const Tensor& query_scales,
                                     const Tensor& key_scales, const Tensor& value_scales) {
    size_t heads_val = query_8bit.size(1), tokens_val = query_8bit.size(2);
    tuner_attention_backward_kernel<<<(unsigned)(query_8bit.size(0) * heads_val), TUNER_ATTENTION_THREADS_PER_BLOCK>>>(
        qkv_grad.data_ptr<nv_bfloat16>(), output_grad.data_ptr<nv_bfloat16>(), probs.data(),
        reinterpret_cast<const __nv_fp8_e4m3*>(query_8bit.data_ptr()), reinterpret_cast<const __nv_fp8_e4m3*>(key_8bit.data_ptr()),
        reinterpret_cast<const __nv_fp8_e4m3*>(value_8bit.data_ptr()), query_scales.data(), key_scales.data(), value_scales.data(),
        (int)heads_val, (int)tokens_val);
    cudaCheck(cudaGetLastError());
}

#endif // TUNER_8BIT_CUH
