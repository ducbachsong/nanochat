// linear_8bit.cuh — a linear layer of a bfloat16 model with its three products in 8 bits (FP8 E4M3) on an H100's
// tensor cores.
//
//     tensor                     type in memory                   shape
//     input, input_grad          bfloat16                         {batch_size, seq_len, in_features}
//     weight, weight_grad        bfloat16                         {out_features, in_features}
//     bias, bias_grad            bfloat16                         {out_features}
//     output, output_grad        bfloat16                         {batch_size, seq_len, out_features}
//     the 8-bit copies           E4M3, a float scale per row      Linear8bitScratch's
//     sums                       float                            in registers
#ifndef LINEAR_8BIT_CUH
#define LINEAR_8BIT_CUH

#include "cuda_common.h"             // cudaCheck
#include "../common/tensor.cuh"
#include "round_8bit.cuh"            // the 8-bit copies: round_8bit, ROUND_8BIT_ROW_LENGTH_MULTIPLE
#include "wgmma_matmul_8bit.cuh"     // the products

// ══ main's linear_bf16.cuh, merged here: a linear layer in bfloat16 on an H100's tensor cores, as PyTorch's nn.Linear. ══
// linear_bf16.cuh — a linear layer in bfloat16 on an H100's tensor cores, as PyTorch's nn.Linear.
//
//     tensor                     type in memory   shape
//     input, input_grad          bfloat16         {batch_size, seq_len, in_features}
//     weight, weight_grad        bfloat16         {out_features, in_features}
//     bias, bias_grad            bfloat16         {out_features}
//     output, output_grad        bfloat16         {batch_size, seq_len, out_features}
//     sums                       float            in registers
#ifndef LINEAR_BF16_CUH
#define LINEAR_BF16_CUH

#include "cuda_common.h"             // cudaCheck, HARDWARE_THREADS_PER_WARP
#include "../common/tensor.cuh"
#include "wgmma_matmul.cuh"     // the products

// bias_grad: a block takes LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS neighbouring columns of output_grad and one chunk of
// its rows, its warps sharing the chunk's rows; then warp 0 adds up the warps' sums in order into the chunk's row of
// a scratch, and a second kernel adds the chunks in order onto bias_grad. Fixed for a launch, so the sum's order
// (and its bits) never changes between runs. The chunks spread a column sum over many blocks: one block per 32
// columns (as before) is 24 blocks for 768 columns, on 132 SMs.
#define LINEAR_BF16_BIAS_GRAD_WARPS 8                                                              // warps of a block: each takes every 8th row of the chunk
#define LINEAR_BF16_BIAS_GRAD_THREADS_PER_BLOCK (LINEAR_BF16_BIAS_GRAD_WARPS * HARDWARE_THREADS_PER_WARP)
#define LINEAR_BF16_BIAS_GRAD_COLUMNS_PER_LANE 2                                                   // neighbouring columns a lane reads: one 4-byte bfloat162
#define LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS (LINEAR_BF16_BIAS_GRAD_COLUMNS_PER_LANE * HARDWARE_THREADS_PER_WARP)   // a block's columns
#define LINEAR_BF16_BIAS_GRAD_ROW_CHUNKS 64                                                        // the default chunks of rows (tune_linear_bf16 sweeps it)

// ── forward and backward ──────────────────────────────────────────────────────
template <typename SETTING = WgmmaMatmulBf16Setting<>, typename EPILOGUE = WgmmaMatmulBf16Store>
void linear_bf16_forward(const Tensor& output_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                         const Tensor& bias_tensor, const EPILOGUE& output_epilogue_val = EPILOGUE());
template <typename INPUT_GRAD_SETTING = WgmmaMatmulBf16Setting<>, typename WEIGHT_GRAD_SETTING = WgmmaMatmulBf16Setting<>,
          typename EPILOGUE = WgmmaMatmulBf16Store>
void linear_bf16_backward(const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor, const Tensor& bias_grad_tensor,
                          const Tensor& output_grad_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                          const EPILOGUE& input_grad_epilogue_val = EPILOGUE());

// ── for both, and for linear_8bit.cuh ─────────────────────────────────────────
void linear_bf16_check_forward(const char* name_ptr, const Tensor& output_tensor, const Tensor& input_tensor,
                               const Tensor& weight_tensor, const Tensor& bias_tensor);
void linear_bf16_check_backward(const char* name_ptr, const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor,
                                const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                                const Tensor& input_tensor, const Tensor& weight_tensor);
void linear_bf16_bias_grad(const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                          int row_chunks_val = LINEAR_BF16_BIAS_GRAD_ROW_CHUNKS);

// ══ the code, in the order of the list above ══════════════════════════════════

// ── forward ───────────────────────────────────────────────────────────────────

/// Writes output = input · weightᵀ + bias in bfloat16.
///
///   output_tensor   {..., out_features}
///   input_tensor    {..., in_features}: {batch_size, seq_len, in_features} in GPT-2
///   weight_tensor   {out_features, in_features}
///   bias_tensor     {out_features}, or Tensor() for none (the head)
///   output_epilogue_val   what is done to each pair of output as it is stored (wgmma_matmul_bf16.cuh's); not
///                         given: nothing
template <typename SETTING, typename EPILOGUE>
inline void linear_bf16_forward(const Tensor& output_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                                const Tensor& bias_tensor, const EPILOGUE& output_epilogue_val) {
    // Checks the shapes and types, then the product (wgmma_matmul_bf16), which checks the rest.
    //
    // SETTING: the product's WgmmaMatmulBf16Setting; not given: the defaults.
    // 1. check the tensors; any of them wrong: stop with an error
    linear_bf16_check_forward("linear_bf16_forward", output_tensor, input_tensor, weight_tensor, bias_tensor);

    // 2. output = input · weightᵀ + bias
    wgmma_matmul_bf16<SETTING>(output_tensor, input_tensor, weight_tensor, bias_tensor, false, false, false, output_epilogue_val);
}

// ── backward ──────────────────────────────────────────────────────────────────

/// Works out the gradients of input, weight and bias in bfloat16.
///
///   input_grad_tensor              input's shape
///   weight_grad_tensor             weight's shape
///   bias_grad_tensor               {out_features}, or Tensor() for none
///   output_grad_tensor             the gradient from the layer above
///   input_tensor, weight_tensor    the forward's
///   input_grad_epilogue_val        what is done to each pair of input_grad as it is stored; not given: nothing
template <typename INPUT_GRAD_SETTING, typename WEIGHT_GRAD_SETTING, typename EPILOGUE>
inline void linear_bf16_backward(const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor,
                                 const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                                 const Tensor& input_tensor, const Tensor& weight_tensor,
                                 const EPILOGUE& input_grad_epilogue_val) {
    // Checks the shapes and types, then the two products (each checks the rest) and bias_grad. input_grad is
    // written over; weight_grad and bias_grad are added onto, so they must be 0 before a step's first backward.
    //
    // INPUT_GRAD_SETTING, WEIGHT_GRAD_SETTING: the two products' WgmmaMatmulBf16Setting; not given: the defaults.
    // 1. check the tensors; any of them wrong: stop with an error
    linear_bf16_check_backward("linear_bf16_backward", input_grad_tensor, weight_grad_tensor, bias_grad_tensor,
                               output_grad_tensor, input_tensor, weight_tensor);

    // 2. input_grad = output_grad · weight (weight {out, in} is that product's right turned round);
    //    weight_grad += output_gradᵀ · input (both sit turned round: {rows, out} and {rows, in})
    wgmma_matmul_bf16<INPUT_GRAD_SETTING>(input_grad_tensor, output_grad_tensor, weight_tensor, Tensor(), false, false, true,
                                          input_grad_epilogue_val);
    wgmma_matmul_bf16<WEIGHT_GRAD_SETTING>(weight_grad_tensor, output_grad_tensor, input_tensor, Tensor(), true, true, true);

    // 3. bias_grad += the columns' sums of output_grad
    if (bias_grad_tensor.data_ptr() != nullptr) linear_bf16_bias_grad(bias_grad_tensor, output_grad_tensor);
}

// ── for both, and for linear_8bit.cuh ─────────────────────────────────────────

/// Stops with a message unless a forward's tensors fit.
///
///   name_ptr                                               the caller's name, for the message
///   output_tensor, input_tensor, weight_tensor, bias_tensor   as in linear_bf16_forward
inline void linear_bf16_check_forward(const char* name_ptr, const Tensor& output_tensor, const Tensor& input_tensor,
                                      const Tensor& weight_tensor, const Tensor& bias_tensor) {
    // Input {..., in_features}, output {..., out_features} with the same rows, weight {out_features, in_features},
    // bias {out_features} or none; all bfloat16.
    // 1. shapes: the same rows, the features matching weight
    bool has_bias_val = bias_tensor.data_ptr() != nullptr;
    bool fits_val = input_tensor.dim() >= 1 && weight_tensor.dim() == 2 && output_tensor.dim() == input_tensor.dim() &&
                    input_tensor.size(input_tensor.dim() - 1) == weight_tensor.size(1) &&
                    output_tensor.size(output_tensor.dim() - 1) == weight_tensor.size(0) &&
                    (!has_bias_val || bias_tensor.shape() == Shape({weight_tensor.size(0)}));
    for (int dim_val = 0; fits_val && dim_val < input_tensor.dim() - 1; dim_val++)
        fits_val = output_tensor.size(dim_val) == input_tensor.size(dim_val);
    if (!fits_val) {
        fprintf(stderr, "error: %s needs input {..., in_features}, output {..., out_features} with the same rows, "
                        "weight {out_features, in_features}, bias {out_features} or Tensor()\n", name_ptr);
        exit(EXIT_FAILURE);
    }
    // 2. types: all bfloat16 (float: linear.cuh)
    if (input_tensor.dtype() != DType::BFloat16 || output_tensor.dtype() != DType::BFloat16 ||
        weight_tensor.dtype() != DType::BFloat16 || (has_bias_val && bias_tensor.dtype() != DType::BFloat16)) {
        fprintf(stderr, "error: %s needs output, input, weight and bias all bfloat16; for float, linear.cuh\n", name_ptr);
        exit(EXIT_FAILURE);
    }
}

/// Stops with a message unless a backward's tensors fit.
///
///   name_ptr     the caller's name, for the message
inline void linear_bf16_check_backward(const char* name_ptr, const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor,
                                       const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                                       const Tensor& input_tensor, const Tensor& weight_tensor) {
    // As linear_bf16_check_forward, and each grad its tensor's shape; all bfloat16.
    //
    //   the others   as in linear_bf16_backward
    // 1. shapes: the same rows, the features matching weight, each grad its tensor's shape
    bool has_bias_val = bias_grad_tensor.data_ptr() != nullptr;
    bool fits_val = input_tensor.dim() >= 1 && weight_tensor.dim() == 2 && output_grad_tensor.dim() == input_tensor.dim() &&
                    input_tensor.size(input_tensor.dim() - 1) == weight_tensor.size(1) &&
                    output_grad_tensor.size(output_grad_tensor.dim() - 1) == weight_tensor.size(0) &&
                    input_grad_tensor.shape() == input_tensor.shape() && weight_grad_tensor.shape() == weight_tensor.shape() &&
                    (!has_bias_val || bias_grad_tensor.shape() == Shape({weight_tensor.size(0)}));
    for (int dim_val = 0; fits_val && dim_val < input_tensor.dim() - 1; dim_val++)
        fits_val = output_grad_tensor.size(dim_val) == input_tensor.size(dim_val);
    if (!fits_val) {
        fprintf(stderr, "error: %s needs input and input_grad {..., in_features}, output_grad {..., out_features} with "
                        "the same rows, weight and weight_grad {out_features, in_features}, bias_grad {out_features} "
                        "or Tensor()\n", name_ptr);
        exit(EXIT_FAILURE);
    }
    // 2. types: all bfloat16 (float: linear.cuh)
    if (input_tensor.dtype() != DType::BFloat16 || input_grad_tensor.dtype() != DType::BFloat16 ||
        weight_grad_tensor.dtype() != DType::BFloat16 || output_grad_tensor.dtype() != DType::BFloat16 ||
        weight_tensor.dtype() != DType::BFloat16 || (has_bias_val && bias_grad_tensor.dtype() != DType::BFloat16)) {
        fprintf(stderr, "error: %s needs its tensors all bfloat16; for float, linear.cuh\n", name_ptr);
        exit(EXIT_FAILURE);
    }
}

__global__ void __launch_bounds__(LINEAR_BF16_BIAS_GRAD_THREADS_PER_BLOCK)
linear_bf16_bias_grad_kernel(float* chunk_sums_ptr, const nv_bfloat16* output_grad_ptr, size_t rows_val,
                             size_t out_features_val, size_t rows_per_chunk_val);
__global__ void linear_bf16_bias_grad_sums_kernel(nv_bfloat16* bias_grad_ptr, const float* chunk_sums_ptr, int row_chunks_val,
                                                  size_t out_features_val);

/// Adds output_grad's columns' sums onto bias_grad, the same bits every run.
///
///   bias_grad_tensor     {out_features} bfloat16: added onto
///   output_grad_tensor   {..., out_features} bfloat16
///   row_chunks_val       chunks the rows are cut into, one block row each: at least 1; not given:
///                        LINEAR_BF16_BIAS_GRAD_ROW_CHUNKS
inline void linear_bf16_bias_grad(const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor, int row_chunks_val) {
    // Adds output_grad's columns' sums onto bias_grad: launches linear_bf16_bias_grad_kernel, one block per
    // LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS columns and chunk of rows (row_chunks_val chunks), each block's sums into its
    // chunk's row of a scratch; then linear_bf16_bias_grad_sums_kernel adds the chunks in order onto bias_grad. The
    // block size and the chunks are fixed for a launch, so the order of the sum, and its bits, never change between
    // runs. The scratch, row_chunks x out_features floats, is made the first time and grows with the largest launch.
    // The callers have checked the shapes (out_features even: a lane reads two columns).
    // 1. the sizes and the chunks; the scratch
    if (row_chunks_val < 1) {
        fprintf(stderr, "error: linear_bf16_bias_grad's row_chunks must be 1 or more; got %d\n", row_chunks_val);
        exit(EXIT_FAILURE);
    }
    size_t out_features_val = bias_grad_tensor.numel();
    size_t rows_val = output_grad_tensor.numel() / out_features_val;
    size_t rows_per_chunk_val = CEIL_DIV(rows_val, (size_t)row_chunks_val);
    static Tensor chunk_sums_tensor;
    if ((size_t)chunk_sums_tensor.numel() < (size_t)row_chunks_val * out_features_val)
        chunk_sums_tensor = Tensor::zeros({(size_t)row_chunks_val * out_features_val});
    // 2. each chunk's sums: columns across, chunks down
    dim3 grid_val((unsigned)CEIL_DIV(out_features_val, (size_t)LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS), (unsigned)row_chunks_val);
    linear_bf16_bias_grad_kernel<<<grid_val, LINEAR_BF16_BIAS_GRAD_THREADS_PER_BLOCK>>>(
        chunk_sums_tensor.data(), output_grad_tensor.data_ptr<nv_bfloat16>(), rows_val, out_features_val, rows_per_chunk_val);
    cudaCheck(cudaGetLastError());
    // 3. the chunks in order, onto bias_grad: one thread per column
    linear_bf16_bias_grad_sums_kernel<<<(unsigned)CEIL_DIV(out_features_val, (size_t)LINEAR_BF16_BIAS_GRAD_THREADS_PER_BLOCK),
                                        LINEAR_BF16_BIAS_GRAD_THREADS_PER_BLOCK>>>(
        bias_grad_tensor.data_ptr<nv_bfloat16>(), chunk_sums_tensor.data(), row_chunks_val, out_features_val);
    cudaCheck(cudaGetLastError());
}

/// Works out one chunk's sums of output_grad's columns, in float, with no atomics.
///
///   chunk_sums_ptr               {row_chunks, out_features}: this block's chunk and columns written
///   output_grad_ptr              {rows, out_features}
///   rows_val, out_features_val   output_grad's shape
///   rows_per_chunk_val           rows of a chunk (the last one may have fewer)
__global__ void __launch_bounds__(LINEAR_BF16_BIAS_GRAD_THREADS_PER_BLOCK)
linear_bf16_bias_grad_kernel(float* chunk_sums_ptr, const nv_bfloat16* output_grad_ptr, size_t rows_val,
                             size_t out_features_val, size_t rows_per_chunk_val) {
    // Works out one chunk's sums of LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS columns of output_grad (db = dyᵀ · 1), in
    // float: a lane takes LINEAR_BF16_BIAS_GRAD_COLUMNS_PER_LANE neighbouring columns (one 4-byte read; a warp reads
    // 128 bytes of a row at once), warp w the chunk's rows w, w + LINEAR_BF16_BIAS_GRAD_WARPS, ...; then warp 0 adds
    // the warps' sums in order into the chunk's row of chunk_sums. No atomics.
    __shared__ float2 warp_sums_list[LINEAR_BF16_BIAS_GRAD_WARPS][HARDWARE_THREADS_PER_WARP];
    int lane_index_val = threadIdx.x % HARDWARE_THREADS_PER_WARP;
    int warp_index_val = threadIdx.x / HARDWARE_THREADS_PER_WARP;
    size_t column_index_val = (size_t)blockIdx.x * LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS + LINEAR_BF16_BIAS_GRAD_COLUMNS_PER_LANE * lane_index_val;
    size_t first_row_index_val = (size_t)blockIdx.y * rows_per_chunk_val;
    size_t end_row_index_val = first_row_index_val + rows_per_chunk_val < rows_val ? first_row_index_val + rows_per_chunk_val : rows_val;
    // 1. this warp's rows of the chunk, two neighbouring columns at a time
    float2 sum_val = make_float2(0.0f, 0.0f);
    if (column_index_val < out_features_val)
        for (size_t row_index_val = first_row_index_val + warp_index_val; row_index_val < end_row_index_val;
             row_index_val += LINEAR_BF16_BIAS_GRAD_WARPS) {
            float2 pair_val = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(output_grad_ptr + row_index_val * out_features_val + column_index_val));
            sum_val.x += pair_val.x;
            sum_val.y += pair_val.y;
        }
    warp_sums_list[warp_index_val][lane_index_val] = sum_val;
    __syncthreads();
    // 2. the warps' sums in order, into the chunk's row
    if (warp_index_val == 0 && column_index_val < out_features_val) {
        float2 total_val = make_float2(0.0f, 0.0f);
        for (int other_warp_index_val = 0; other_warp_index_val < LINEAR_BF16_BIAS_GRAD_WARPS; other_warp_index_val++) {
            total_val.x += warp_sums_list[other_warp_index_val][lane_index_val].x;
            total_val.y += warp_sums_list[other_warp_index_val][lane_index_val].y;
        }
        float* row_ptr = chunk_sums_ptr + (size_t)blockIdx.y * out_features_val + column_index_val;
        row_ptr[0] = total_val.x;
        row_ptr[1] = total_val.y;
    }
}

/// Adds the chunks' sums of each column up, in order, in float, then onto bias_grad.
///
///   bias_grad_ptr      {out_features}: added onto
///   chunk_sums_ptr     {row_chunks, out_features}
///   row_chunks_val     the chunks
///   out_features_val   the columns
__global__ void linear_bf16_bias_grad_sums_kernel(nv_bfloat16* bias_grad_ptr, const float* chunk_sums_ptr, int row_chunks_val,
                                                  size_t out_features_val) {
    // Rounded to bfloat16 once: one thread per column.
    size_t column_index_val = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (column_index_val >= out_features_val) return;
    float sum_val = 0.0f;
    for (int chunk_index_val = 0; chunk_index_val < row_chunks_val; chunk_index_val++)
        sum_val += chunk_sums_ptr[(size_t)chunk_index_val * out_features_val + column_index_val];
    bias_grad_ptr[column_index_val] = __float2bfloat16(__bfloat162float(bias_grad_ptr[column_index_val]) + sum_val);
}

#endif // LINEAR_BF16_CUH
// ══ the end of main's linear_bf16.cuh ══


/// The 8-bit copies of one product's two sides, each E4M3 with one float scale per row.
struct Linear8bitProductCopies {
    // The 8-bit copies of one product's two sides: left {rows, k} and right {columns, k}, each E4M3
    // with one float scale per row, as round_8bit writes them and wgmma_matmul_8bit reads them.
    Tensor left_8bit_tensor;             // {rows, k} E4M3
    Tensor left_scales_tensor;           // {rows} float
    Tensor right_8bit_tensor;            // {columns, k} E4M3
    Tensor right_scales_tensor;          // {columns} float

    Linear8bitProductCopies() = default;
    Linear8bitProductCopies(size_t rows_val, size_t columns_val, size_t k_val);
};

/// What the layer's 8-bit copies live in, one set per product: made once for a size, used by every call.
struct Linear8bitScratch {
    // Only used inside a call, so one is enough for all the layers of a model that have the same sizes.
    Linear8bitProductCopies output_copies;        // output:      input {rows, in},        weight {out, in}
    Linear8bitProductCopies input_grad_copies;    // input_grad:  output_grad {rows, out}, weight turned {in, out}
    Linear8bitProductCopies weight_grad_copies;   // weight_grad: output_grad turned {out, rows}, input turned {in, rows}

    Linear8bitScratch() = default;
    Linear8bitScratch(size_t rows_val, size_t in_features_val, size_t out_features_val);
};

// ── forward and backward ──────────────────────────────────────────────────────
template <typename EPILOGUE = WgmmaMatmul8bitStore>
void linear_8bit_forward(const Tensor& output_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                         const Tensor& bias_tensor, const Linear8bitScratch& scratch_val,
                         const EPILOGUE& output_epilogue_val = EPILOGUE());
template <typename EPILOGUE = WgmmaMatmul8bitStore>
void linear_8bit_backward(const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor, const Tensor& bias_grad_tensor,
                          const Tensor& output_grad_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                          const Linear8bitScratch& scratch_val, const EPILOGUE& input_grad_epilogue_val = EPILOGUE());

// ── for both ──────────────────────────────────────────────────────────────────
void linear_8bit_check_sizes(const char* name_ptr, const Tensor& input_tensor, const Tensor& weight_tensor,
                             const Linear8bitScratch& scratch_val);

// ══ the code, in the order of the list above ══════════════════════════════════

// ── the scratch ───────────────────────────────────────────────────────────────

/// Makes one product's 8-bit copies, all 0.
///
///   rows_val, columns_val   left's and right's rows: the product's shape
///   k_val                   the length summed over: a multiple of ROUND_8BIT_ROW_LENGTH_MULTIPLE
inline Linear8bitProductCopies::Linear8bitProductCopies(size_t rows_val, size_t columns_val, size_t k_val) {
    left_8bit_tensor = Tensor::zeros({rows_val, k_val}, DType::E4M3);
    left_scales_tensor = Tensor::zeros({rows_val});
    right_8bit_tensor = Tensor::zeros({columns_val, k_val}, DType::E4M3);
    right_scales_tensor = Tensor::zeros({columns_val});
}

// (rows x out_features + out_features x in_features) + (rows x out_features + in_features x out_features) +
// (out_features x rows + in_features x rows) bytes of E4M3s, and a float per row of each.
/// Makes the copies of the layer's three products, all 0.
///
///   rows_val                            batch_size x seq_len
///   in_features_val, out_features_val   the layer's
inline Linear8bitScratch::Linear8bitScratch(size_t rows_val, size_t in_features_val, size_t out_features_val)
    : output_copies(rows_val, out_features_val, in_features_val),
      input_grad_copies(rows_val, in_features_val, out_features_val),
      weight_grad_copies(out_features_val, in_features_val, rows_val) {}

// ── forward ───────────────────────────────────────────────────────────────────

/// Writes output = input · weightᵀ + bias with the product in 8 bits.
///
///   output_tensor   {..., out_features} bfloat16: written over
///   input_tensor    {..., in_features} bfloat16: {batch_size, seq_len, in_features} in GPT-2
///   weight_tensor   {out_features, in_features} bfloat16
///   bias_tensor     {out_features} bfloat16, or Tensor() for none (the head)
///   scratch_val     made for these sizes: its output_copies are written
///   output_epilogue_val   what is done to each pair of output as it is stored (wgmma_matmul_8bit.cuh's); not
///                         given: nothing
template <typename EPILOGUE>
inline void linear_8bit_forward(const Tensor& output_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                                const Tensor& bias_tensor, const Linear8bitScratch& scratch_val,
                                const EPILOGUE& output_epilogue_val) {
    // Checks, rounds input and weight to E4M3 (both sit k next to each other already), then wgmma_matmul_8bit.
    // 1. check the tensors and the scratch; any of them wrong: stop with an error
    linear_bf16_check_forward("linear_8bit_forward", output_tensor, input_tensor, weight_tensor, bias_tensor);
    linear_8bit_check_sizes("linear_8bit_forward", input_tensor, weight_tensor, scratch_val);
    size_t out_features_val = weight_tensor.size(0);
    size_t rows_val = input_tensor.numel() / weight_tensor.size(1);

    // 2. the 8-bit copies: input {rows, in} and weight {out, in}
    const Linear8bitProductCopies& copies_val = scratch_val.output_copies;
    round_8bit(copies_val.left_8bit_tensor, copies_val.left_scales_tensor, input_tensor);
    round_8bit(copies_val.right_8bit_tensor, copies_val.right_scales_tensor, weight_tensor);

    // 3. output = input · weightᵀ + bias, output seen as {rows, out_features} as its left copy is
    wgmma_matmul_8bit(output_tensor.view({rows_val, out_features_val}), copies_val.left_8bit_tensor, copies_val.left_scales_tensor,
                      copies_val.right_8bit_tensor, copies_val.right_scales_tensor, bias_tensor, false, output_epilogue_val);
}

// ── backward ──────────────────────────────────────────────────────────────────

/// Works out the gradients of input, weight and bias with the two products in 8 bits.
///
///   input_grad_tensor              input's shape, bfloat16
///   weight_grad_tensor             weight's shape, bfloat16
///   bias_grad_tensor               {out_features} bfloat16, or Tensor() for none
///   output_grad_tensor             the gradient from the layer above, bfloat16
///   input_tensor, weight_tensor    the forward's
///   scratch_val                    made for these sizes: its input_grad_copies and weight_grad_copies are written
///   input_grad_epilogue_val        what is done to each pair of input_grad as it is stored; not given: nothing
template <typename EPILOGUE>
inline void linear_8bit_backward(const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor,
                                 const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                                 const Tensor& input_tensor, const Tensor& weight_tensor,
                                 const Linear8bitScratch& scratch_val, const EPILOGUE& input_grad_epilogue_val) {
    // Checks, rounds each product's sides to E4M3 (weight, output_grad and input turned while rounding where they
    // sit turned round), the two products, then bias_grad in float (linear_bf16_bias_grad). input_grad is written
    // over; weight_grad and bias_grad are added onto, so they must be 0 before a step's first backward.
    // 1. check the tensors and the scratch; any of them wrong: stop with an error
    linear_bf16_check_backward("linear_8bit_backward", input_grad_tensor, weight_grad_tensor, bias_grad_tensor,
                               output_grad_tensor, input_tensor, weight_tensor);
    linear_8bit_check_sizes("linear_8bit_backward", input_tensor, weight_tensor, scratch_val);
    size_t in_features_val = weight_tensor.size(1);
    size_t rows_val = input_tensor.numel() / in_features_val;

    // 2. input_grad = output_grad · weight: output_grad {rows, out} as it sits, weight {out, in} turned to {in, out}
    const Linear8bitProductCopies& input_grad_copies_val = scratch_val.input_grad_copies;
    round_8bit(input_grad_copies_val.left_8bit_tensor, input_grad_copies_val.left_scales_tensor, output_grad_tensor);
    round_8bit(input_grad_copies_val.right_8bit_tensor, input_grad_copies_val.right_scales_tensor, weight_tensor, true);
    wgmma_matmul_8bit(input_grad_tensor.view({rows_val, in_features_val}), input_grad_copies_val.left_8bit_tensor,
                      input_grad_copies_val.left_scales_tensor, input_grad_copies_val.right_8bit_tensor,
                      input_grad_copies_val.right_scales_tensor, Tensor(), false, input_grad_epilogue_val);

    // 3. weight_grad += output_gradᵀ · input: output_grad {rows, out} turned to {out, rows}, input {rows, in}
    //    turned to {in, rows}
    const Linear8bitProductCopies& weight_grad_copies_val = scratch_val.weight_grad_copies;
    round_8bit(weight_grad_copies_val.left_8bit_tensor, weight_grad_copies_val.left_scales_tensor, output_grad_tensor, true);
    round_8bit(weight_grad_copies_val.right_8bit_tensor, weight_grad_copies_val.right_scales_tensor, input_tensor, true);
    wgmma_matmul_8bit(weight_grad_tensor, weight_grad_copies_val.left_8bit_tensor, weight_grad_copies_val.left_scales_tensor,
                      weight_grad_copies_val.right_8bit_tensor, weight_grad_copies_val.right_scales_tensor, Tensor(), true);

    // 4. bias_grad += the columns' sums of output_grad, in float from the bfloat16 values (not rounded to 8 bits)
    if (bias_grad_tensor.data_ptr() != nullptr) linear_bf16_bias_grad(bias_grad_tensor, output_grad_tensor);
}

// ── for both ──────────────────────────────────────────────────────────────────

/// Stops with a message unless the layer's sizes fit 8 bits and the scratch was made for them.
///
///   name_ptr                       the caller's name, for the message
///   input_tensor, weight_tensor    the layer's
///   scratch_val                    as in linear_8bit_forward
inline void linear_8bit_check_sizes(const char* name_ptr, const Tensor& input_tensor, const Tensor& weight_tensor,
                                    const Linear8bitScratch& scratch_val) {
    // Rows, in_features and out_features multiples of ROUND_8BIT_ROW_LENGTH_MULTIPLE (each is one product's k),
    // and each of the scratch's copies the shape round_8bit writes for its side. The shapes of the tensors
    // themselves are checked by linear_bf16_check_forward or _check_backward first.
    // 1. the sizes: each a product's k
    size_t in_features_val = weight_tensor.size(1);
    size_t out_features_val = weight_tensor.size(0);
    size_t rows_val = input_tensor.numel() / in_features_val;
    if (rows_val % ROUND_8BIT_ROW_LENGTH_MULTIPLE != 0 || in_features_val % ROUND_8BIT_ROW_LENGTH_MULTIPLE != 0 ||
        out_features_val % ROUND_8BIT_ROW_LENGTH_MULTIPLE != 0) {
        fprintf(stderr, "error: %s needs rows, in_features and out_features multiples of %d (each is the length one "
                        "8-bit product sums over); got %zu, %zu, %zu\n",
                name_ptr, ROUND_8BIT_ROW_LENGTH_MULTIPLE, rows_val, in_features_val, out_features_val);
        exit(EXIT_FAILURE);
    }
    // 2. the scratch: made for these sizes
    const Linear8bitProductCopies* copies_list[3] = {&scratch_val.output_copies, &scratch_val.input_grad_copies,
                                                      &scratch_val.weight_grad_copies};
    size_t shapes_list[3][3] = {{rows_val, out_features_val, in_features_val},    // rows, columns, k of each product
                                {rows_val, in_features_val, out_features_val},
                                {out_features_val, in_features_val, rows_val}};
    bool fits_val = true;
    for (int product_index_val = 0; product_index_val < 3; product_index_val++) {
        const Linear8bitProductCopies& copies_val = *copies_list[product_index_val];
        size_t product_rows_val = shapes_list[product_index_val][0];
        size_t product_columns_val = shapes_list[product_index_val][1];
        size_t product_k_val = shapes_list[product_index_val][2];
        fits_val = fits_val && copies_val.left_8bit_tensor.shape() == Shape({product_rows_val, product_k_val}) &&
                   copies_val.right_8bit_tensor.shape() == Shape({product_columns_val, product_k_val}) &&
                   copies_val.left_scales_tensor.shape() == Shape({product_rows_val}) &&
                   copies_val.right_scales_tensor.shape() == Shape({product_columns_val});
    }
    if (!fits_val) {
        fprintf(stderr, "error: %s's scratch was not made for rows %zu, in_features %zu, out_features %zu: make it "
                        "with Linear8bitScratch(rows, in_features, out_features)\n",
                name_ptr, rows_val, in_features_val, out_features_val);
        exit(EXIT_FAILURE);
    }
}

#endif // LINEAR_8BIT_CUH
