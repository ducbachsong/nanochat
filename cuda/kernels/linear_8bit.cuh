// linear_8bit.cuh — a linear layer of a bfloat16 model with its three products in 8 bits (FP8 E4M3) on an H100's
// tensor cores.
//
//     tensor                     type in memory                   shape
//     input, input_grad          bfloat16                         {batch_size, seq_len, in_features}
//     weight, weight_grad        bfloat16                         {out_features, in_features}
//     bias, bias_grad            bfloat16                         {out_features}
//     output, output_grad        bfloat16                         {batch_size, seq_len, out_features}
//     the 8-bit copies           E4M3, a float scale per row      Linear8bitWorkspace's
//     sums                       float                            in registers
#ifndef LINEAR_8BIT_CUH
#define LINEAR_8BIT_CUH

#include "cuda_common.h"             // cudaCheck
#include "../common/tensor.cuh"
#include "round_8bit.cuh"            // the 8-bit copies: round_8bit, ROUND_8BIT_ROW_LENGTH_MULTIPLE
#include "../structures/Linear8bitWorkspace.cuh"   // the 8-bit copies each call rounds into

// ══ wgmma_matmul_8bit.cuh, merged here: the matrix products in 8 bits that the three products below run on. ══════════
// wgmma_matmul_8bit.cuh — matrix products in 8 bits (FP8 E4M3) on an H100's tensor cores, fed by TMA.
//
//     tensor                    type in memory                   shape
//     left, right (bfloat16)    bfloat16                         {rows, sum_length}, {columns, ...}
//     left_8bit, right_8bit     E4M3                             {rows, sum_length},
//                                                                {columns, sum_length}
//     left_scales, right_scales float                            {rows}, {columns}
//     bias                      bfloat16                         {columns}, or none
//     output                    bfloat16                         {rows, columns}
//     sums                      float                            in registers
#ifndef WGMMA_MATMUL_8BIT_CUH
#define WGMMA_MATMUL_8BIT_CUH

#include <cuda.h>                    // CUtensorMap, the TMA tile description (the types only: no -lcuda)
#include <cudaTypedefs.h>            // PFN_cuTensorMapEncodeTiled, to get it from the driver at run time
#include <cuda/barrier>              // cuda::barrier, and the TMA copy into shared memory
#include <cuda_fp8.h>                // FP8 E4M3
#include "cuda_common.h"             // cudaCheck, HARDWARE_THREADS_PER_WARP
#include "../common/tensor.cuh"
#include "round_8bit.cuh"            // the 8-bit copies: ROUND_8BIT_ROW_LENGTH_MULTIPLE
#include "../structures/WgmmaMatmul8bitStore.cuh"

// The squares and steps: our choices. The hardware's numbers (WARPGROUP_*, WGMMA_*, TMA_*) are in cuda_common.h.
// The index math is written for these numbers: change them together with it.
#define WGMMA_MATMUL_8BIT_BLOCK_COLUMNS 64                                                        // columns of output per block: one WGMMA's N (any multiple of 8 to 256)
#define WGMMA_MATMUL_8BIT_BLOCK_K ((int)(HARDWARE_TMA_SWIZZLE_BYTES_PER_ROW / sizeof(__nv_fp8_e4m3)))     // values of k a step loads: one swizzled row, 128
#define WGMMA_MATMUL_8BIT_COLUMN_GROUPS (WGMMA_MATMUL_8BIT_BLOCK_COLUMNS / HARDWARE_WGMMA_GROUP_COLUMNS)   // 8 groups across: 32 sums a thread
#define WGMMA_MATMUL_8BIT_PROMOTION_STEPS 4     // the default: steps the tensor cores add up before their sum moves into float registers; 0: never. 4: as accurate as 1, 2-5% faster (H100 NVL)
static_assert(WGMMA_MATMUL_8BIT_BLOCK_COLUMNS == 64, "wgmma_matmul_8bit_multiply_add is written for m64n64k32: its 32 sums a thread");
static_assert(WGMMA_MATMUL_8BIT_BLOCK_K % HARDWARE_WGMMA_K_E4M3 == 0, "each step is whole WGMMAs");
static_assert(ROUND_8BIT_ROW_LENGTH_MULTIPLE == HARDWARE_TMA_BYTES_PER_CELL, "round_8bit's rows are whole 16-byte pieces, as TMA reads them");

// ── the product ───────────────────────────────────────────────────────────────
template <typename EPILOGUE = WgmmaMatmul8bitStore>
void wgmma_matmul_8bit(const Tensor& output_tensor, const Tensor& left_8bit_tensor, const Tensor& left_scales_tensor,
                      const Tensor& right_8bit_tensor, const Tensor& right_scales_tensor,
                      const Tensor& bias_tensor = Tensor(), bool add_onto_val = false,
                      const EPILOGUE& epilogue_val = EPILOGUE(), int promotion_steps_val = WGMMA_MATMUL_8BIT_PROMOTION_STEPS);

// ── for it ────────────────────────────────────────────────────────────────────
CUtensorMap wgmma_matmul_8bit_tensor_map(const void* matrix_ptr, size_t matrix_rows_val, size_t matrix_bytes_per_row_val,
                                unsigned box_rows_val);
void wgmma_matmul_8bit_check_shapes(const Tensor& output_tensor, const Tensor& left_8bit_tensor, const Tensor& left_scales_tensor,
                           const Tensor& right_8bit_tensor, const Tensor& right_scales_tensor, const Tensor& bias_tensor);

// ══ the code, in the order of the list above ══════════════════════════════════

// ── the product ───────────────────────────────────────────────────────────────

using WgmmaMatmul8bitBarrier = cuda::barrier<cuda::thread_scope_block>;

template <typename EPILOGUE = WgmmaMatmul8bitStore>
__global__ void __launch_bounds__(HARDWARE_WARPGROUP_THREADS)
wgmma_matmul_8bit_kernel(const __grid_constant__ CUtensorMap left_map_val, const __grid_constant__ CUtensorMap right_map_val,
                        nv_bfloat16* output_ptr, const float* left_scales_ptr, const float* right_scales_ptr,
                        const nv_bfloat16* bias_ptr, int rows_val, int columns_val, int sum_length_val, bool add_onto_val,
                        EPILOGUE epilogue_val, int promotion_steps_val);
__device__ __forceinline__ uint64_t wgmma_matmul_8bit_descriptor(const uint8_t* tile_ptr);
__device__ __forceinline__ void wgmma_matmul_8bit_multiply_add(float (&sums_list)[WGMMA_MATMUL_8BIT_COLUMN_GROUPS][HARDWARE_WGMMA_C_VALUES_PER_THREAD_PER_GROUP],
                                               const uint8_t* left_tile_ptr, const uint8_t* right_tile_ptr,
                                               int add_onto_sums_val);

/// Writes output = left_scale · right_scale · (left_8bit · right_8bitᵀ) (+ bias) (+ output).
///
///   output_tensor                           {..., columns} bfloat16: written over, or added onto
///   left_8bit_tensor, left_scales_tensor    round_8bit's of left {..., sum_length}: x in a linear layer
///   right_8bit_tensor, right_scales_tensor  round_8bit's of right {columns, sum_length}: W
///   bias_tensor                             {columns} bfloat16, or Tensor() for none
///   add_onto_val                            true: added onto what output holds; false: written over
///   epilogue_val                            what is done to each pair of results as it is stored; not given:
///                                           WgmmaMatmul8bitStore, nothing
///   promotion_steps_val                     every how many steps (WGMMA_MATMUL_8BIT_BLOCK_K values of k each) the
///                                           tensor cores' sum moves into float registers; 0: never. Not given:
///                                           WGMMA_MATMUL_8BIT_PROMOTION_STEPS
template <typename EPILOGUE>
inline void wgmma_matmul_8bit(const Tensor& output_tensor, const Tensor& left_8bit_tensor, const Tensor& left_scales_tensor,
                             const Tensor& right_8bit_tensor, const Tensor& right_scales_tensor,
                             const Tensor& bias_tensor, bool add_onto_val, const EPILOGUE& epilogue_val,
                             int promotion_steps_val) {
    // Checks, describes left_8bit's and right_8bit's tiles for TMA, then launches wgmma_matmul_8bit_kernel, one
    // block per square of output, as one line of blocks.
    //
    // sum_length must be a multiple of 16 and columns of 8; output bfloat16.
    // 1. check the tensors and the promotion; any of them wrong: stop with an error
    wgmma_matmul_8bit_check_shapes(output_tensor, left_8bit_tensor, left_scales_tensor, right_8bit_tensor, right_scales_tensor,
                          bias_tensor);
    if (promotion_steps_val < 0) {
        fprintf(stderr, "error: wgmma_matmul_8bit's promotion_steps must be 0 (never) or more; got %d\n", promotion_steps_val);
        exit(EXIT_FAILURE);
    }

    // 2. the sizes, and TMA's description of left_8bit's and right_8bit's tiles (one byte a value)
    size_t sum_length_val = left_8bit_tensor.size(left_8bit_tensor.dim() - 1);
    size_t rows_val = left_8bit_tensor.numel() / sum_length_val;
    size_t columns_val = right_8bit_tensor.size(0);
    CUtensorMap left_map_val = wgmma_matmul_8bit_tensor_map(left_8bit_tensor.data_ptr(), rows_val, sum_length_val, HARDWARE_WGMMA_M);
    CUtensorMap right_map_val = wgmma_matmul_8bit_tensor_map(right_8bit_tensor.data_ptr(), columns_val, sum_length_val, WGMMA_MATMUL_8BIT_BLOCK_COLUMNS);

    // 3. launch: squares across and down, rounded up, as one line of blocks
    size_t total_block_columns_val = CEIL_DIV(columns_val, (size_t)WGMMA_MATMUL_8BIT_BLOCK_COLUMNS);
    size_t total_block_rows_val = CEIL_DIV(rows_val, (size_t)HARDWARE_WGMMA_M);
    unsigned total_blocks_val = (unsigned)(total_block_columns_val * total_block_rows_val);
    wgmma_matmul_8bit_kernel<EPILOGUE><<<total_blocks_val, HARDWARE_WARPGROUP_THREADS>>>(
        left_map_val, right_map_val, output_tensor.data_ptr<nv_bfloat16>(), left_scales_tensor.data(),
        right_scales_tensor.data(), bias_tensor.data_ptr() != nullptr ? bias_tensor.data_ptr<nv_bfloat16>() : nullptr,
        (int)rows_val, (int)columns_val, (int)sum_length_val, add_onto_val, epilogue_val, promotion_steps_val);
    cudaCheck(cudaGetLastError());
}

/// Works out one square of output with one warpgroup.
///
///   left_map_val, right_map_val                TMA's descriptions of left_8bit's and right_8bit's tiles
///   output_ptr, left_scales_ptr, right_scales_ptr, bias_ptr   as in wgmma_matmul_8bit; bias nullptr for none
///   rows_val, columns_val, sum_length_val      the shapes
///   add_onto_val, epilogue_val                 as in wgmma_matmul_8bit
///   promotion_steps_val                        as in wgmma_matmul_8bit: 0 never, else every that many steps
template <typename EPILOGUE>
__global__ void __launch_bounds__(HARDWARE_WARPGROUP_THREADS)
wgmma_matmul_8bit_kernel(const __grid_constant__ CUtensorMap left_map_val, const __grid_constant__ CUtensorMap right_map_val,
                        nv_bfloat16* output_ptr, const float* left_scales_ptr, const float* right_scales_ptr,
                        const nv_bfloat16* bias_ptr, int rows_val, int columns_val, int sum_length_val, bool add_onto_val,
                        EPILOGUE epilogue_val, int promotion_steps_val) {
    // Step by step, TMA brings a tile of left_8bit and of right_8bit into shared memory, then the E4M3 tensor
    // cores add their product into the sums in registers; at the end each sum is times its row's and column's
    // scales.
    namespace cde = cuda::device::experimental;
    // this step's tiles, in TMA's swizzled layout (on a 1024-byte atom), and the barrier that says they arrived
    __shared__ alignas(HARDWARE_TMA_SWIZZLE_BYTES_PER_ATOM) uint8_t left_tile_list[HARDWARE_WGMMA_M * WGMMA_MATMUL_8BIT_BLOCK_K];
    __shared__ alignas(HARDWARE_TMA_SWIZZLE_BYTES_PER_ATOM) uint8_t right_tile_list[WGMMA_MATMUL_8BIT_BLOCK_COLUMNS * WGMMA_MATMUL_8BIT_BLOCK_K];
#pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ WgmmaMatmul8bitBarrier tiles_barrier_val;

    // 1. the block's square, from its number: squares row after row; and the barrier, by one thread
    int total_block_columns_val = CEIL_DIV(columns_val, WGMMA_MATMUL_8BIT_BLOCK_COLUMNS);
    int block_row_index_val = blockIdx.x / total_block_columns_val;
    int block_column_index_val = blockIdx.x % total_block_columns_val;
    int block_first_row_index_val = block_row_index_val * HARDWARE_WGMMA_M;
    int block_first_column_index_val = block_column_index_val * WGMMA_MATMUL_8BIT_BLOCK_COLUMNS;
    if (threadIdx.x == 0) {
        init(&tiles_barrier_val, blockDim.x);                     // every thread arrives once a step
        cde::fence_proxy_async_shared_cta();                  // the barrier visible to TMA
    }
    __syncthreads();

    // 2. walk the sum: TMA brings the step's tiles, the tensor cores add their product into tensor_sums, and every
    //    promotion_steps steps (and at the end) tensor_sums is added into sums, in float, and starts again from 0
    float sums_list[WGMMA_MATMUL_8BIT_COLUMN_GROUPS][HARDWARE_WGMMA_C_VALUES_PER_THREAD_PER_GROUP] = {};          // this thread's part of the square
    float tensor_sums_list[WGMMA_MATMUL_8BIT_COLUMN_GROUPS][HARDWARE_WGMMA_C_VALUES_PER_THREAD_PER_GROUP] = {};   // the tensor cores' sum since the last move
    int total_steps_val = CEIL_DIV(sum_length_val, WGMMA_MATMUL_8BIT_BLOCK_K);
    for (int step_index_val = 0; step_index_val < total_steps_val; step_index_val++) {
        // which steps start a fresh tensor_sums, and which move it into sums: the same for every thread
        bool start_again_val = promotion_steps_val > 0 ? step_index_val % promotion_steps_val == 0 : step_index_val == 0;
        bool move_val = (promotion_steps_val > 0 && (step_index_val + 1) % promotion_steps_val == 0) ||
                        step_index_val + 1 == total_steps_val;
        // a. one thread asks for both tiles (past the edges TMA gives 0s) and says how many bytes to wait for;
        //    the others arrive; all wait until the bytes are in
        WgmmaMatmul8bitBarrier::arrival_token token_val;
        int step_first_k_index_val = step_index_val * WGMMA_MATMUL_8BIT_BLOCK_K;
        if (threadIdx.x == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(left_tile_list, &left_map_val, step_first_k_index_val,
                                                          block_first_row_index_val, tiles_barrier_val);
            cde::cp_async_bulk_tensor_2d_global_to_shared(right_tile_list, &right_map_val, step_first_k_index_val,
                                                          block_first_column_index_val, tiles_barrier_val);
            token_val = cuda::device::barrier_arrive_tx(tiles_barrier_val, 1, sizeof(left_tile_list) + sizeof(right_tile_list));
        } else {
            token_val = tiles_barrier_val.arrive();
        }
        tiles_barrier_val.wait(std::move(token_val));

        // b. the tensor cores: WGMMA_MATMUL_8BIT_BLOCK_K / HARDWARE_WGMMA_K_E4M3 WGMMAs, each 32 more values (bytes) of k;
        //    the first of a fresh start writes tensor_sums over (adds onto 0) instead of adding onto it
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");          // the sums ready for the tensor cores
#pragma unroll
        for (int k_step_index_val = 0; k_step_index_val < WGMMA_MATMUL_8BIT_BLOCK_K / HARDWARE_WGMMA_K_E4M3; k_step_index_val++)
            wgmma_matmul_8bit_multiply_add(tensor_sums_list, left_tile_list + k_step_index_val * HARDWARE_WGMMA_K_E4M3,
                           right_tile_list + k_step_index_val * HARDWARE_WGMMA_K_E4M3,
                           (k_step_index_val == 0 && start_again_val) ? 0 : 1);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");   // the step's WGMMAs as one group
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");   // ... done

        // c. move the tensor cores' sum into the float sums, when it is time
        if (move_val) {
#pragma unroll
            for (int group_index_val = 0; group_index_val < WGMMA_MATMUL_8BIT_COLUMN_GROUPS; group_index_val++)
#pragma unroll
                for (int c_value_index_val = 0; c_value_index_val < HARDWARE_WGMMA_C_VALUES_PER_THREAD_PER_GROUP; c_value_index_val++)
                    sums_list[group_index_val][c_value_index_val] += tensor_sums_list[group_index_val][c_value_index_val];
        }

        // d. every thread done with the tiles before TMA fills them again
        __syncthreads();
    }

    // 3. output = epilogue(left_scale · right_scale · sums (+ bias)) (+ output), two neighbouring columns at a
    //    time; nothing past the edges
    int warp_index_val = threadIdx.x / HARDWARE_THREADS_PER_WARP;
    int lane_index_val = threadIdx.x % HARDWARE_THREADS_PER_WARP;
    int thread_first_row_index_val = block_first_row_index_val + warp_index_val * HARDWARE_WGMMA_M_PER_WARP + lane_index_val / HARDWARE_WGMMA_THREADS_PER_ROW;
    int thread_pair_column_index_val = HARDWARE_WGMMA_COLUMNS_PER_THREAD * (lane_index_val % HARDWARE_WGMMA_THREADS_PER_ROW);
#pragma unroll
    for (int group_index_val = 0; group_index_val < WGMMA_MATMUL_8BIT_COLUMN_GROUPS; group_index_val++) {
        int column_index_val = block_first_column_index_val + group_index_val * HARDWARE_WGMMA_GROUP_COLUMNS + thread_pair_column_index_val;
        if (column_index_val >= columns_val) continue;       // columns is even, so column + 1 is in too
        float2 right_scales_val = *reinterpret_cast<const float2*>(right_scales_ptr + column_index_val);
        float2 bias_val = bias_ptr != nullptr ? __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(bias_ptr + column_index_val))
                                              : make_float2(0.0f, 0.0f);
#pragma unroll
        for (int thread_row_index_val = 0; thread_row_index_val < HARDWARE_WGMMA_ROWS_PER_THREAD; thread_row_index_val++) {   // rows group and group + 8
            int row_index_val = thread_first_row_index_val + thread_row_index_val * HARDWARE_WGMMA_ROWS_PER_WARP;
            if (row_index_val >= rows_val) continue;
            float left_scale_val = left_scales_ptr[row_index_val];
            size_t output_index_val = (size_t)row_index_val * columns_val + column_index_val;
            nv_bfloat162* output_pair_ptr = reinterpret_cast<nv_bfloat162*>(output_ptr + output_index_val);
            float2 result_val = make_float2(sums_list[group_index_val][HARDWARE_WGMMA_COLUMNS_PER_THREAD * thread_row_index_val] * left_scale_val * right_scales_val.x + bias_val.x,
                                            sums_list[group_index_val][HARDWARE_WGMMA_COLUMNS_PER_THREAD * thread_row_index_val + 1] * left_scale_val * right_scales_val.y + bias_val.y);
            result_val = epilogue_val(result_val, output_index_val);
            if (add_onto_val) {
                float2 old_val = __bfloat1622float2(*output_pair_ptr);
                result_val = make_float2(result_val.x + old_val.x, result_val.y + old_val.y);
            }
            *output_pair_ptr = __floats2bfloat162_rn(result_val.x, result_val.y);
        }
    }
}

/// Gives the WGMMA descriptor of a tile in shared memory, (it counts bytes).
///
///   tile_ptr   the tile's first value to read, in shared memory
__device__ __forceinline__ uint64_t wgmma_matmul_8bit_descriptor(const uint8_t* tile_ptr) {
    // K-major rows of 128 bytes in TMA's 128-byte swizzle, 8-row atoms HARDWARE_TMA_SWIZZLE_BYTES_PER_ATOM apart.
    // Moving 32 values of k is 32 bytes more on the start address.
    uint64_t address_val = (uint64_t)__cvta_generic_to_shared(tile_ptr);
    uint64_t descriptor_val = ((address_val & HARDWARE_WGMMA_DESCRIPTOR_ADDRESS_MASK_BITS) / HARDWARE_WGMMA_DESCRIPTOR_UNIT) << HARDWARE_WGMMA_DESCRIPTOR_ADDRESS_SHIFT;
    descriptor_val |= (uint64_t)(HARDWARE_TMA_BYTES_PER_CELL / HARDWARE_WGMMA_DESCRIPTOR_UNIT) << HARDWARE_WGMMA_DESCRIPTOR_LEADING_SHIFT;
    descriptor_val |= (uint64_t)(HARDWARE_TMA_SWIZZLE_BYTES_PER_ATOM / HARDWARE_WGMMA_DESCRIPTOR_UNIT) << HARDWARE_WGMMA_DESCRIPTOR_STRIDE_SHIFT;
    descriptor_val |= HARDWARE_WGMMA_DESCRIPTOR_SWIZZLE_128 << HARDWARE_WGMMA_DESCRIPTOR_SWIZZLE_SHIFT;
    return descriptor_val;
}

/// Adds left tile · right tileᵀ into sums {64, 64} on the E4M3 tensor cores, for the whole warpgroup.
///
///   sums_list                       this thread's 32 sums, in WGMMA's layout
///   left_tile_ptr, right_tile_ptr   the 32 values of k to use, in the shared memory tiles
///   add_onto_sums_val               1: sums += the product; 0: sums = the product (what sums held is not read)
__device__ __forceinline__ void wgmma_matmul_8bit_multiply_add(float (&sums_list)[WGMMA_MATMUL_8BIT_COLUMN_GROUPS][HARDWARE_WGMMA_C_VALUES_PER_THREAD_PER_GROUP],
                                               const uint8_t* left_tile_ptr, const uint8_t* right_tile_ptr,
                                               int add_onto_sums_val) {
    // sums {64, 64} += left tile {64, 32} · right tile {64, 32}ᵀ on the E4M3 tensor cores, for the whole warpgroup:
    // wgmma.mma_async m64n64k32, E4M3 in, float sums. FP8 takes only K-major tiles (no transpose), read straight
    // from shared memory; asynchronous: done only after wgmma.wait_group.
    uint64_t left_descriptor_val = wgmma_matmul_8bit_descriptor(left_tile_ptr);
    uint64_t right_descriptor_val = wgmma_matmul_8bit_descriptor(right_tile_ptr);
    // scale-d (the predicate p, from add_onto_sums_val): 1 adds onto the sums, 0 writes them over; scale-a, scale-b 1
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1;\n"
        "}\n"
        : "+f"(sums_list[0][0]), "+f"(sums_list[0][1]), "+f"(sums_list[0][2]), "+f"(sums_list[0][3]), "+f"(sums_list[1][0]), "+f"(sums_list[1][1]), "+f"(sums_list[1][2]), "+f"(sums_list[1][3]),
          "+f"(sums_list[2][0]), "+f"(sums_list[2][1]), "+f"(sums_list[2][2]), "+f"(sums_list[2][3]), "+f"(sums_list[3][0]), "+f"(sums_list[3][1]), "+f"(sums_list[3][2]), "+f"(sums_list[3][3]),
          "+f"(sums_list[4][0]), "+f"(sums_list[4][1]), "+f"(sums_list[4][2]), "+f"(sums_list[4][3]), "+f"(sums_list[5][0]), "+f"(sums_list[5][1]), "+f"(sums_list[5][2]), "+f"(sums_list[5][3]),
          "+f"(sums_list[6][0]), "+f"(sums_list[6][1]), "+f"(sums_list[6][2]), "+f"(sums_list[6][3]), "+f"(sums_list[7][0]), "+f"(sums_list[7][1]), "+f"(sums_list[7][2]), "+f"(sums_list[7][3])
        : "l"(left_descriptor_val), "l"(right_descriptor_val), "r"(add_onto_sums_val));
}

// ── for it ────────────────────────────────────────────────────────────────────

/// Gives TMA's description of an E4M3 matrix's tiles.
///
///   matrix_ptr                              its first byte, on a 16-byte piece
///   matrix_rows_val, matrix_bytes_per_row_val   its shape; bytes per row (= values: one E4M3 each) a multiple of 16
///   box_rows_val                            rows of a tile: HARDWARE_WGMMA_M or WGMMA_MATMUL_8BIT_BLOCK_COLUMNS
inline CUtensorMap wgmma_matmul_8bit_tensor_map(const void* matrix_ptr, size_t matrix_rows_val, size_t matrix_bytes_per_row_val,
                                       unsigned box_rows_val) {
    // {matrix_rows, matrix_bytes_per_row} bytes sitting row after row, read in boxes of {box_rows,
    // WGMMA_MATMUL_8BIT_BLOCK_K} written into shared memory in the 128-byte swizzle; past the edges, 0s. Made by
    // the driver's cuTensorMapEncodeTiled, found at run time, so the program needs no -lcuda.
    // 1. the driver's function, found once
    static PFN_cuTensorMapEncodeTiled_v12000 encode_ptr = [] {
        void* function_ptr = nullptr;
        cudaDriverEntryPointQueryResult status_val;
        cudaCheck(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &function_ptr, 12000, cudaEnableDefault, &status_val));
        if (status_val != cudaDriverEntryPointSuccess || function_ptr == nullptr) {
            fprintf(stderr, "error: wgmma_matmul_8bit could not find the driver's cuTensorMapEncodeTiled (a driver for CUDA 12 or later)\n");
            exit(EXIT_FAILURE);
        }
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(function_ptr);
    }();
    // 2. the matrix and its boxes, the fastest-moving dimension first: bytes of a row (k), then rows
    CUtensorMap map_val;
    cuuint64_t sizes_list[2] = {matrix_bytes_per_row_val, matrix_rows_val};
    cuuint64_t row_bytes_list[1] = {matrix_bytes_per_row_val};                         // from one row to the next
    cuuint32_t box_list[2] = {WGMMA_MATMUL_8BIT_BLOCK_K, box_rows_val};
    cuuint32_t element_steps_list[2] = {1, 1};                                         // every value, no gaps
    CUresult result_val = encode_ptr(&map_val, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(matrix_ptr), sizes_list,
                                     row_bytes_list, box_list, element_steps_list, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (result_val != CUDA_SUCCESS) {
        fprintf(stderr, "error: cuTensorMapEncodeTiled gave %d for a {%zu, %zu}-byte matrix at %p\n", (int)result_val,
                matrix_rows_val, matrix_bytes_per_row_val, matrix_ptr);
        exit(EXIT_FAILURE);
    }
    return map_val;
}

/// Stops with a message unless the product's tensors fit.
///
///   output_tensor, left_8bit_tensor, left_scales_tensor, right_8bit_tensor, right_scales_tensor, bias_tensor
///       as in wgmma_matmul_8bit
inline void wgmma_matmul_8bit_check_shapes(const Tensor& output_tensor, const Tensor& left_8bit_tensor, const Tensor& left_scales_tensor,
                                  const Tensor& right_8bit_tensor, const Tensor& right_scales_tensor, const Tensor& bias_tensor) {
    // The shapes at the top of the file, the types, sum_length a multiple of 16 and columns of 8, each tensor
    // starting on a 16-byte piece.
    // 1. shapes: the same rows, the sums' lengths and columns matching right, a scale per row of each
    bool has_bias_val = bias_tensor.data_ptr() != nullptr;
    bool fits_val = left_8bit_tensor.dim() >= 1 && right_8bit_tensor.dim() == 2 &&
                    output_tensor.dim() == left_8bit_tensor.dim() && left_scales_tensor.dim() == left_8bit_tensor.dim() - 1 &&
                    left_8bit_tensor.size(left_8bit_tensor.dim() - 1) == right_8bit_tensor.size(1) &&
                    output_tensor.size(output_tensor.dim() - 1) == right_8bit_tensor.size(0) &&
                    right_scales_tensor.shape() == Shape({right_8bit_tensor.size(0)}) &&
                    (!has_bias_val || bias_tensor.shape() == Shape({right_8bit_tensor.size(0)}));
    for (int dim_val = 0; fits_val && dim_val < left_8bit_tensor.dim() - 1; dim_val++)
        fits_val = output_tensor.size(dim_val) == left_8bit_tensor.size(dim_val) &&
                   left_scales_tensor.size(dim_val) == left_8bit_tensor.size(dim_val);
    if (!fits_val) {
        fprintf(stderr, "error: wgmma_matmul_8bit needs left_8bit {..., sum_length} with left_scales {...}, output {..., "
                        "columns} with the same rows, right_8bit {columns, sum_length} with right_scales {columns}, "
                        "bias {columns} or Tensor()\n");
        exit(EXIT_FAILURE);
    }
    // 2. types: the 8-bit copies E4M3, the scales float, output and bias bfloat16
    if (left_8bit_tensor.dtype() != DType::E4M3 || right_8bit_tensor.dtype() != DType::E4M3 ||
        left_scales_tensor.dtype() != DType::Float32 || right_scales_tensor.dtype() != DType::Float32 ||
        output_tensor.dtype() != DType::BFloat16 || (has_bias_val && bias_tensor.dtype() != DType::BFloat16)) {
        fprintf(stderr, "error: wgmma_matmul_8bit needs left_8bit and right_8bit E4M3 (round_8bit's), the scales float, "
                        "output and bias bfloat16\n");
        exit(EXIT_FAILURE);
    }
    // 3. counts and addresses: rows of whole 16-byte pieces, each tensor starting on one
    size_t sum_length_val = right_8bit_tensor.size(1);
    if (sum_length_val % HARDWARE_TMA_BYTES_PER_CELL != 0 || right_8bit_tensor.size(0) % (HARDWARE_TMA_BYTES_PER_CELL / sizeof(nv_bfloat16)) != 0 ||
        (size_t)output_tensor.data_ptr() % HARDWARE_TMA_BYTES_PER_CELL != 0 || (size_t)left_8bit_tensor.data_ptr() % HARDWARE_TMA_BYTES_PER_CELL != 0 ||
        (size_t)right_8bit_tensor.data_ptr() % HARDWARE_TMA_BYTES_PER_CELL != 0 || (size_t)bias_tensor.data_ptr() % HARDWARE_TMA_BYTES_PER_CELL != 0 ||
        (size_t)right_scales_tensor.data_ptr() % sizeof(float2) != 0) {
        fprintf(stderr, "error: wgmma_matmul_8bit's TMA reads rows of whole %d-byte pieces, so sum_length must be a multiple of %d "
                        "and columns of %zu, every tensor starting on %d bytes; got sum_length %zu, columns %zu\n",
                HARDWARE_TMA_BYTES_PER_CELL, HARDWARE_TMA_BYTES_PER_CELL, HARDWARE_TMA_BYTES_PER_CELL / sizeof(nv_bfloat16), HARDWARE_TMA_BYTES_PER_CELL,
                sum_length_val, right_8bit_tensor.size(0));
        exit(EXIT_FAILURE);
    }
}

#endif // WGMMA_MATMUL_8BIT_CUH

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

// bias_grad: a block takes LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS neighbouring columns of output_grad and one chunk of
// its rows, its warps sharing the chunk's rows; then warp 0 adds up the warps' sums in order into the chunk's row of
// a workspace, and a second kernel adds the chunks in order onto bias_grad. Fixed for a launch, so the sum's order
// (and its bits) never changes between runs. The chunks spread a column sum over many blocks: one block per 32
// columns (as before) is 24 blocks for 768 columns, on 132 SMs.
#define LINEAR_BF16_BIAS_GRAD_WARPS 8                                                              // warps of a block: each takes every 8th row of the chunk
#define LINEAR_BF16_BIAS_GRAD_THREADS_PER_BLOCK (LINEAR_BF16_BIAS_GRAD_WARPS * HARDWARE_THREADS_PER_WARP)
#define LINEAR_BF16_BIAS_GRAD_COLUMNS_PER_LANE 2                                                   // neighbouring columns a lane reads: one 4-byte bfloat162
#define LINEAR_BF16_BIAS_GRAD_BLOCK_COLUMNS (LINEAR_BF16_BIAS_GRAD_COLUMNS_PER_LANE * HARDWARE_THREADS_PER_WARP)   // a block's columns
#define LINEAR_BF16_BIAS_GRAD_ROW_CHUNKS 64                                                        // the default chunks of rows (tune_linear_bf16 sweeps it)

// ── forward and backward ──────────────────────────────────────────────────────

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

// ── backward ──────────────────────────────────────────────────────────────────

// ── for both, and for linear_8bit.cuh ─────────────────────────────────────────

/// Stops with a message unless a forward's tensors fit.
///
///   name_ptr                                               the caller's name, for the message
///   output_tensor, input_tensor, weight_tensor, bias_tensor   as in linear_8bit_forward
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
    //   the others   as in linear_8bit_backward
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
    // chunk's row of a workspace; then linear_bf16_bias_grad_sums_kernel adds the chunks in order onto bias_grad. The
    // block size and the chunks are fixed for a launch, so the order of the sum, and its bits, never change between
    // runs. The workspace, row_chunks x out_features floats, is made the first time and grows with the largest launch.
    // The callers have checked the shapes (out_features even: a lane reads two columns).
    // 1. the sizes and the chunks; the workspace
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


// ── forward and backward ──────────────────────────────────────────────────────
template <typename EPILOGUE = WgmmaMatmul8bitStore>
void linear_8bit_forward(const Tensor& output_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                         const Tensor& bias_tensor, const Linear8bitWorkspace& workspace_val,
                         const EPILOGUE& output_epilogue_val = EPILOGUE());
template <typename EPILOGUE = WgmmaMatmul8bitStore>
void linear_8bit_backward(const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor, const Tensor& bias_grad_tensor,
                          const Tensor& output_grad_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                          const Linear8bitWorkspace& workspace_val, const EPILOGUE& input_grad_epilogue_val = EPILOGUE());

// ── for both ──────────────────────────────────────────────────────────────────
void linear_8bit_check_sizes(const char* name_ptr, const Tensor& input_tensor, const Tensor& weight_tensor,
                             const Linear8bitWorkspace& workspace_val);

// ══ the code, in the order of the list above ══════════════════════════════════

// ── forward ───────────────────────────────────────────────────────────────────

/// Writes output = input · weightᵀ + bias with the product in 8 bits.
///
///   output_tensor   {..., out_features} bfloat16: written over
///   input_tensor    {..., in_features} bfloat16: {batch_size, seq_len, in_features} in GPT-2
///   weight_tensor   {out_features, in_features} bfloat16
///   bias_tensor     {out_features} bfloat16, or Tensor() for none (the head)
///   workspace_val   made for these sizes: its output_copies are written
///   output_epilogue_val   what is done to each pair of output as it is stored (the 8-bit products' above); not
///                         given: nothing
template <typename EPILOGUE>
inline void linear_8bit_forward(const Tensor& output_tensor, const Tensor& input_tensor, const Tensor& weight_tensor,
                                const Tensor& bias_tensor, const Linear8bitWorkspace& workspace_val,
                                const EPILOGUE& output_epilogue_val) {
    // Checks, rounds input and weight to E4M3 (both sit k next to each other already), then wgmma_matmul_8bit.
    // 1. check the tensors and the workspace; any of them wrong: stop with an error
    linear_bf16_check_forward("linear_8bit_forward", output_tensor, input_tensor, weight_tensor, bias_tensor);
    linear_8bit_check_sizes("linear_8bit_forward", input_tensor, weight_tensor, workspace_val);
    size_t out_features_val = weight_tensor.size(0);
    size_t rows_val = input_tensor.numel() / weight_tensor.size(1);

    // 2. the 8-bit copies: input {rows, in} and weight {out, in}
    const Linear8bitProductCopies& copies_val = workspace_val.output_copies;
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
///   workspace_val                  made for these sizes: its input_grad_copies and weight_grad_copies are written
///   input_grad_epilogue_val        what is done to each pair of input_grad as it is stored; not given: nothing
template <typename EPILOGUE>
inline void linear_8bit_backward(const Tensor& input_grad_tensor, const Tensor& weight_grad_tensor,
                                 const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                                 const Tensor& input_tensor, const Tensor& weight_tensor,
                                 const Linear8bitWorkspace& workspace_val, const EPILOGUE& input_grad_epilogue_val) {
    // Checks, rounds each product's sides to E4M3 (weight, output_grad and input turned while rounding where they
    // sit turned round), the two products, then bias_grad in float (linear_bf16_bias_grad). input_grad is written
    // over; weight_grad and bias_grad are added onto, so they must be 0 before a step's first backward.
    // 1. check the tensors and the workspace; any of them wrong: stop with an error
    linear_bf16_check_backward("linear_8bit_backward", input_grad_tensor, weight_grad_tensor, bias_grad_tensor,
                               output_grad_tensor, input_tensor, weight_tensor);
    linear_8bit_check_sizes("linear_8bit_backward", input_tensor, weight_tensor, workspace_val);
    size_t in_features_val = weight_tensor.size(1);
    size_t rows_val = input_tensor.numel() / in_features_val;

    // 2. input_grad = output_grad · weight: output_grad {rows, out} as it sits, weight {out, in} turned to {in, out}
    const Linear8bitProductCopies& input_grad_copies_val = workspace_val.input_grad_copies;
    round_8bit(input_grad_copies_val.left_8bit_tensor, input_grad_copies_val.left_scales_tensor, output_grad_tensor);
    round_8bit(input_grad_copies_val.right_8bit_tensor, input_grad_copies_val.right_scales_tensor, weight_tensor, true);
    wgmma_matmul_8bit(input_grad_tensor.view({rows_val, in_features_val}), input_grad_copies_val.left_8bit_tensor,
                      input_grad_copies_val.left_scales_tensor, input_grad_copies_val.right_8bit_tensor,
                      input_grad_copies_val.right_scales_tensor, Tensor(), false, input_grad_epilogue_val);

    // 3. weight_grad += output_gradᵀ · input: output_grad {rows, out} turned to {out, rows}, input {rows, in}
    //    turned to {in, rows}
    const Linear8bitProductCopies& weight_grad_copies_val = workspace_val.weight_grad_copies;
    round_8bit(weight_grad_copies_val.left_8bit_tensor, weight_grad_copies_val.left_scales_tensor, output_grad_tensor, true);
    round_8bit(weight_grad_copies_val.right_8bit_tensor, weight_grad_copies_val.right_scales_tensor, input_tensor, true);
    wgmma_matmul_8bit(weight_grad_tensor, weight_grad_copies_val.left_8bit_tensor, weight_grad_copies_val.left_scales_tensor,
                      weight_grad_copies_val.right_8bit_tensor, weight_grad_copies_val.right_scales_tensor, Tensor(), true);

    // 4. bias_grad += the columns' sums of output_grad, in float from the bfloat16 values (not rounded to 8 bits)
    if (bias_grad_tensor.data_ptr() != nullptr) linear_bf16_bias_grad(bias_grad_tensor, output_grad_tensor);
}

// ── for both ──────────────────────────────────────────────────────────────────

/// Stops with a message unless the layer's sizes fit 8 bits and the workspace was made for them.
///
///   name_ptr                       the caller's name, for the message
///   input_tensor, weight_tensor    the layer's
///   workspace_val                  as in linear_8bit_forward
inline void linear_8bit_check_sizes(const char* name_ptr, const Tensor& input_tensor, const Tensor& weight_tensor,
                                    const Linear8bitWorkspace& workspace_val) {
    // Rows, in_features and out_features multiples of ROUND_8BIT_ROW_LENGTH_MULTIPLE (each is one product's k),
    // and each of the workspace's copies the shape round_8bit writes for its side. The shapes of the tensors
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
    // 2. the workspace: made for these sizes
    const Linear8bitProductCopies* copies_list[3] = {&workspace_val.output_copies, &workspace_val.input_grad_copies,
                                                      &workspace_val.weight_grad_copies};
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
        fprintf(stderr, "error: %s's workspace was not made for rows %zu, in_features %zu, out_features %zu: make it "
                        "with Linear8bitWorkspace(rows, in_features, out_features)\n",
                name_ptr, rows_val, in_features_val, out_features_val);
        exit(EXIT_FAILURE);
    }
}

#endif // LINEAR_8BIT_CUH
