// GradNormBf16.cuh — what the norm of the bfloat16 gradients is added up in: the blocks' sums and a counter, on
// a view of a buffer. grad_norm.cuh works the norm out.
//
//     tensor          type in memory   shape
//     block_sums      float            {2, GRAD_NORM_BF16_BLOCKS}
#ifndef GRAD_NORM_BF16_STRUCTURE_CUH
#define GRAD_NORM_BF16_STRUCTURE_CUH

#include <cstdio>
#include <cstdlib>
#include "../kernels/cuda_common.h"            // HARDWARE_MAX_THREADS_PER_BLOCK
#include "../common/tensor.cuh"

#define GRAD_NORM_BF16_BLOCKS 512                                 // blocks in the launch, each writes one block sum: fp32/grad_norm.cuh's, not swept for 8 values yet
#define GRAD_NORM_BF16_THREADS HARDWARE_MAX_THREADS_PER_BLOCK     // the default block size, as fp32/grad_norm.cuh's

class GradNormBf16 {
public:
    // ── making it ───────────────────────────────────────────────────────────────
    explicit GradNormBf16(const Tensor& block_sums_tensor);             // {2, GRAD_NORM_BF16_BLOCKS}: the block sums, then the counter

    // ── the norm ────────────────────────────────────────────────────────────────
    // grad_norm (1 value) = sqrt(grad_norm² + sum of every grad²), grads bfloat16: from 0, once a tensor
    void add(const Tensor& grads_tensor, const Tensor& grad_norm_tensor,
             int threads_per_block_val = GRAD_NORM_BF16_THREADS) const;

private:
    Tensor block_sums_tensor_;           // row 0: each block's sum of squares
    Tensor blocks_done_tensor_;          // row 1, value 0: blocks that have written their sum; 0 between computes
};

/// Makes a GradNormBf16 on a {2, GRAD_NORM_BF16_BLOCKS} float view of a buffer; it allocates nothing.
///
///   block_sums_tensor   row 0: the GRAD_NORM_BF16_BLOCKS block sums; row 1, value 0: the counter, 0 at the start
inline GradNormBf16::GradNormBf16(const Tensor& block_sums_tensor) {
    if (block_sums_tensor.shape() != Shape({2, GRAD_NORM_BF16_BLOCKS}) || block_sums_tensor.dtype() != DType::Float32) {
        fprintf(stderr, "error: GradNormBf16 needs float block sums of shape {2, %d}, but got %zu values\n", GRAD_NORM_BF16_BLOCKS,
                block_sums_tensor.numel());
        exit(EXIT_FAILURE);
    }
    block_sums_tensor_ = block_sums_tensor[0];
    blocks_done_tensor_ = block_sums_tensor[1][0];
}

#endif // GRAD_NORM_BF16_STRUCTURE_CUH
