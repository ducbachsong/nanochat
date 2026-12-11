// WgmmaMatmul8bitStore.cuh — the 8-bit product's plain epilogue, which stores each pair of results as it is.
#ifndef WGMMA_MATMUL_8BIT_STORE_CUH
#define WGMMA_MATMUL_8BIT_STORE_CUH

#include <cstddef>
#include <cuda_runtime.h>              // float2

/// The plain epilogue: each pair of results is stored as it is.
struct WgmmaMatmul8bitStore {
    /// Gives the pair back unchanged.
    ///
    ///   pair_val    two neighbouring results, in float
    ///   index_val   the first one's index in output (unused)
    __device__ __forceinline__ float2 operator()(float2 pair_val, size_t index_val) const { return pair_val; }
};

#endif // WGMMA_MATMUL_8BIT_STORE_CUH
