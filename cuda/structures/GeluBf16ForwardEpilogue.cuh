// GeluBf16ForwardEpilogue.cuh — the epilogue of the first MLP linear's product: it stores gelu of each pair of the
// product's results beside the product itself.
//
//     tensor                    type in memory
//     gelu_input (the product)  bfloat16
//     gelu_output               bfloat16
#ifndef GELU_BF16_FORWARD_EPILOGUE_CUH
#define GELU_BF16_FORWARD_EPILOGUE_CUH

#include <cstddef>
#include <cuda_bf16.h>                 // nv_bfloat16
#include "../kernels/gelu.cuh"             // gelu_value

/// The forward's epilogue: stores gelu of each pair of the linear's results in gelu_output.
struct GeluBf16ForwardEpilogue {
    // At the same index; the pair itself is stored in gelu_input by the product.
    nv_bfloat16* gelu_output_ptr;                    // gelu_input's shape: written

    /// Gives gelu of the pair, rounded to bfloat16 first as gelu_input holds it: what gelu_output gets.
    ///
    ///   pair_val    two neighbouring results of the linear (bias added), in float
    __device__ __forceinline__ float2 side_of(float2 pair_val) const {
        float2 x_val = __bfloat1622float2(__floats2bfloat162_rn(pair_val.x, pair_val.y));
        return make_float2(gelu_value(x_val.x), gelu_value(x_val.y));
    }

    /// Writes gelu of the pair, rounded to bfloat16 first as gelu_input holds it; gives the pair back to be stored.
    ///
    ///   pair_val    two neighbouring results of the linear (bias added), in float
    ///   index_val   the first one's index in gelu_input and gelu_output
    __device__ __forceinline__ float2 operator()(float2 pair_val, size_t index_val) const {
        float2 gelu_val = side_of(pair_val);
        *reinterpret_cast<nv_bfloat162*>(gelu_output_ptr + index_val) = __floats2bfloat162_rn(gelu_val.x, gelu_val.y);
        return pair_val;
    }
};

#endif // GELU_BF16_FORWARD_EPILOGUE_CUH
