// GeluBf16BackwardEpilogue.cuh — the epilogue of the second MLP linear's input_grad product: it multiplies each pair
// of gelu_output's gradient by gelu' of the forward's gelu_input, so what is stored is gelu_input's gradient.
//
//     tensor                      type in memory
//     gelu_output_grad (product)  bfloat16
//     gelu_input (the forward's)  bfloat16
#ifndef GELU_BF16_BACKWARD_EPILOGUE_CUH
#define GELU_BF16_BACKWARD_EPILOGUE_CUH

#include <cstddef>
#include <cuda_bf16.h>                 // nv_bfloat16
#include "../kernels/gelu.cuh"             // gelu_slope

/// The backward's epilogue: multiplies gelu_output's gradient by gelu' of the forward's gelu_input.
struct GeluBf16BackwardEpilogue {
    // The backward's epilogue: multiplies each pair of the second linear's input_grad (gelu_output's gradient) by
    // gelu' of the forward's gelu_input at the same index, so what is stored is gelu_input's gradient.
    const nv_bfloat16* gelu_input_ptr;               // the forward's gelu_input: read

    /// Gives the pair, rounded to bfloat16 first, times gelu' of the pair's gelu_input.
    ///
    ///   pair_val   two neighbouring values of gelu_output's gradient, in float
    ///   x_val      the same two of gelu_input, in float
    __device__ __forceinline__ float2 with_side(float2 pair_val, float2 x_val) const {
        // Gives the pair, rounded to bfloat16 first as the unfused path stores gelu_output_grad, times gelu' of the
        // pair's gelu_input.
        float2 output_grad_val = __bfloat1622float2(__floats2bfloat162_rn(pair_val.x, pair_val.y));
        return make_float2(output_grad_val.x * gelu_slope(x_val.x), output_grad_val.y * gelu_slope(x_val.y));
    }

    /// Gives the pair, rounded to bfloat16 first as the unfused path stores gelu_output_grad, times gelu'(gelu_input).
    ///
    ///   pair_val    two neighbouring values of gelu_output's gradient, in float
    ///   index_val   the first one's index in gelu_input and gelu_input_grad
    __device__ __forceinline__ float2 operator()(float2 pair_val, size_t index_val) const {
        return with_side(pair_val, __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(gelu_input_ptr + index_val)));
    }
};

#endif // GELU_BF16_BACKWARD_EPILOGUE_CUH
