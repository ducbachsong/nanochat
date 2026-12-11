// gelu.cuh — GPT-2's tanh GELU and its slope, in float, for one value: what the GELU kernels and their epilogues
// work out.
#ifndef GELU_CUH
#define GELU_CUH

#define GELU_SCALE 0.7978845608f            // sqrt(2 / pi)
#define GELU_CUBE_FACTOR 0.044715f          // how much of x³ goes into s

/// Gives gelu(x) = 0.5 x (1 + tanh(s)), s = sqrt(2 / pi) (x + 0.044715 x³): GPT-2's tanh GELU, in float.
///
///   x_val   one input value
__device__ __forceinline__ float gelu_value(float x_val) {
    float inner_val = GELU_SCALE * (x_val + GELU_CUBE_FACTOR * x_val * x_val * x_val);   // s
    return 0.5f * x_val * (1.0f + tanhf(inner_val));
}

/// Gives gelu'(x), the slope the backward multiplies output_grad by. 1 - tanh² reuses the tanh.
///
///   x_val   one input value
__device__ __forceinline__ float gelu_slope(float x_val) {
    float inner_val = GELU_SCALE * (x_val + GELU_CUBE_FACTOR * x_val * x_val * x_val);              // s
    float tanh_inner_val = tanhf(inner_val);
    float inner_slope_val = GELU_SCALE * (1.0f + 3.0f * GELU_CUBE_FACTOR * x_val * x_val);           // ds / dx
    return 0.5f * (1.0f + tanh_inner_val) + 0.5f * x_val * (1.0f - tanh_inner_val * tanh_inner_val) * inner_slope_val;
}

#endif // GELU_CUH
