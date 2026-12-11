// gelu_8bit.cuh — GPT-2's MLP GELU for a bfloat16 model whose linear layers multiply in 8 bits, done inside those
// layers' products.
//
//     tensor                                 type in memory
//     input (the forward's)                  bfloat16
//     gelu_input, gelu_output,
//     gelu_input_grad                        bfloat16
//     output_grad (the backward's)           bfloat16
//     the 8-bit copies                       E4M3, a float scale per row
#ifndef GELU_8BIT_CUH
#define GELU_8BIT_CUH

#include "cuda_common.h"          // cudaCheck
#include "../common/tensor.cuh"
#include "linear_8bit.cuh"           // the two linear layers in 8 bits: linear_8bit_forward, _backward, Linear8bitWorkspace

// ══ main's gelu_bf16.cuh, merged here: GPT-2's MLP GELU in bfloat16, done inside the linear layers around it. ══
// gelu_bf16.cuh — GPT-2's MLP GELU in bfloat16, done inside the linear layers around it.
//
//     tensor                                 type in memory
//     input (the forward's)                  bfloat16
//     gelu_input, gelu_output,
//     gelu_input_grad                        bfloat16
//     output_grad (the backward's)           bfloat16
//     sums                                   float
#ifndef GELU_BF16_CUH
#define GELU_BF16_CUH

#include "cuda_common.h"          // cudaCheck
#include "../common/tensor.cuh"
#include "gelu.cuh"                  // gelu_value, gelu_slope
#include "../structures/GeluBf16ForwardEpilogue.cuh"
#include "../structures/GeluBf16BackwardEpilogue.cuh"

// ── forward and backward ──────────────────────────────────────────────────────

// ── for both, and for 8bit/gelu_8bit.cuh ──────────────────────────────────────
void gelu_bf16_check_beside(const char* name_ptr, const Tensor& beside_tensor, const char* beside_name_ptr,
                            const Tensor& tensor, const char* tensor_name_ptr);

// ══ the code, in the order of the list above ══════════════════════════════════

// ── forward ───────────────────────────────────────────────────────────────────

// ── backward ──────────────────────────────────────────────────────────────────

// ── for both, and for 8bit/gelu_8bit.cuh ──────────────────────────────────────

/// Stops with a message unless a tensor the epilogue reads or writes at the product's indices fits.
///
///   name_ptr                         the caller's name, for the message
///   beside_tensor, beside_name_ptr   the epilogue's tensor, and its name: gelu_output (forward) or gelu_input
///                                    (backward)
///   tensor, tensor_name_ptr          the tensor whose shape it must have, and its name: gelu_input (forward) or
///                                    gelu_output (backward)
inline void gelu_bf16_check_beside(const char* name_ptr, const Tensor& beside_tensor, const char* beside_name_ptr,
                                   const Tensor& tensor, const char* tensor_name_ptr) {
    // The same shape as the product's tensor, bfloat16, starting on a pair of bfloat16s (an epilogue moves two at
    // a time).
    if (beside_tensor.shape() != tensor.shape() || beside_tensor.dtype() != DType::BFloat16 ||
        (size_t)beside_tensor.data_ptr() % sizeof(nv_bfloat162) != 0) {
        fprintf(stderr, "error: %s needs %s bfloat16, the same shape as %s, starting on %zu bytes\n", name_ptr,
                beside_name_ptr, tensor_name_ptr, sizeof(nv_bfloat162));
        exit(EXIT_FAILURE);
    }
}

#endif // GELU_BF16_CUH
// ══ the end of main's gelu_bf16.cuh ══


// ── forward and backward ──────────────────────────────────────────────────────
void gelu_8bit_forward(const Tensor& gelu_input_tensor, const Tensor& gelu_output_tensor, const Tensor& input_tensor,
                       const Tensor& weight_tensor, const Tensor& bias_tensor, const Linear8bitWorkspace& workspace_val);
void gelu_8bit_backward(const Tensor& gelu_input_grad_tensor, const Tensor& weight_grad_tensor,
                        const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                        const Tensor& gelu_output_tensor, const Tensor& weight_tensor, const Tensor& gelu_input_tensor,
                        const Linear8bitWorkspace& workspace_val);

// ══ the code, in the order of the list above ══════════════════════════════════

// ── forward ───────────────────────────────────────────────────────────────────

/// Writes gelu_input = input · weightᵀ + bias (the product in 8 bits) and gelu_output = gelu(gelu_input).
///
///   gelu_input_tensor    {..., out_features} bfloat16: the linear's output, GELU's input; kept for the backward
///   gelu_output_tensor   gelu_input's shape, bfloat16: written
///   input_tensor         {..., in_features} bfloat16
///   weight_tensor        {out_features, in_features} bfloat16
///   bias_tensor          {out_features} bfloat16, or Tensor() for none
///   workspace_val        Linear8bitWorkspace(rows, in_features, out_features): its output_copies are written
inline void gelu_8bit_forward(const Tensor& gelu_input_tensor, const Tensor& gelu_output_tensor, const Tensor& input_tensor,
                              const Tensor& weight_tensor, const Tensor& bias_tensor, const Linear8bitWorkspace& workspace_val) {
    // In one product: checks gelu_output, then linear_8bit_forward with GeluBf16ForwardEpilogue (it checks the
    // rest).
    // 1. check gelu_output beside gelu_input; any of it wrong: stop with an error
    gelu_bf16_check_beside("gelu_8bit_forward", gelu_output_tensor, "gelu_output", gelu_input_tensor, "gelu_input");

    // 2. gelu_input = input · weightᵀ + bias in 8 bits, each pair's gelu into gelu_output as it is stored
    linear_8bit_forward(gelu_input_tensor, input_tensor, weight_tensor, bias_tensor, workspace_val,
                        GeluBf16ForwardEpilogue{gelu_output_tensor.data_ptr<nv_bfloat16>()});
}

// ── backward ──────────────────────────────────────────────────────────────────

/// Works out the backward of the linear after GELU and of GELU itself, the products in 8 bits.
///
///   gelu_input_grad_tensor   gelu_input's shape, bfloat16: written; may be gelu_input itself (each pair is read
///                            before the same pair is written, by the same thread)
///   weight_grad_tensor       weight's shape, bfloat16: added onto
///   bias_grad_tensor         {out_features} bfloat16, or Tensor() for none: added onto
///   output_grad_tensor       {..., out_features} bfloat16: the gradient from the layer above
///   gelu_output_tensor       {..., in_features} bfloat16: the linear's input, the forward's GELU output
///   weight_tensor            {out_features, in_features} bfloat16
///   gelu_input_tensor        gelu_output's shape, bfloat16: the forward's GELU input
///   workspace_val        Linear8bitWorkspace(rows, in_features, out_features) of the linear after GELU: its
///                        input_grad_copies and weight_grad_copies are written
inline void gelu_8bit_backward(const Tensor& gelu_input_grad_tensor, const Tensor& weight_grad_tensor,
                               const Tensor& bias_grad_tensor, const Tensor& output_grad_tensor,
                               const Tensor& gelu_output_tensor, const Tensor& weight_tensor, const Tensor& gelu_input_tensor,
                               const Linear8bitWorkspace& workspace_val) {
    // Checks gelu_input, then linear_8bit_backward with GeluBf16BackwardEpilogue (it checks the rest):
    // gelu_input_grad = (output_grad · weight) · gelu'(gelu_input), written over; weight_grad += output_gradᵀ ·
    // gelu_output and bias_grad += the columns' sums of output_grad, added onto.
    // 1. check gelu_input beside gelu_output; any of it wrong: stop with an error
    gelu_bf16_check_beside("gelu_8bit_backward", gelu_input_tensor, "gelu_input", gelu_output_tensor, "gelu_output");

    // 2. the linear's backward in 8 bits, its input_grad times gelu' as each pair is stored
    linear_8bit_backward(gelu_input_grad_tensor, weight_grad_tensor, bias_grad_tensor, output_grad_tensor, gelu_output_tensor,
                         weight_tensor, workspace_val, GeluBf16BackwardEpilogue{gelu_input_tensor.data_ptr<nv_bfloat16>()});
}

#endif // GELU_8BIT_CUH
