// mlp_down_input_grad_run.cuh: the mlp_down_input_grad kernel's run file. The kernel is the input_grad of a linear
// layer after a GELU, so it runs on product_gelu_slope_8bit_run.cuh's inputs and steps; this file adds only its name.
#ifndef TUNER_MLP_DOWN_INPUT_GRAD_RUN_CUH
#define TUNER_MLP_DOWN_INPUT_GRAD_RUN_CUH

#include "product_gelu_slope_8bit_run.cuh"

namespace tuner {

// The kernel this file runs, as kernels_build_config.json names it.
constexpr const char* kernel_name = "mlp_down_input_grad";

}  // namespace tuner

#endif  // TUNER_MLP_DOWN_INPUT_GRAD_RUN_CUH
