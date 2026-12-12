// mlp_up_input_grad_run.cuh: the mlp_up_input_grad kernel's run file. The kernel is a linear layer's input_grad, so it
// runs on product_8bit_input_grad_run.cuh's inputs and steps; this file adds only its name.
#ifndef TUNER_MLP_UP_INPUT_GRAD_RUN_CUH
#define TUNER_MLP_UP_INPUT_GRAD_RUN_CUH

#include "product_8bit_input_grad_run.cuh"

namespace tuner {

// The kernel this file runs, as kernels_build_config.json names it.
constexpr const char* kernel_name = "mlp_up_input_grad";

}  // namespace tuner

#endif  // TUNER_MLP_UP_INPUT_GRAD_RUN_CUH
