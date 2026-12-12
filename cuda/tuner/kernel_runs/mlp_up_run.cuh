// mlp_up_run.cuh: the mlp_up kernel's run file. The kernel is a linear layer followed by a GELU, so it runs on
// product_gelu_8bit_run.cuh's inputs and steps; this file adds only its name.
#ifndef TUNER_MLP_UP_RUN_CUH
#define TUNER_MLP_UP_RUN_CUH

#include "product_gelu_8bit_run.cuh"

namespace tuner {

// The kernel this file runs, as kernels_build_config.json names it.
constexpr const char* kernel_name = "mlp_up";

}  // namespace tuner

#endif  // TUNER_MLP_UP_RUN_CUH
