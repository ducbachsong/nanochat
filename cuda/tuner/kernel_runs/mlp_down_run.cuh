// mlp_down_run.cuh: the mlp_down kernel's run file. The kernel is a linear layer's forward, so it runs on
// product_8bit_run.cuh's inputs and steps; this file adds only its name.
#ifndef TUNER_MLP_DOWN_RUN_CUH
#define TUNER_MLP_DOWN_RUN_CUH

#include "product_8bit_run.cuh"

namespace tuner {

// The kernel this file runs, as kernels_build_config.json names it.
constexpr const char* kernel_name = "mlp_down";

}  // namespace tuner

#endif  // TUNER_MLP_DOWN_RUN_CUH
