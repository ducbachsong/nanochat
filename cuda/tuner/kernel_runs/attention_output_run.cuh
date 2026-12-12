// attention_output_run.cuh: the attention_output kernel's run file. The kernel is a linear layer's forward, so it runs
// on product_8bit_run.cuh's inputs and steps; this file adds only its name.
#ifndef TUNER_ATTENTION_OUTPUT_RUN_CUH
#define TUNER_ATTENTION_OUTPUT_RUN_CUH

#include "product_8bit_run.cuh"

namespace tuner {

// The kernel this file runs, as kernels_build_config.json names it.
constexpr const char* kernel_name = "attention_output";

}  // namespace tuner

#endif  // TUNER_ATTENTION_OUTPUT_RUN_CUH
