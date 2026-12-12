// qkv_run.cuh: the qkv kernel's run file. The kernel is a linear layer's forward, so it runs on product_8bit_run.cuh's
// inputs and steps; this file adds only its name.
#ifndef TUNER_QKV_RUN_CUH
#define TUNER_QKV_RUN_CUH

#include "product_8bit_run.cuh"

namespace tuner {

// The kernel this file runs, as kernels_build_config.json names it.
constexpr const char* kernel_name = "qkv";

}  // namespace tuner

#endif  // TUNER_QKV_RUN_CUH
