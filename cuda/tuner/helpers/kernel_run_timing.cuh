// kernel_run_timing.cuh: how every run file times its kernel: one launch timed on the GPU, and a setting timed as the
// mean of several runs. Both are templates, so they work with whichever run file's inputs and launch they are given.
#ifndef TUNER_HELPERS_KERNEL_RUN_TIMING_CUH
#define TUNER_HELPERS_KERNEL_RUN_TIMING_CUH

#include <cuda_runtime.h>

#include "../config/config.h"
#include "../structures/Enums.h"
#include "../structures/KernelRunResult.h"

namespace tuner {

template <typename Input>
KernelRunResult run_kernel_several_times(const Input& kernel_input);
template <typename Launch>
KernelRunResult time_kernel_launch(const Launch& launch);

/// Runs the kernel warmup_run_count times without keeping the time, then timed_run_count times, and returns their mean
/// milliseconds. The first run that fails is returned as it is, and a setting whose warmup run takes longer than
/// max_run_milliseconds is returned as too slow, with that run's time.
///
///   kernel_input   what the kernel runs on, with the knobs of the setting to time
template <typename Input>
KernelRunResult run_kernel_several_times(const Input& kernel_input) {
  // run_kernel_once takes the run file's own input, so it is found in the run file the program includes.
  for (int run = 0; run < warmup_run_count; ++run) {
    KernelRunResult warmup_result = run_kernel_once(kernel_input);
    const bool warmup_ran = warmup_result.has_run();
    if (!warmup_ran) return warmup_result;
    // The first run may load the kernel's code onto the GPU, so the time is judged from the second run on.
    const double warmup_milliseconds = warmup_result.get_milliseconds();
    const bool is_too_slow = run > 0 && warmup_milliseconds > max_run_milliseconds;
    if (is_too_slow) {
      warmup_result.set_status(RunStatus::too_slow);
      return warmup_result;
    }
  }

  double total_milliseconds = 0.0;
  for (int run = 0; run < timed_run_count; ++run) {
    const KernelRunResult run_result = run_kernel_once(kernel_input);
    const bool ran = run_result.has_run();
    if (!ran) return run_result;
    const double milliseconds = run_result.get_milliseconds();
    total_milliseconds += milliseconds;
  }

  const double mean_milliseconds = total_milliseconds / timed_run_count;
  KernelRunResult kernel_run_result;
  kernel_run_result.set_status(RunStatus::ran);
  kernel_run_result.set_milliseconds(mean_milliseconds);
  return kernel_run_result;
}

/// Calls launch once and returns how the run ended and the milliseconds it took on the GPU.
///
///   launch   launches the kernel once, taking no arguments
template <typename Launch>
KernelRunResult time_kernel_launch(const Launch& launch) {
  // GPU events around the launch measure the GPU's own time, not the CPU's.
  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  launch();
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float milliseconds = 0.0f;
  const cudaError_t timing_status = cudaEventElapsedTime(&milliseconds, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  // A failed launch shows up here; a failed event shows up in timing_status.
  const cudaError_t launch_status = cudaGetLastError();
  const bool failed = launch_status != cudaSuccess || timing_status != cudaSuccess;
  KernelRunResult kernel_run_result;
  if (failed) {
    kernel_run_result.set_status(RunStatus::launch_failed);
    return kernel_run_result;
  }
  kernel_run_result.set_status(RunStatus::ran);
  kernel_run_result.set_milliseconds(milliseconds);
  return kernel_run_result;
}

}  // namespace tuner

#endif  // TUNER_HELPERS_KERNEL_RUN_TIMING_CUH
