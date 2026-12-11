// qkv_run.cuh: how to run the qkv kernel: its inputs, how to make them, and its steps.
//
// Every file in kernel_runs/ has the same names (kernel_name, KernelInput, run_kernel_once, add_kernel_copy,
// KERNEL_COMPILED_KNOBS), each with its own kernel's inputs and steps inside, so the programs that build and run them
// work for any of them. kernel_copy.cu is built with it once for each combination of the compiled knobs, which the
// build gives as KNOB_ macros.
//
//     tensor    type in memory                      shape
//     input     bfloat16                            {m, k}
//     weight    bfloat16                            {n, k}
//     bias      bfloat16                            {n}
//     output    bfloat16                            {m, n}
//     copies    E4M3, one float scale each          left {m, k}, right {n, k}
#ifndef TUNER_QKV_RUN_CUH
#define TUNER_QKV_RUN_CUH

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../config/config.h"
#include "../../kernels/prod/qkv_8bit.cuh"
#include "../structures/Enums.h"
#include "../structures/Error.h"
#include "../structures/KernelRunResult.h"
#include "../structures/KernelSetting.h"
#include "../structures/QkvKernelInput.cuh"

namespace tuner {

// The kernel this file runs, as kernels_config.json names it.
constexpr const char* kernel_name = "qkv";
// The seed of the random inputs, so every run times the kernel on the same values.
constexpr std::uint64_t input_seed = 0;
// Runs before the timed ones and not counted, so the first launch's extra cost is left out.
constexpr int warmup_run_count = 3;
// Runs whose times are kept; the setting's time is their mean.
constexpr int timed_run_count = 10;
// The knobs' names, as kernels_config.json and the settings files write them; the sizes' are in config.h.
constexpr const char* row_groups_knob_name = "row_groups";
constexpr const char* columns_knob_name = "columns";
constexpr const char* stages_knob_name = "stages";
constexpr const char* cluster_knob_name = "cluster";
constexpr const char* producer_registers_knob_name = "producer_registers";
constexpr const char* in_flight_knob_name = "in_flight";
constexpr const char* promotion_steps_knob_name = "promotion_steps";
constexpr const char* block_rows_per_group_knob_name = "block_rows_per_group";
constexpr const char* blocks_knob_name = "blocks";

// The compiled knobs' macros, in kernels_config.json's order, for kernel_copy.cu to pass to add_kernel_copy. A macro is
// expanded only where it is used, so a file that includes this one without the KNOB_ macros still compiles.
#define KERNEL_COMPILED_KNOBS KNOB_ROW_GROUPS, KNOB_COLUMNS, KNOB_STAGES, KNOB_CLUSTER, KNOB_PRODUCER_REGISTERS, KNOB_IN_FLIGHT, KNOB_PROMOTION_STEPS

/// What qkv runs on, under the name every run file gives it.
using KernelInput = QkvKernelInput;

/// One compiled copy of qkv: its product, built for one set of compiled knobs.
using KernelCopy = void (*)(const Tensor& output, const Tensor& bias, const Qkv8bitCopies& copies, int block_rows_per_group, int blocks);

inline void set_kernel_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const std::vector<int>& knob_values);
inline KernelInput init_kernel_input(std::size_t m, std::size_t n, std::size_t k);
inline void set_kernel_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value);
inline KernelRunResult run_kernel_several_times(const KernelInput& kernel_input);
inline KernelRunResult run_kernel_once(const KernelInput& kernel_input);
inline std::map<std::vector<int>, KernelCopy>& kernel_copies();
template <int ROW_GROUPS, int COLUMNS, int STAGES, int CLUSTER, int PRODUCER_REGISTERS, int IN_FLIGHT, int PROMOTION_STEPS>
bool add_kernel_copy();

/// Puts one setting into qkv's input: its sizes and every knob. The inputs on the GPU are made again only when the
/// sizes change, since making them takes far longer than a run.
///
///   kernel_input   what qkv runs on; it changes
///   knob_names     the knobs' names, as the settings file's first line gives them
///   knob_values    the setting's values, in the same order
inline void set_kernel_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const std::vector<int>& knob_values) {
  std::size_t m = 0;
  std::size_t n = 0;
  std::size_t k = 0;
  for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
    const std::string& knob_name = knob_names[knob_index];
    const int knob_value = knob_values[knob_index];
    if (knob_name == m_knob_name) m = knob_value;
    if (knob_name == n_knob_name) n = knob_value;
    if (knob_name == k_knob_name) k = knob_value;
  }
  const std::size_t old_m = kernel_input.get_m();
  const std::size_t old_n = kernel_input.get_n();
  const std::size_t old_k = kernel_input.get_k();
  const bool has_same_sizes = m == old_m && n == old_n && k == old_k;
  if (!has_same_sizes) kernel_input = init_kernel_input(m, n, k);

  for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
    const std::string& knob_name = knob_names[knob_index];
    const int knob_value = knob_values[knob_index];
    set_kernel_knob(kernel_input, knob_name, knob_value);
  }
}

/// The init phase: makes qkv's inputs on the GPU once for these sizes, random input, weight and bias, rounds input and
/// weight into their 8-bit copies, and makes the empty output the kernel writes into. The knobs are left for each run
/// to set.
///
///   m   the output's rows
///   n   the output's columns
///   k   the length of each sum
inline KernelInput init_kernel_input(std::size_t m, std::size_t n, std::size_t k) {
  Tensor::manual_seed(input_seed);
  const Tensor input = Tensor::randn({m, k}, DType::BFloat16);
  const Tensor weight = Tensor::randn({n, k}, DType::BFloat16);
  const Tensor bias = Tensor::randn({n}, DType::BFloat16);
  const Tensor output = Tensor::empty({m, n}, DType::BFloat16);
  const Qkv8bitCopies copies(m, n, k);
  // The rounding takes no knob, so it runs once here and the run phase times only the product the knobs tune.
  qkv_8bit_round(copies, input, weight);

  KernelInput kernel_input;
  kernel_input.set_m(m);
  kernel_input.set_n(n);
  kernel_input.set_k(k);
  kernel_input.set_input(input);
  kernel_input.set_weight(weight);
  kernel_input.set_bias(bias);
  kernel_input.set_output(output);
  kernel_input.set_copies(copies);
  return kernel_input;
}

/// Sets one of qkv's knobs by its name. The sizes are left as they are: set_kernel_setting made the inputs for them.
///
///   kernel_input   what qkv runs on; the knob changes
///   knob_name      the knob's name
///   knob_value     its value
inline void set_kernel_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value) {
  const bool is_size = KernelSetting::is_shape_knob(knob_name);
  if (is_size) return;
  if (knob_name == row_groups_knob_name) {
    kernel_input.set_row_groups(knob_value);
  } else if (knob_name == columns_knob_name) {
    kernel_input.set_columns(knob_value);
  } else if (knob_name == stages_knob_name) {
    kernel_input.set_stages(knob_value);
  } else if (knob_name == cluster_knob_name) {
    kernel_input.set_cluster(knob_value);
  } else if (knob_name == producer_registers_knob_name) {
    kernel_input.set_producer_registers(knob_value);
  } else if (knob_name == in_flight_knob_name) {
    kernel_input.set_in_flight(knob_value);
  } else if (knob_name == promotion_steps_knob_name) {
    kernel_input.set_promotion_steps(knob_value);
  } else if (knob_name == block_rows_per_group_knob_name) {
    kernel_input.set_block_rows_per_group(knob_value);
  } else if (knob_name == blocks_knob_name) {
    kernel_input.set_blocks(knob_value);
  } else {
    throw Error(error_message::unknown_value, knob_name);
  }
}

/// Runs qkv warmup_run_count times without keeping the time, then timed_run_count times, and returns their mean
/// milliseconds and how far apart the fastest and slowest were. The first run that fails is returned as it is.
///
///   kernel_input   what qkv runs on, with the knobs of the setting to time
inline KernelRunResult run_kernel_several_times(const KernelInput& kernel_input) {
  for (int run = 0; run < warmup_run_count; ++run) {
    const KernelRunResult warmup_result = run_kernel_once(kernel_input);
    const bool warmup_ran = warmup_result.has_run();
    if (!warmup_ran) return warmup_result;
  }

  double total_milliseconds = 0.0;
  double fastest_milliseconds = 0.0;
  double slowest_milliseconds = 0.0;
  for (int run = 0; run < timed_run_count; ++run) {
    const KernelRunResult run_result = run_kernel_once(kernel_input);
    const bool ran = run_result.has_run();
    if (!ran) return run_result;
    const double milliseconds = run_result.get_milliseconds();
    total_milliseconds += milliseconds;
    // The first run starts both the fastest and the slowest.
    if (run == 0 || milliseconds < fastest_milliseconds) fastest_milliseconds = milliseconds;
    if (run == 0 || milliseconds > slowest_milliseconds) slowest_milliseconds = milliseconds;
  }

  const double mean_milliseconds = total_milliseconds / timed_run_count;
  const double milliseconds_spread_percent = 100.0 * (slowest_milliseconds - fastest_milliseconds) / mean_milliseconds;
  KernelRunResult kernel_run_result;
  kernel_run_result.set_status(RunStatus::ran);
  kernel_run_result.set_milliseconds(mean_milliseconds);
  kernel_run_result.set_milliseconds_spread_percent(milliseconds_spread_percent);
  return kernel_run_result;
}

/// The run phase: launches qkv once, with the copy built for kernel_input's compiled knobs and its launched knobs, and
/// returns how the run ended and the milliseconds the product took on the GPU.
///
///   kernel_input   what qkv runs on; the kernel writes its output
inline KernelRunResult run_kernel_once(const KernelInput& kernel_input) {
  const Tensor& bias = kernel_input.get_bias();
  const Tensor& output = kernel_input.get_output();
  const Qkv8bitCopies& copies = kernel_input.get_copies();

  // The compiled knobs' values, in kernels_config.json's order, find the copy built for them.
  const int row_groups = kernel_input.get_row_groups();
  const int columns = kernel_input.get_columns();
  const int stages = kernel_input.get_stages();
  const int cluster = kernel_input.get_cluster();
  const int producer_registers = kernel_input.get_producer_registers();
  const int in_flight = kernel_input.get_in_flight();
  const int promotion_steps = kernel_input.get_promotion_steps();
  const std::vector<int> compiled_values = {row_groups, columns, stages, cluster, producer_registers, in_flight, promotion_steps};
  const std::map<std::vector<int>, KernelCopy>& kernel_copy_table = kernel_copies();
  const KernelCopy kernel_copy = kernel_copy_table.at(compiled_values);

  const int block_rows_per_group = kernel_input.get_block_rows_per_group();
  const int blocks = kernel_input.get_blocks();

  // GPU events around the product measure the GPU's own time, not the CPU's.
  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  kernel_copy(output, bias, copies, block_rows_per_group, blocks);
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

/// Returns the table of qkv's compiled copies, each found by its compiled knobs' values in kernels_config.json's order.
inline std::map<std::vector<int>, KernelCopy>& kernel_copies() {
  // One table for the whole program: an inline function's static is shared by every file that includes this one, so
  // each copy, built in its own object file, adds itself to the same table.
  static std::map<std::vector<int>, KernelCopy> copies;
  return copies;
}

/// Adds the copy of qkv built for these compiled knobs to the table of copies, under their values. Returns true, so
/// kernel_copy.cu, which build_kernel.cpp writes into the build folder, can call it when the program starts by keeping
/// its result.
template <int ROW_GROUPS, int COLUMNS, int STAGES, int CLUSTER, int PRODUCER_REGISTERS, int IN_FLIGHT, int PROMOTION_STEPS>
bool add_kernel_copy() {
  // A template, so it is compiled only in kernel_copy.cu, where the KNOB_ macros give its values.
  std::map<std::vector<int>, KernelCopy>& kernel_copy_table = kernel_copies();
  const std::vector<int> compiled_values = {ROW_GROUPS, COLUMNS, STAGES, CLUSTER, PRODUCER_REGISTERS, IN_FLIGHT, PROMOTION_STEPS};
  const KernelCopy kernel_copy = &qkv_8bit_rounded_at<ROW_GROUPS, COLUMNS, STAGES, CLUSTER, PRODUCER_REGISTERS, IN_FLIGHT, PROMOTION_STEPS>;
  kernel_copy_table[compiled_values] = kernel_copy;
  return true;
}

}  // namespace tuner

#endif  // TUNER_QKV_RUN_CUH
