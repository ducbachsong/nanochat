// product_gelu_8bit_run.cuh: how to run product_gelu_8bit, gelu_input = input · weightᵀ + bias and gelu_output =
// gelu(gelu_input): its inputs, how to make them, and its steps. A kernel that is a linear layer followed by a GELU
// (mlp_up) runs this way, and its own run file names it and includes this one.
//
// Every run file gives the same names (kernel_name, KernelInput, init_kernel_input, run_kernel_once, add_kernel_copy,
// KERNEL_COMPILED_KNOBS), so the programs that build and run kernels work for any of them. kernel_copy.cu is built with
// the run file once for each combination of the compiled knobs, which the build gives as KNOB_ macros.
//
//     tensor        type in memory                  shape
//     input         bfloat16                        {m, k}
//     weight        bfloat16                        {n, k}
//     bias          bfloat16                        {n}
//     gelu_input    bfloat16                        {m, n}
//     gelu_output   bfloat16                        {m, n}
//     copies        E4M3, one float scale each      left {m, k}, right {n, k}
#ifndef TUNER_PRODUCT_GELU_8BIT_RUN_CUH
#define TUNER_PRODUCT_GELU_8BIT_RUN_CUH

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "../config/config.h"
#include "../../kernels/prod/product_gelu_8bit.cuh"
#include "../helpers/kernel_run_timing.cuh"
#include "../helpers/shape_view.cuh"
#include "../structures/Error.h"
#include "../structures/KernelRunResult.h"
#include "../structures/ProductGelu8bitKernelInput.cuh"

namespace tuner {

// The compiled knobs' macros, in kernels_build_config.json's order, for kernel_copy.cu to pass to add_kernel_copy. A
// macro is expanded only where it is used, so a file that includes this one without the KNOB_ macros still compiles.
#define KERNEL_COMPILED_KNOBS KNOB_ROW_GROUPS, KNOB_COLUMNS, KNOB_STAGES, KNOB_CLUSTER, KNOB_PRODUCER_REGISTERS, KNOB_IN_FLIGHT, KNOB_PINGPONG, KNOB_PROMOTION_STEPS

/// What the kernel runs on, under the name every run file gives it.
using KernelInput = ProductGelu8bitKernelInput;

/// One compiled copy of the kernel: its product, built for one set of compiled knobs.
using KernelCopy = void (*)(const Tensor& gelu_input, const Tensor& gelu_output, const Tensor& bias, const Product8bitCopies& copies, int block_rows_per_group, int blocks);

inline void set_kernel_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const std::vector<int>& knob_values);
inline KernelInput init_kernel_input(std::size_t m, std::size_t n, std::size_t k);
inline void set_kernel_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value);
inline KernelRunResult run_kernel_once(const KernelInput& kernel_input);
inline std::map<std::vector<int>, KernelCopy>& kernel_copies();
template <int ROW_GROUPS, int COLUMNS, int STAGES, int CLUSTER, int PRODUCER_REGISTERS, int IN_FLIGHT, int PINGPONG, int PROMOTION_STEPS>
bool add_kernel_copy();

/// Puts one setting into the kernel's input: its sizes and every knob. The inputs stay as init_kernel_input made them,
/// at the largest sizes: each run reads only the part its sizes need, so a new shape makes nothing.
///
///   kernel_input   what the kernel runs on; it changes
///   knob_names     the knobs' names, as the settings file's first line gives them
///   knob_values    the setting's values, in the same order
inline void set_kernel_setting(KernelInput& kernel_input, const std::vector<std::string>& knob_names, const std::vector<int>& knob_values) {
  for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
    const std::string& knob_name = knob_names[knob_index];
    const int knob_value = knob_values[knob_index];
    set_kernel_knob(kernel_input, knob_name, knob_value);
  }
}

/// The init phase: makes the kernel's inputs on the GPU once, at the largest sizes any run takes: random input, weight
/// and bias, rounds input and weight into their 8-bit copies, and makes the empty gelu_input and gelu_output the kernel
/// writes into. The knobs are left for each run to set.
///
///   m   the output's rows; the largest of any run
///   n   the output's columns; the largest of any run
///   k   the length of each sum; the largest of any run
inline KernelInput init_kernel_input(std::size_t m, std::size_t n, std::size_t k) {
  Tensor::manual_seed(input_seed);
  const Tensor input = Tensor::randn({m, k}, DType::BFloat16);
  const Tensor weight = Tensor::randn({n, k}, DType::BFloat16);
  const Tensor bias = Tensor::randn({n}, DType::BFloat16);
  const Tensor gelu_input = Tensor::empty({m, n}, DType::BFloat16);
  const Tensor gelu_output = Tensor::empty({m, n}, DType::BFloat16);
  const Product8bitCopies copies(m, n, k);
  // The rounding takes no knob, so it runs once here and the run phase times only the product the knobs tune.
  product_gelu_8bit_round(copies, input, weight);

  KernelInput kernel_input;
  kernel_input.set_m(m);
  kernel_input.set_n(n);
  kernel_input.set_k(k);
  kernel_input.set_input(input);
  kernel_input.set_weight(weight);
  kernel_input.set_bias(bias);
  kernel_input.set_gelu_input(gelu_input);
  kernel_input.set_gelu_output(gelu_output);
  kernel_input.set_copies(copies);
  return kernel_input;
}

/// Sets one of the kernel's knobs by its name, its sizes among them.
///
///   kernel_input   what the kernel runs on; the knob changes
///   knob_name      the knob's name
///   knob_value     its value
inline void set_kernel_knob(KernelInput& kernel_input, const std::string& knob_name, int knob_value) {
  if (knob_name == m_knob_name) {
    kernel_input.set_m(knob_value);
  } else if (knob_name == n_knob_name) {
    kernel_input.set_n(knob_value);
  } else if (knob_name == k_knob_name) {
    kernel_input.set_k(knob_value);
  } else if (knob_name == row_groups_knob_name) {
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
  } else if (knob_name == pingpong_knob_name) {
    kernel_input.set_pingpong(knob_value);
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

/// The run phase: launches the kernel once, with the copy built for kernel_input's compiled knobs and its launched
/// knobs, and returns how the run ended and the milliseconds the product took on the GPU.
///
///   kernel_input   what the kernel runs on; the kernel writes its gelu_input and gelu_output
inline KernelRunResult run_kernel_once(const KernelInput& kernel_input) {
  // The inputs were made at the largest sizes; the run reads only the first values its own sizes need.
  const std::size_t m = kernel_input.get_m();
  const std::size_t n = kernel_input.get_n();
  const std::size_t k = kernel_input.get_k();
  const Tensor& largest_bias = kernel_input.get_bias();
  const Shape bias_shape = {n};
  const Tensor bias = make_shape_view(largest_bias, bias_shape);
  const Tensor& largest_gelu_input = kernel_input.get_gelu_input();
  const Shape gelu_input_shape = {m, n};
  const Tensor gelu_input = make_shape_view(largest_gelu_input, gelu_input_shape);
  const Tensor& largest_gelu_output = kernel_input.get_gelu_output();
  const Shape gelu_output_shape = {m, n};
  const Tensor gelu_output = make_shape_view(largest_gelu_output, gelu_output_shape);
  const Product8bitCopies& largest_copies = kernel_input.get_copies();
  const Product8bitCopies copies = make_copies_view(largest_copies, m, n, k);

  // The compiled knobs' values, in kernels_build_config.json's order, find the copy built for them.
  const int row_groups = kernel_input.get_row_groups();
  const int columns = kernel_input.get_columns();
  const int stages = kernel_input.get_stages();
  const int cluster = kernel_input.get_cluster();
  const int producer_registers = kernel_input.get_producer_registers();
  const int in_flight = kernel_input.get_in_flight();
  const int pingpong = kernel_input.get_pingpong();
  const int promotion_steps = kernel_input.get_promotion_steps();
  const std::vector<int> compiled_values = {row_groups, columns, stages, cluster, producer_registers, in_flight, pingpong, promotion_steps};
  const std::map<std::vector<int>, KernelCopy>& kernel_copy_table = kernel_copies();
  const KernelCopy kernel_copy = kernel_copy_table.at(compiled_values);

  const int block_rows_per_group = kernel_input.get_block_rows_per_group();
  const int blocks = kernel_input.get_blocks();
  const auto launch = [&]() { kernel_copy(gelu_input, gelu_output, bias, copies, block_rows_per_group, blocks); };
  return time_kernel_launch(launch);
}

/// Returns the table of the kernel's compiled copies, each found by its compiled knobs' values in
/// kernels_build_config.json's order.
inline std::map<std::vector<int>, KernelCopy>& kernel_copies() {
  // One table for the whole program: an inline function's static is shared by every file that includes this one, so
  // each copy, built in its own object file, adds itself to the same table.
  static std::map<std::vector<int>, KernelCopy> copies;
  return copies;
}

/// Adds the copy of the kernel built for these compiled knobs to the table of copies, under their values. Returns true,
/// so kernel_copy.cu, which build_kernel.cpp writes into the build folder, can call it when the program starts by
/// keeping its result.
template <int ROW_GROUPS, int COLUMNS, int STAGES, int CLUSTER, int PRODUCER_REGISTERS, int IN_FLIGHT, int PINGPONG, int PROMOTION_STEPS>
bool add_kernel_copy() {
  // A template, so it is compiled only in kernel_copy.cu, where the KNOB_ macros give its values.
  std::map<std::vector<int>, KernelCopy>& kernel_copy_table = kernel_copies();
  const std::vector<int> compiled_values = {ROW_GROUPS, COLUMNS, STAGES, CLUSTER, PRODUCER_REGISTERS, IN_FLIGHT, PINGPONG, PROMOTION_STEPS};
  const KernelCopy kernel_copy = &product_gelu_8bit_rounded_at<ROW_GROUPS, COLUMNS, STAGES, CLUSTER, PRODUCER_REGISTERS, IN_FLIGHT, PROMOTION_STEPS, PINGPONG>;
  kernel_copy_table[compiled_values] = kernel_copy;
  return true;
}

}  // namespace tuner

#endif  // TUNER_PRODUCT_GELU_8BIT_RUN_CUH
