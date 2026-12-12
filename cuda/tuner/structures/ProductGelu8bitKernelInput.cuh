// ProductGelu8bitKernelInput.cuh: what a linear layer followed by a GELU runs on: its sizes, its matrices and its
// knobs.
#ifndef TUNER_STRUCTURES_PRODUCT_GELU_8BIT_KERNEL_INPUT_CUH
#define TUNER_STRUCTURES_PRODUCT_GELU_8BIT_KERNEL_INPUT_CUH

#include <cstddef>

#include "../../common/tensor.cuh"
#include "../../structures/Product8bitCopies.cuh"

namespace tuner {

/// What product_gelu_8bit runs on, gelu_input = input · weightᵀ + bias and gelu_output = gelu(gelu_input): its sizes,
/// its matrices and its knobs.
class ProductGelu8bitKernelInput {
 private:
  std::size_t m_ = 0;  // The output's rows in this run; the tensors were made at the largest m of any run.
  std::size_t n_ = 0;  // The output's columns in this run; the tensors were made at the largest n.
  std::size_t k_ = 0;  // The length of each sum in this run; the tensors were made at the largest k.
  Tensor input_;  // {m, k} bfloat16.
  Tensor weight_;  // {n, k} bfloat16.
  Tensor bias_;  // {n} bfloat16.
  Tensor gelu_input_;  // {m, n} bfloat16: the kernel writes it.
  Tensor gelu_output_;  // {m, n} bfloat16: the kernel writes it.
  Product8bitCopies copies_;  // The product's two sides in 8 bits: rounded into once, then read by every run.
  int row_groups_ = 0;  // Compiled knob: consumer warpgroups a block, 64 rows each.
  int columns_ = 0;  // Compiled knob: a tile's columns, the tensor-core instruction's width.
  int stages_ = 0;  // Compiled knob: sets of tiles in shared memory.
  int cluster_ = 0;  // Compiled knob: blocks a cluster, sharing each right tile.
  int producer_registers_ = 0;  // Compiled knob: the producer's registers a thread.
  int in_flight_ = 0;  // Compiled knob: steps of tensor-core work left running while the threads go on.
  // Compiled knob: 0, the block's two consumer warpgroups work on one tile together; 1, each on its own tiles, taking
  // turns, so one stores while the other multiplies.
  int pingpong_ = 0;
  int promotion_steps_ = 0;  // Compiled knob: steps the tensor cores add up before the sum moves into float registers.
  int block_rows_per_group_ = 0;  // Launched knob: rows of tiles a group of blocks runs down before the next column.
  int blocks_ = 0;  // Launched knob: how many blocks to launch.

 public:
  std::size_t get_m() const { return m_; }
  void set_m(std::size_t m) { m_ = m; }
  std::size_t get_n() const { return n_; }
  void set_n(std::size_t n) { n_ = n; }
  std::size_t get_k() const { return k_; }
  void set_k(std::size_t k) { k_ = k; }
  const Tensor& get_input() const { return input_; }
  void set_input(const Tensor& input) { input_ = input; }
  const Tensor& get_weight() const { return weight_; }
  void set_weight(const Tensor& weight) { weight_ = weight; }
  const Tensor& get_bias() const { return bias_; }
  void set_bias(const Tensor& bias) { bias_ = bias; }
  const Tensor& get_gelu_input() const { return gelu_input_; }
  void set_gelu_input(const Tensor& gelu_input) { gelu_input_ = gelu_input; }
  const Tensor& get_gelu_output() const { return gelu_output_; }
  void set_gelu_output(const Tensor& gelu_output) { gelu_output_ = gelu_output; }
  const Product8bitCopies& get_copies() const { return copies_; }
  void set_copies(const Product8bitCopies& copies) { copies_ = copies; }
  int get_row_groups() const { return row_groups_; }
  void set_row_groups(int row_groups) { row_groups_ = row_groups; }
  int get_columns() const { return columns_; }
  void set_columns(int columns) { columns_ = columns; }
  int get_stages() const { return stages_; }
  void set_stages(int stages) { stages_ = stages; }
  int get_cluster() const { return cluster_; }
  void set_cluster(int cluster) { cluster_ = cluster; }
  int get_producer_registers() const { return producer_registers_; }
  void set_producer_registers(int producer_registers) { producer_registers_ = producer_registers; }
  int get_in_flight() const { return in_flight_; }
  void set_in_flight(int in_flight) { in_flight_ = in_flight; }
  int get_pingpong() const { return pingpong_; }
  void set_pingpong(int pingpong) { pingpong_ = pingpong; }
  int get_promotion_steps() const { return promotion_steps_; }
  void set_promotion_steps(int promotion_steps) { promotion_steps_ = promotion_steps; }
  int get_block_rows_per_group() const { return block_rows_per_group_; }
  void set_block_rows_per_group(int block_rows_per_group) { block_rows_per_group_ = block_rows_per_group; }
  int get_blocks() const { return blocks_; }
  void set_blocks(int blocks) { blocks_ = blocks; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_PRODUCT_GELU_8BIT_KERNEL_INPUT_CUH
