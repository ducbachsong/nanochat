// CostModelBlockActivations.cuh: what one transformer block of the cost model keeps from its forward for its backward.
#ifndef TUNER_STRUCTURES_COST_MODEL_BLOCK_ACTIVATIONS_CUH
#define TUNER_STRUCTURES_COST_MODEL_BLOCK_ACTIVATIONS_CUH

#include "../../common/tensor.cuh"

namespace tuner {

/// What one block's forward keeps for its backward, in the order the forward writes it. Each block has its own, since
/// the backward runs the blocks in reverse and needs every block's at once. Below, tokens is knob_count + 1: a token
/// for each knob and the summary token.
class CostModelBlockActivations {
 private:
  Tensor ln1_output_;  // {settings, tokens, embedding_dim} bfloat16: the first layer norm's output, the qkv product's input.
  Tensor ln1_mean_;  // {settings, tokens} float: each token's mean in the first layer norm.
  Tensor ln1_rstd_;  // {settings, tokens} float: 1 over each token's spread in the first layer norm.
  Tensor attention_output_;  // {settings, tokens, embedding_dim} bfloat16: the heads put back together, the attention-out product's input.
  Tensor attention_probabilities_;  // {settings, heads, tokens, tokens} float: how much each token takes from each other one.
  Tensor query_8bit_;  // {settings, heads, tokens, head_size} E4M3: kept in place of qkv, which the next block writes over.
  Tensor key_8bit_;  // {settings, heads, tokens, head_size} E4M3
  Tensor value_8bit_;  // {settings, heads, tokens, head_size} E4M3
  Tensor query_scales_;  // {settings, heads, tokens} float: one scale for each row of query_8bit.
  Tensor key_scales_;  // {settings, heads, tokens} float
  Tensor value_scales_;  // {settings, heads, tokens} float
  Tensor residual2_;  // {settings, tokens, embedding_dim} bfloat16: the block's input plus the attention branch.
  Tensor ln2_output_;  // {settings, tokens, embedding_dim} bfloat16: the second layer norm's output, the mlp_up product's input.
  Tensor ln2_mean_;  // {settings, tokens} float
  Tensor ln2_rstd_;  // {settings, tokens} float
  Tensor mlp_up_output_;  // {settings, tokens, 4 x embedding_dim} bfloat16: the GELU's input.
  Tensor gelu_output_;  // {settings, tokens, 4 x embedding_dim} bfloat16: the mlp_down product's input.

 public:
  const Tensor& get_ln1_output() const { return ln1_output_; }
  void set_ln1_output(const Tensor& ln1_output) { ln1_output_ = ln1_output; }
  const Tensor& get_ln1_mean() const { return ln1_mean_; }
  void set_ln1_mean(const Tensor& ln1_mean) { ln1_mean_ = ln1_mean; }
  const Tensor& get_ln1_rstd() const { return ln1_rstd_; }
  void set_ln1_rstd(const Tensor& ln1_rstd) { ln1_rstd_ = ln1_rstd; }
  const Tensor& get_attention_output() const { return attention_output_; }
  void set_attention_output(const Tensor& attention_output) { attention_output_ = attention_output; }
  const Tensor& get_attention_probabilities() const { return attention_probabilities_; }
  void set_attention_probabilities(const Tensor& attention_probabilities) { attention_probabilities_ = attention_probabilities; }
  const Tensor& get_query_8bit() const { return query_8bit_; }
  void set_query_8bit(const Tensor& query_8bit) { query_8bit_ = query_8bit; }
  const Tensor& get_key_8bit() const { return key_8bit_; }
  void set_key_8bit(const Tensor& key_8bit) { key_8bit_ = key_8bit; }
  const Tensor& get_value_8bit() const { return value_8bit_; }
  void set_value_8bit(const Tensor& value_8bit) { value_8bit_ = value_8bit; }
  const Tensor& get_query_scales() const { return query_scales_; }
  void set_query_scales(const Tensor& query_scales) { query_scales_ = query_scales; }
  const Tensor& get_key_scales() const { return key_scales_; }
  void set_key_scales(const Tensor& key_scales) { key_scales_ = key_scales; }
  const Tensor& get_value_scales() const { return value_scales_; }
  void set_value_scales(const Tensor& value_scales) { value_scales_ = value_scales; }
  const Tensor& get_residual2() const { return residual2_; }
  void set_residual2(const Tensor& residual2) { residual2_ = residual2; }
  const Tensor& get_ln2_output() const { return ln2_output_; }
  void set_ln2_output(const Tensor& ln2_output) { ln2_output_ = ln2_output; }
  const Tensor& get_ln2_mean() const { return ln2_mean_; }
  void set_ln2_mean(const Tensor& ln2_mean) { ln2_mean_ = ln2_mean; }
  const Tensor& get_ln2_rstd() const { return ln2_rstd_; }
  void set_ln2_rstd(const Tensor& ln2_rstd) { ln2_rstd_ = ln2_rstd; }
  const Tensor& get_mlp_up_output() const { return mlp_up_output_; }
  void set_mlp_up_output(const Tensor& mlp_up_output) { mlp_up_output_ = mlp_up_output; }
  const Tensor& get_gelu_output() const { return gelu_output_; }
  void set_gelu_output(const Tensor& gelu_output) { gelu_output_ = gelu_output; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_BLOCK_ACTIVATIONS_CUH
