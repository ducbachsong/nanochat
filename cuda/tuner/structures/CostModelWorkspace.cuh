// CostModelWorkspace.cuh: the buffers the cost model's blocks and score head share, used only inside one call.
#ifndef TUNER_STRUCTURES_COST_MODEL_WORKSPACE_CUH
#define TUNER_STRUCTURES_COST_MODEL_WORKSPACE_CUH

#include "../../common/tensor.cuh"
#include "../../structures/Linear8bitWorkspace.cuh"

namespace tuner {

/// The buffers the blocks and the score head share. What is in them is used only inside one call and written over
/// by the next, so one set is enough for all of them. Below, tokens is knob_count + 1.
class CostModelWorkspace {
 private:
  // The forward's.
  Tensor qkv_;  // {settings, tokens, 3 x embedding_dim} bfloat16: the qkv product's output, which the attention rounds to 8 bits.
  Tensor branch_output_;  // {settings, tokens, embedding_dim} bfloat16: a branch's output, before it is added onto its input.
  // Each product's 8-bit copies of its two sides, for the forward and the backward. Every block's product of the same
  // kind has the same sizes, so the blocks share one set for each kind.
  Linear8bitWorkspace qkv_linear_;
  Linear8bitWorkspace attention_out_linear_;
  Linear8bitWorkspace mlp_up_linear_;
  Linear8bitWorkspace mlp_down_linear_;
  Linear8bitWorkspace readout_linear_;  // The score head's linear layer, which runs once, after the last block.
  // The loss's.
  Tensor scores_grad_;  // {settings} float: how the loss changes with each score.
  Tensor losses_;  // {shapes} float: each shape's loss.
  // The backward's, in the order it writes them.
  Tensor readout_input_grad_;  // {settings, embedding_dim} bfloat16
  Tensor lnf_output_grad_;  // {settings, embedding_dim} bfloat16
  Tensor summary_grad_;  // {settings, 1, embedding_dim} bfloat16
  // A block's output gradient and its input gradient. The backward swaps them after each block, since one block's
  // input gradient is the output gradient of the block before it.
  Tensor block_output_grad_;  // {settings, tokens, embedding_dim} bfloat16
  Tensor block_input_grad_;  // {settings, tokens, embedding_dim} bfloat16
  Tensor residual2_grad_;  // {settings, tokens, embedding_dim} bfloat16
  Tensor branch_output_grad_;  // {settings, tokens, embedding_dim} bfloat16
  Tensor mlp_up_output_grad_;  // {settings, tokens, 4 x embedding_dim} bfloat16
  Tensor ln_output_grad_;  // {settings, tokens, embedding_dim} bfloat16: either layer norm's output gradient.
  Tensor attention_output_grad_;  // {settings, tokens, embedding_dim} bfloat16
  Tensor qkv_grad_;  // {settings, tokens, 3 x embedding_dim} bfloat16

 public:
  const Tensor& get_qkv() const { return qkv_; }
  void set_qkv(const Tensor& qkv) { qkv_ = qkv; }
  const Tensor& get_branch_output() const { return branch_output_; }
  void set_branch_output(const Tensor& branch_output) { branch_output_ = branch_output; }
  const Linear8bitWorkspace& get_qkv_linear() const { return qkv_linear_; }
  void set_qkv_linear(const Linear8bitWorkspace& qkv_linear) { qkv_linear_ = qkv_linear; }
  const Linear8bitWorkspace& get_attention_out_linear() const { return attention_out_linear_; }
  void set_attention_out_linear(const Linear8bitWorkspace& attention_out_linear) { attention_out_linear_ = attention_out_linear; }
  const Linear8bitWorkspace& get_mlp_up_linear() const { return mlp_up_linear_; }
  void set_mlp_up_linear(const Linear8bitWorkspace& mlp_up_linear) { mlp_up_linear_ = mlp_up_linear; }
  const Linear8bitWorkspace& get_mlp_down_linear() const { return mlp_down_linear_; }
  void set_mlp_down_linear(const Linear8bitWorkspace& mlp_down_linear) { mlp_down_linear_ = mlp_down_linear; }
  const Linear8bitWorkspace& get_readout_linear() const { return readout_linear_; }
  void set_readout_linear(const Linear8bitWorkspace& readout_linear) { readout_linear_ = readout_linear; }
  const Tensor& get_scores_grad() const { return scores_grad_; }
  void set_scores_grad(const Tensor& scores_grad) { scores_grad_ = scores_grad; }
  const Tensor& get_losses() const { return losses_; }
  void set_losses(const Tensor& losses) { losses_ = losses; }
  const Tensor& get_readout_input_grad() const { return readout_input_grad_; }
  void set_readout_input_grad(const Tensor& readout_input_grad) { readout_input_grad_ = readout_input_grad; }
  const Tensor& get_lnf_output_grad() const { return lnf_output_grad_; }
  void set_lnf_output_grad(const Tensor& lnf_output_grad) { lnf_output_grad_ = lnf_output_grad; }
  const Tensor& get_summary_grad() const { return summary_grad_; }
  void set_summary_grad(const Tensor& summary_grad) { summary_grad_ = summary_grad; }
  const Tensor& get_block_output_grad() const { return block_output_grad_; }
  void set_block_output_grad(const Tensor& block_output_grad) { block_output_grad_ = block_output_grad; }
  const Tensor& get_block_input_grad() const { return block_input_grad_; }
  void set_block_input_grad(const Tensor& block_input_grad) { block_input_grad_ = block_input_grad; }
  const Tensor& get_residual2_grad() const { return residual2_grad_; }
  void set_residual2_grad(const Tensor& residual2_grad) { residual2_grad_ = residual2_grad; }
  const Tensor& get_branch_output_grad() const { return branch_output_grad_; }
  void set_branch_output_grad(const Tensor& branch_output_grad) { branch_output_grad_ = branch_output_grad; }
  const Tensor& get_mlp_up_output_grad() const { return mlp_up_output_grad_; }
  void set_mlp_up_output_grad(const Tensor& mlp_up_output_grad) { mlp_up_output_grad_ = mlp_up_output_grad; }
  const Tensor& get_ln_output_grad() const { return ln_output_grad_; }
  void set_ln_output_grad(const Tensor& ln_output_grad) { ln_output_grad_ = ln_output_grad; }
  const Tensor& get_attention_output_grad() const { return attention_output_grad_; }
  void set_attention_output_grad(const Tensor& attention_output_grad) { attention_output_grad_ = attention_output_grad; }
  const Tensor& get_qkv_grad() const { return qkv_grad_; }
  void set_qkv_grad(const Tensor& qkv_grad) { qkv_grad_ = qkv_grad; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_WORKSPACE_CUH
