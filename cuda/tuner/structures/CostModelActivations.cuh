// CostModelActivations.cuh: what the cost model's forward writes for one batch of settings and keeps for its backward.
#ifndef TUNER_STRUCTURES_COST_MODEL_ACTIVATIONS_CUH
#define TUNER_STRUCTURES_COST_MODEL_ACTIVATIONS_CUH

#include <cstddef>
#include <vector>

#include "../../common/tensor.cuh"
#include "CostModelBlockActivations.cuh"

namespace tuner {

/// What the whole model's forward reads and keeps for its backward, for one batch of settings, in the order the
/// forward writes it. Below, tokens is knob_count + 1.
class CostModelActivations {
 private:
  Tensor token_ids_;  // {settings, knob_count} int: the forward's input, each setting's token ids.
  // {settings, knob_count} float: the forward's input too, a number knob's normalized value, 0 for a knob read by its
  // value.
  Tensor token_values_;
  // {settings, tokens, embedding_dim} bfloat16: each token's row from the table, plus its value times its row of
  // value_weight, the first block's input.
  Tensor tokens_;
  std::vector<CostModelBlockActivations> block_activations_;  // block_count of them: what each block keeps.
  std::vector<Tensor> block_outputs_;  // block_count of them, {settings, tokens, embedding_dim} bfloat16 each.
  Tensor summary_;  // {settings, 1, embedding_dim} bfloat16: the summary token's row out of the last block.
  Tensor lnf_output_;  // {settings, 1, embedding_dim} bfloat16: the final layer norm's output.
  Tensor lnf_mean_;  // {settings, 1} float
  Tensor lnf_rstd_;  // {settings, 1} float
  Tensor readout_input_;  // {settings, embedding_dim} bfloat16: the score head's GELU input.
  Tensor readout_hidden_;  // {settings, embedding_dim} bfloat16: the score head's GELU output.
  Tensor scores_;  // {settings} float: each setting's predicted score.

 public:
  const Tensor& get_token_ids() const { return token_ids_; }
  void set_token_ids(const Tensor& token_ids) { token_ids_ = token_ids; }
  const Tensor& get_token_values() const { return token_values_; }
  void set_token_values(const Tensor& token_values) { token_values_ = token_values; }
  const Tensor& get_tokens() const { return tokens_; }
  void set_tokens(const Tensor& tokens) { tokens_ = tokens; }
  const std::vector<CostModelBlockActivations>& get_all_block_activations() const { return block_activations_; }
  void set_all_block_activations(const std::vector<CostModelBlockActivations>& block_activations) { block_activations_ = block_activations; }
  const CostModelBlockActivations& get_block_activations(std::size_t block_index) const { return block_activations_[block_index]; }
  void set_block_activations(std::size_t block_index, const CostModelBlockActivations& block_activations) { block_activations_[block_index] = block_activations; }
  const std::vector<Tensor>& get_block_outputs() const { return block_outputs_; }
  void set_block_outputs(const std::vector<Tensor>& block_outputs) { block_outputs_ = block_outputs; }
  const Tensor& get_block_output(std::size_t block_index) const { return block_outputs_[block_index]; }
  void set_block_output(std::size_t block_index, const Tensor& block_output) { block_outputs_[block_index] = block_output; }
  const Tensor& get_summary() const { return summary_; }
  void set_summary(const Tensor& summary) { summary_ = summary; }
  const Tensor& get_lnf_output() const { return lnf_output_; }
  void set_lnf_output(const Tensor& lnf_output) { lnf_output_ = lnf_output; }
  const Tensor& get_lnf_mean() const { return lnf_mean_; }
  void set_lnf_mean(const Tensor& lnf_mean) { lnf_mean_ = lnf_mean; }
  const Tensor& get_lnf_rstd() const { return lnf_rstd_; }
  void set_lnf_rstd(const Tensor& lnf_rstd) { lnf_rstd_ = lnf_rstd; }
  const Tensor& get_readout_input() const { return readout_input_; }
  void set_readout_input(const Tensor& readout_input) { readout_input_ = readout_input; }
  const Tensor& get_readout_hidden() const { return readout_hidden_; }
  void set_readout_hidden(const Tensor& readout_hidden) { readout_hidden_ = readout_hidden; }
  const Tensor& get_scores() const { return scores_; }
  void set_scores(const Tensor& scores) { scores_ = scores; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_ACTIVATIONS_CUH
