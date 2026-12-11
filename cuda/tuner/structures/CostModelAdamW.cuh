// CostModelAdamW.cuh: what AdamW keeps for the whole cost model.
#ifndef TUNER_STRUCTURES_COST_MODEL_ADAMW_CUH
#define TUNER_STRUCTURES_COST_MODEL_ADAMW_CUH

#include <vector>

#include "../../common/tensor.cuh"
#include "AdamW8bitState.cuh"

namespace tuner {

/// What AdamW reads and writes for the whole model: a state for each of its tensors, and where the norm of all the
/// gradients together is worked out.
class CostModelAdamW {
 private:
  std::vector<AdamW8bitState> adamw_8bit_states_;  // One for each of the model's tensors.
  Tensor gradient_norm_;  // {1} float: the norm of all the gradients together, which the step clips them by.
  Tensor gradient_norm_block_sums_;  // {2, GRAD_NORM_BF16_BLOCKS} float: what the norm's kernel adds up in.

 public:
  const std::vector<AdamW8bitState>& get_adamw_8bit_states() const { return adamw_8bit_states_; }
  void set_adamw_8bit_states(const std::vector<AdamW8bitState>& adamw_8bit_states) { adamw_8bit_states_ = adamw_8bit_states; }
  const Tensor& get_gradient_norm() const { return gradient_norm_; }
  void set_gradient_norm(const Tensor& gradient_norm) { gradient_norm_ = gradient_norm; }
  const Tensor& get_gradient_norm_block_sums() const { return gradient_norm_block_sums_; }
  void set_gradient_norm_block_sums(const Tensor& gradient_norm_block_sums) { gradient_norm_block_sums_ = gradient_norm_block_sums; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_ADAMW_CUH
