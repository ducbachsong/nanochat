// CostModelTraining.cuh: the cost model as training holds it: its parameters, their gradients and AdamW's state.
#ifndef TUNER_STRUCTURES_COST_MODEL_TRAINING_CUH
#define TUNER_STRUCTURES_COST_MODEL_TRAINING_CUH

#include "CostModel.cuh"
#include "CostModelAdamW.cuh"

namespace tuner {

/// The model as training holds it: its parameters, their gradients and AdamW's state. AdamW's states hold the model's
/// own tensors (a copied Tensor shares its memory), so each AdamW step moves the parameters the forward reads.
class CostModelTraining {
 private:
  CostModel cost_model_;  // The parameters.
  CostModel gradients_;  // The gradients, each the shape of its parameter.
  CostModelAdamW cost_model_adamw_;  // AdamW's state for each of the model's tensors.

 public:
  const CostModel& get_cost_model() const { return cost_model_; }
  void set_cost_model(const CostModel& cost_model) { cost_model_ = cost_model; }
  const CostModel& get_gradients() const { return gradients_; }
  void set_gradients(const CostModel& gradients) { gradients_ = gradients; }
  const CostModelAdamW& get_cost_model_adamw() const { return cost_model_adamw_; }
  void set_cost_model_adamw(const CostModelAdamW& cost_model_adamw) { cost_model_adamw_ = cost_model_adamw; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_TRAINING_CUH
