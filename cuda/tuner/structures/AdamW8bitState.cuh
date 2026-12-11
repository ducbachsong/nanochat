// AdamW8bitState.cuh: what AdamW keeps for one of the cost model's tensors.
#ifndef TUNER_STRUCTURES_ADAMW_8BIT_STATE_CUH
#define TUNER_STRUCTURES_ADAMW_8BIT_STATE_CUH

#include "../../common/tensor.cuh"

namespace tuner {

/// What AdamW keeps for one of the model's tensors: the tensor and its gradient, its float master copy, and its two
/// moments in 8 bits.
class AdamW8bitState {
 private:
  Tensor parameter_;  // bfloat16: the model's own tensor, which each step rounds the master copy into.
  Tensor gradient_;  // bfloat16, the parameter's shape: the gradient the backward wrote.
  Tensor master_parameter_;  // float, the parameter's shape: what AdamW steps.
  Tensor m_;  // E4M3, the parameter's shape: the first moment, each value divided by its scale.
  Tensor m_scales_;  // {values / ADAMW_VALUES_PER_SCALE, rounded up} float: one scale for each warp's values.
  Tensor sqrt_v_;  // E4M3, the parameter's shape: the second moment's square root, each value divided by its scale.
  Tensor sqrt_v_scales_;  // The same shape as m_scales.
  bool is_decayed_ = false;  // Whether weight decay pulls the parameter a little toward 0 each step.

 public:
  const Tensor& get_parameter() const { return parameter_; }
  void set_parameter(const Tensor& parameter) { parameter_ = parameter; }
  const Tensor& get_gradient() const { return gradient_; }
  void set_gradient(const Tensor& gradient) { gradient_ = gradient; }
  const Tensor& get_master_parameter() const { return master_parameter_; }
  void set_master_parameter(const Tensor& master_parameter) { master_parameter_ = master_parameter; }
  const Tensor& get_m() const { return m_; }
  void set_m(const Tensor& m) { m_ = m; }
  const Tensor& get_m_scales() const { return m_scales_; }
  void set_m_scales(const Tensor& m_scales) { m_scales_ = m_scales; }
  const Tensor& get_sqrt_v() const { return sqrt_v_; }
  void set_sqrt_v(const Tensor& sqrt_v) { sqrt_v_ = sqrt_v; }
  const Tensor& get_sqrt_v_scales() const { return sqrt_v_scales_; }
  void set_sqrt_v_scales(const Tensor& sqrt_v_scales) { sqrt_v_scales_ = sqrt_v_scales; }
  bool is_decayed() const { return is_decayed_; }
  void set_is_decayed(bool is_decayed) { is_decayed_ = is_decayed; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_ADAMW_8BIT_STATE_CUH
