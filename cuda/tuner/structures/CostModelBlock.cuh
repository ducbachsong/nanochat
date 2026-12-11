// CostModelBlock.cuh: one transformer block of the cost model, its learned parameters.
#ifndef TUNER_STRUCTURES_COST_MODEL_BLOCK_CUH
#define TUNER_STRUCTURES_COST_MODEL_BLOCK_CUH

#include "../../common/tensor.cuh"

namespace tuner {

/// One transformer block's parameters, all bfloat16: the four matrices of its products, their biases, and the weights
/// and biases of its two layer norms. The gradients have the same shapes, so they are held in one of these too.
class CostModelBlock {
 private:
  Tensor qkv_weight_;  // {3 x embedding_dim, embedding_dim}: makes each token's query, key and value.
  Tensor attention_out_weight_;  // {embedding_dim, embedding_dim}: turns the attention's output back into a token's row.
  Tensor mlp_up_weight_;  // {4 x embedding_dim, embedding_dim}: widens each token's row before the GELU.
  Tensor mlp_down_weight_;  // {embedding_dim, 4 x embedding_dim}: narrows it back after the GELU.
  Tensor qkv_bias_;  // {3 x embedding_dim}
  Tensor attention_out_bias_;  // {embedding_dim}
  Tensor mlp_up_bias_;  // {4 x embedding_dim}
  Tensor mlp_down_bias_;  // {embedding_dim}
  Tensor ln1_weight_;  // {embedding_dim}: the layer norm before the attention.
  Tensor ln1_bias_;  // {embedding_dim}
  Tensor ln2_weight_;  // {embedding_dim}: the layer norm before the MLP.
  Tensor ln2_bias_;  // {embedding_dim}

 public:
  const Tensor& get_qkv_weight() const { return qkv_weight_; }
  void set_qkv_weight(const Tensor& qkv_weight) { qkv_weight_ = qkv_weight; }
  const Tensor& get_attention_out_weight() const { return attention_out_weight_; }
  void set_attention_out_weight(const Tensor& attention_out_weight) { attention_out_weight_ = attention_out_weight; }
  const Tensor& get_mlp_up_weight() const { return mlp_up_weight_; }
  void set_mlp_up_weight(const Tensor& mlp_up_weight) { mlp_up_weight_ = mlp_up_weight; }
  const Tensor& get_mlp_down_weight() const { return mlp_down_weight_; }
  void set_mlp_down_weight(const Tensor& mlp_down_weight) { mlp_down_weight_ = mlp_down_weight; }
  const Tensor& get_qkv_bias() const { return qkv_bias_; }
  void set_qkv_bias(const Tensor& qkv_bias) { qkv_bias_ = qkv_bias; }
  const Tensor& get_attention_out_bias() const { return attention_out_bias_; }
  void set_attention_out_bias(const Tensor& attention_out_bias) { attention_out_bias_ = attention_out_bias; }
  const Tensor& get_mlp_up_bias() const { return mlp_up_bias_; }
  void set_mlp_up_bias(const Tensor& mlp_up_bias) { mlp_up_bias_ = mlp_up_bias; }
  const Tensor& get_mlp_down_bias() const { return mlp_down_bias_; }
  void set_mlp_down_bias(const Tensor& mlp_down_bias) { mlp_down_bias_ = mlp_down_bias; }
  const Tensor& get_ln1_weight() const { return ln1_weight_; }
  void set_ln1_weight(const Tensor& ln1_weight) { ln1_weight_ = ln1_weight; }
  const Tensor& get_ln1_bias() const { return ln1_bias_; }
  void set_ln1_bias(const Tensor& ln1_bias) { ln1_bias_ = ln1_bias; }
  const Tensor& get_ln2_weight() const { return ln2_weight_; }
  void set_ln2_weight(const Tensor& ln2_weight) { ln2_weight_ = ln2_weight; }
  const Tensor& get_ln2_bias() const { return ln2_bias_; }
  void set_ln2_bias(const Tensor& ln2_bias) { ln2_bias_ = ln2_bias; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COST_MODEL_BLOCK_CUH
