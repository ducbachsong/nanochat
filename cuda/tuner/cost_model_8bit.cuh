// cost_model_8bit.cuh: the tuner's cost model, a small transformer that predicts how fast a setting runs, and
// everything that trains it. It is built like main's model_8bit.cuh: every matrix product runs in 8 bits (FP8 E4M3)
// on the H100's tensor cores, while the parameters, their gradients and the activations stay in bfloat16.
//
// A setting goes in as its token ids, one for each knob's value, with no order between them. A summary token is added
// after them, and the transformer's blocks let every token look at every other one, so the model can learn how the
// knobs work together. The summary token's row comes out of the blocks, and the score head turns it into the setting's
// predicted score. Settings are compared only within one shape, so the loss ranks the scores within each shape's group
// of settings.
//
// Below, tokens is knob_count + 1.
//
//     tensor                                 type in memory                  shape
//     token_ids                              int                             {settings, knob_count}
//     embedding_table                        bfloat16                        {vocab_size, embedding_dim}
//     summary_token                          bfloat16                        {1, embedding_dim}
//     tokens, block outputs, layer norms     bfloat16                        {settings, tokens, embedding_dim}
//     qkv                                    bfloat16                        {settings, tokens, 3 x embedding_dim}
//     query, key, value                      E4M3, one float scale a row     {settings, heads, tokens, head_size}
//     attention probabilities                float                           {settings, heads, tokens, tokens}
//     mlp_up_output, gelu_output             bfloat16                        {settings, tokens, 4 x embedding_dim}
//     summary                                bfloat16                        {settings, 1, embedding_dim}
//     scores, scores_grad, real_scores       float                           {settings}, each shape's settings together
//     losses                                 float                           {shapes}
//     parameters, gradients                  bfloat16                        each tensor its own shape
//     master parameters                      float                           each parameter's shape
//     AdamW's moments                        E4M3, one float scale a warp    each parameter's shape
#ifndef TUNER_COST_MODEL_8BIT_CUH
#define TUNER_COST_MODEL_8BIT_CUH

#include <cstddef>
#include <vector>

#include "../common/tensor.cuh"
#include "../kernels/adamw_8bit.cuh"
#include "../kernels/attention_8bit.cuh"
#include "../kernels/bidirectional_attention_8bit.cuh"
#include "../kernels/gelu_8bit.cuh"
#include "../kernels/grad_norm.cuh"
#include "../kernels/layer_norm.cuh"
#include "../kernels/linear_8bit.cuh"
#include "../kernels/ranking_loss.cuh"
#include "../kernels/residual.cuh"
#include "../kernels/score_head.cuh"
#include "../kernels/summary_token.cuh"
#include "../kernels/token_embedding.cuh"
#include "config/config.h"
#include "structures/AdamW8bitState.cuh"
#include "structures/CostModel.cuh"
#include "structures/CostModelActivations.cuh"
#include "structures/CostModelAdamW.cuh"
#include "structures/CostModelBlock.cuh"
#include "structures/CostModelBlockActivations.cuh"
#include "structures/CostModelTraining.cuh"
#include "structures/CostModelWorkspace.cuh"
#include "structures/TrainStepResult.h"

namespace tuner {

// The score bias's values: only the first is used, but AdamW steps a tensor 4 values at a time.
constexpr std::size_t score_bias_size = 4;

TrainStepResult run_train_step(const CostModel& cost_model, const CostModel& gradients, const CostModelAdamW& cost_model_adamw, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, std::size_t settings_per_shape, int step_number, float learning_rate);
void run_forward(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace);
void run_block_forward(const Tensor& output, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace);
float run_ranking_loss(const CostModelActivations& activations, const Tensor& real_scores, const CostModelWorkspace& workspace, std::size_t settings_per_shape);
void run_backward(const CostModel& gradients, const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace);
void run_block_backward(const Tensor& input_grad, const CostModelBlock& block_gradients, const Tensor& output_grad, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace);
void run_adamw_step(const CostModelAdamW& cost_model_adamw, int step_number, float learning_rate);
CostModelTraining make_cost_model_training(std::size_t vocab_size);
CostModel make_cost_model(std::size_t vocab_size);
void init_cost_model(const CostModel& cost_model);
CostModelAdamW make_cost_model_adamw(const CostModel& cost_model, const CostModel& gradients);
std::vector<Tensor> list_tensors(const CostModel& cost_model);
AdamW8bitState make_adamw_8bit_state(const Tensor& parameter, const Tensor& gradient);
CostModelActivations make_cost_model_activations(std::size_t settings, std::size_t knob_count);
CostModelWorkspace make_cost_model_workspace(std::size_t settings, std::size_t knob_count, std::size_t settings_per_shape);

/// Trains the model one step on a batch of timed settings and returns the batch's loss before the step and the
/// gradients' norm: the forward, the loss, the backward, then one AdamW step. The step's time is left for the caller.
///
///   cost_model           the model's parameters; the step changes them
///   gradients            the parameters' gradients, all 0 before; they are 0 again after the step
///   cost_model_adamw     AdamW's state for each of the model's tensors; the step changes it
///   activations          its token_ids hold the batch's settings, one shape's after another; the rest is written
///   workspace            the buffers the steps share, used only inside this call
///   real_scores          {settings} float: each setting's real score, in the same order as token_ids
///   settings_per_shape   how many settings each shape has in the batch
///   step_number          which step this is, from 1
///   learning_rate        how far this step moves the parameters, from the schedule
inline TrainStepResult run_train_step(const CostModel& cost_model, const CostModel& gradients, const CostModelAdamW& cost_model_adamw, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, std::size_t settings_per_shape, int step_number, float learning_rate) {
  run_forward(cost_model, activations, workspace);
  const float loss = run_ranking_loss(activations, real_scores, workspace, settings_per_shape);
  run_backward(gradients, cost_model, activations, workspace);
  // AdamW's states hold the model's own tensors, so its step moves the model.
  run_adamw_step(cost_model_adamw, step_number, learning_rate);

  const Tensor& gradient_norm = cost_model_adamw.get_gradient_norm();
  const std::vector<float> gradient_norm_values = gradient_norm.tolist<float>();
  TrainStepResult train_step_result;
  train_step_result.set_loss(loss);
  train_step_result.set_gradient_norm(gradient_norm_values[0]);
  return train_step_result;
}

/// Works out every setting's predicted score: each token's row from the table, the summary token after them, the
/// blocks one after another, then the summary token's row through the final layer norm and the score head.
///
///   cost_model    the model's parameters
///   activations   its token_ids are read; everything else in it is written
///   workspace     the buffers the blocks and the score head share, used only inside this call
inline void run_forward(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  const Tensor& token_ids = activations.get_token_ids();
  const std::size_t settings = token_ids.size(0);

  // Each token's row from the table, found by its token id, and the summary token last.
  const Tensor& tokens = activations.get_tokens();
  const Tensor& embedding_table = cost_model.get_embedding_table();
  const Tensor& summary_token = cost_model.get_summary_token();
  token_embedding_forward(tokens, token_ids, embedding_table, summary_token);

  // The blocks, each one's output the next one's input.
  Tensor block_input = tokens;
  for (std::size_t block_index = 0; block_index < block_count; ++block_index) {
    const CostModelBlock& block = cost_model.get_block(block_index);
    const CostModelBlockActivations& block_activations = activations.get_block_activations(block_index);
    const Tensor& block_output = activations.get_block_output(block_index);
    run_block_forward(block_output, block_input, block, block_activations, workspace);
    block_input = block_output;
  }

  // Only the summary token's row goes on to the score: through the blocks it has taken in every knob's token.
  const Tensor& summary = activations.get_summary();
  summary_token_forward(summary, block_input);

  const Tensor& lnf_weight = cost_model.get_lnf_weight();
  const Tensor& lnf_bias = cost_model.get_lnf_bias();
  const Tensor& lnf_output = activations.get_lnf_output();
  const Tensor& lnf_mean = activations.get_lnf_mean();
  const Tensor& lnf_rstd = activations.get_lnf_rstd();
  layer_norm_bf16_forward(lnf_output, lnf_mean, lnf_rstd, summary, lnf_weight, lnf_bias);

  // The score head: the linear layer and its GELU as one product, then the score.
  const Tensor& readout_weight = cost_model.get_readout_weight();
  const Tensor& readout_bias = cost_model.get_readout_bias();
  const Tensor& readout_input = activations.get_readout_input();
  const Tensor& readout_hidden = activations.get_readout_hidden();
  const Linear8bitWorkspace& readout_linear = workspace.get_readout_linear();
  const Tensor lnf_output_rows = lnf_output.view({settings, embedding_dim});
  gelu_8bit_forward(readout_input, readout_hidden, lnf_output_rows, readout_weight, readout_bias, readout_linear);

  const Tensor& score_weight = cost_model.get_score_weight();
  const Tensor& score_bias = cost_model.get_score_bias();
  const Tensor& scores = activations.get_scores();
  score_head_forward(scores, readout_hidden, score_weight, score_bias);
}

/// Runs one transformer block over the settings' tokens and writes its output: attention between the tokens, then the
/// MLP, each added back onto what came in. Keeps in block_activations what the block's backward reads.
///
///   output              {settings, knob_count + 1, embedding_dim}: written
///   input               the tokens coming into the block, the same shape as output
///   block               the block's parameters
///   block_activations   what this block keeps for its backward; written
///   workspace           the buffers every block shares, used only inside this call
inline void run_block_forward(const Tensor& output, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace) {
  // The attention branch: each token takes in what every other token holds.
  const Tensor& ln1_weight = block.get_ln1_weight();
  const Tensor& ln1_bias = block.get_ln1_bias();
  const Tensor& ln1_output = block_activations.get_ln1_output();
  const Tensor& ln1_mean = block_activations.get_ln1_mean();
  const Tensor& ln1_rstd = block_activations.get_ln1_rstd();
  layer_norm_bf16_forward(ln1_output, ln1_mean, ln1_rstd, input, ln1_weight, ln1_bias);

  const Tensor& qkv_weight = block.get_qkv_weight();
  const Tensor& qkv_bias = block.get_qkv_bias();
  const Tensor& qkv = workspace.get_qkv();
  const Linear8bitWorkspace& qkv_linear = workspace.get_qkv_linear();
  linear_8bit_forward(qkv, ln1_output, qkv_weight, qkv_bias, qkv_linear);

  // The attention rounds query, key and value to 8 bits and keeps those copies, not qkv: qkv is in the workspace,
  // written over by the next block.
  const Tensor& attention_output = block_activations.get_attention_output();
  const Tensor& attention_probabilities = block_activations.get_attention_probabilities();
  const Tensor& query_8bit = block_activations.get_query_8bit();
  const Tensor& key_8bit = block_activations.get_key_8bit();
  const Tensor& value_8bit = block_activations.get_value_8bit();
  const Tensor& query_scales = block_activations.get_query_scales();
  const Tensor& key_scales = block_activations.get_key_scales();
  const Tensor& value_scales = block_activations.get_value_scales();
  bidirectional_attention_8bit_forward(attention_output, attention_probabilities, query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales, qkv);

  const Tensor& attention_out_weight = block.get_attention_out_weight();
  const Tensor& attention_out_bias = block.get_attention_out_bias();
  const Tensor& branch_output = workspace.get_branch_output();
  const Linear8bitWorkspace& attention_out_linear = workspace.get_attention_out_linear();
  linear_8bit_forward(branch_output, attention_output, attention_out_weight, attention_out_bias, attention_out_linear);

  const Tensor& residual2 = block_activations.get_residual2();
  residual_bf16_forward(residual2, input, branch_output);

  // The MLP branch, which works on each token alone. mlp_up and its GELU run as one product.
  const Tensor& ln2_weight = block.get_ln2_weight();
  const Tensor& ln2_bias = block.get_ln2_bias();
  const Tensor& ln2_output = block_activations.get_ln2_output();
  const Tensor& ln2_mean = block_activations.get_ln2_mean();
  const Tensor& ln2_rstd = block_activations.get_ln2_rstd();
  layer_norm_bf16_forward(ln2_output, ln2_mean, ln2_rstd, residual2, ln2_weight, ln2_bias);

  const Tensor& mlp_up_weight = block.get_mlp_up_weight();
  const Tensor& mlp_up_bias = block.get_mlp_up_bias();
  const Tensor& mlp_up_output = block_activations.get_mlp_up_output();
  const Tensor& gelu_output = block_activations.get_gelu_output();
  const Linear8bitWorkspace& mlp_up_linear = workspace.get_mlp_up_linear();
  gelu_8bit_forward(mlp_up_output, gelu_output, ln2_output, mlp_up_weight, mlp_up_bias, mlp_up_linear);

  const Tensor& mlp_down_weight = block.get_mlp_down_weight();
  const Tensor& mlp_down_bias = block.get_mlp_down_bias();
  const Linear8bitWorkspace& mlp_down_linear = workspace.get_mlp_down_linear();
  linear_8bit_forward(branch_output, gelu_output, mlp_down_weight, mlp_down_bias, mlp_down_linear);

  residual_bf16_forward(output, residual2, branch_output);
}

/// Works out the loss of the forward's scores and how it changes with each score, and returns the loss: the mean over
/// the shapes. Within each shape the loss compares how the scores rank the settings with how their real scores do, and
/// adds a small squared error so the scores also stay near the real ones.
///
///   activations          its scores are read
///   real_scores          {settings} float: each setting's real score, in the same order as the scores
///   workspace            its scores_grad and losses are written
///   settings_per_shape   how many settings each shape has; the settings come one shape after another
inline float run_ranking_loss(const CostModelActivations& activations, const Tensor& real_scores, const CostModelWorkspace& workspace, std::size_t settings_per_shape) {
  const Tensor& scores = activations.get_scores();
  const Tensor& scores_grad = workspace.get_scores_grad();
  const Tensor& losses = workspace.get_losses();
  const std::size_t shapes = losses.numel();
  ranking_loss_forward_backward(losses, scores_grad, scores, real_scores, settings_per_shape, ranking_temperature, regression_weight);

  const std::vector<float> shape_losses = losses.tolist<float>();
  float loss_sum = 0.0f;
  for (const float shape_loss : shape_losses) loss_sum += shape_loss;
  return loss_sum / static_cast<float>(shapes);
}

/// Works out every parameter's gradient from the loss's gradient of the scores, going through the forward's steps in
/// reverse: the score head, the final layer norm, the blocks from the last to the first, then the embedding table and
/// the summary token.
///
///   gradients     where every gradient goes; must be 0 before, since some are added onto
///   cost_model    the model's parameters
///   activations   what the forward kept
///   workspace     its scores_grad is read; its other gradient buffers are used only inside this call
inline void run_backward(const CostModel& gradients, const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  const Tensor& token_ids = activations.get_token_ids();
  const std::size_t settings = token_ids.size(0);

  // The score head: the gradient of the GELU's input, and the gradients of the score's weight and bias.
  const Tensor& readout_input_grad = workspace.get_readout_input_grad();
  const Tensor& score_weight_grad = gradients.get_score_weight();
  const Tensor& score_bias_grad = gradients.get_score_bias();
  const Tensor& scores_grad = workspace.get_scores_grad();
  const Tensor& readout_input = activations.get_readout_input();
  const Tensor& readout_hidden = activations.get_readout_hidden();
  const Tensor& score_weight = cost_model.get_score_weight();
  score_head_backward(readout_input_grad, score_weight_grad, score_bias_grad, scores_grad, readout_input, readout_hidden, score_weight);

  // The score head's linear layer, back to the final layer norm's output.
  const Tensor& lnf_output_grad = workspace.get_lnf_output_grad();
  const Tensor& readout_weight_grad = gradients.get_readout_weight();
  const Tensor& readout_bias_grad = gradients.get_readout_bias();
  const Tensor& lnf_output = activations.get_lnf_output();
  const Tensor& readout_weight = cost_model.get_readout_weight();
  const Linear8bitWorkspace& readout_linear = workspace.get_readout_linear();
  const Tensor lnf_output_rows = lnf_output.view({settings, embedding_dim});
  linear_8bit_backward(lnf_output_grad, readout_weight_grad, readout_bias_grad, readout_input_grad, lnf_output_rows, readout_weight, readout_linear);

  // The final layer norm adds its input's gradient onto summary_grad, so summary_grad starts at 0.
  const Tensor& summary_grad = workspace.get_summary_grad();
  const Tensor& lnf_weight_grad = gradients.get_lnf_weight();
  const Tensor& lnf_bias_grad = gradients.get_lnf_bias();
  const Tensor& summary = activations.get_summary();
  const Tensor& lnf_weight = cost_model.get_lnf_weight();
  const Tensor& lnf_mean = activations.get_lnf_mean();
  const Tensor& lnf_rstd = activations.get_lnf_rstd();
  const Tensor lnf_output_grad_rows = lnf_output_grad.view({settings, 1, embedding_dim});
  summary_grad.zero_();
  layer_norm_bf16_backward(summary_grad, lnf_weight_grad, lnf_bias_grad, lnf_output_grad_rows, summary, lnf_weight, lnf_mean, lnf_rstd);

  // Only the summary token's row went on to the score, so the last block's output gradient is the summary's gradient
  // at the summary token and 0 at every knob's token.
  Tensor output_grad = workspace.get_block_output_grad();
  Tensor input_grad = workspace.get_block_input_grad();
  summary_token_backward(output_grad, summary_grad);

  // The blocks from the last to the first. Each block's input gradient is the block before's output gradient, so the
  // two buffers swap after each block.
  const Tensor& tokens = activations.get_tokens();
  for (std::size_t step = 0; step < block_count; ++step) {
    const std::size_t block_index = block_count - 1 - step;
    const CostModelBlock& block_gradients = gradients.get_block(block_index);
    const CostModelBlock& block = cost_model.get_block(block_index);
    const CostModelBlockActivations& block_activations = activations.get_block_activations(block_index);
    const Tensor& block_input = block_index == 0 ? tokens : activations.get_block_output(block_index - 1);
    run_block_backward(input_grad, block_gradients, output_grad, block_input, block, block_activations, workspace);
    const Tensor next_output_grad = input_grad;
    input_grad = output_grad;
    output_grad = next_output_grad;
  }

  // The embedding table and the summary token, from the first block's input gradient.
  const Tensor& embedding_table_grad = gradients.get_embedding_table();
  const Tensor& summary_token_grad = gradients.get_summary_token();
  token_embedding_backward(embedding_table_grad, summary_token_grad, output_grad, token_ids);
}

/// Works out one block's gradients, going through run_block_forward's steps in reverse: the MLP branch, then the
/// attention branch. Writes the gradient of the block's input and adds the block's parameter gradients onto
/// block_gradients.
///
///   input_grad          {settings, knob_count + 1, embedding_dim}: written
///   block_gradients     where the block's parameter gradients are added
///   output_grad         the gradient of the block's output, the same shape as input_grad
///   input               the block's input in the forward
///   block               the block's parameters
///   block_activations   what this block's forward kept
///   workspace           the buffers every block shares, used only inside this call
inline void run_block_backward(const Tensor& input_grad, const CostModelBlock& block_gradients, const Tensor& output_grad, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace) {
  // The MLP branch. The output was residual2 plus the branch, so both get the output's gradient as it is.
  const Tensor& residual2_grad = workspace.get_residual2_grad();
  const Tensor& branch_output_grad = workspace.get_branch_output_grad();
  residual_bf16_backward(residual2_grad, branch_output_grad, output_grad);

  const Tensor& mlp_up_output_grad = workspace.get_mlp_up_output_grad();
  const Tensor& mlp_down_weight_grad = block_gradients.get_mlp_down_weight();
  const Tensor& mlp_down_bias_grad = block_gradients.get_mlp_down_bias();
  const Tensor& gelu_output = block_activations.get_gelu_output();
  const Tensor& mlp_down_weight = block.get_mlp_down_weight();
  const Tensor& mlp_up_output = block_activations.get_mlp_up_output();
  const Linear8bitWorkspace& mlp_down_linear = workspace.get_mlp_down_linear();
  gelu_8bit_backward(mlp_up_output_grad, mlp_down_weight_grad, mlp_down_bias_grad, branch_output_grad, gelu_output, mlp_down_weight, mlp_up_output, mlp_down_linear);

  const Tensor& ln_output_grad = workspace.get_ln_output_grad();
  const Tensor& mlp_up_weight_grad = block_gradients.get_mlp_up_weight();
  const Tensor& mlp_up_bias_grad = block_gradients.get_mlp_up_bias();
  const Tensor& ln2_output = block_activations.get_ln2_output();
  const Tensor& mlp_up_weight = block.get_mlp_up_weight();
  const Linear8bitWorkspace& mlp_up_linear = workspace.get_mlp_up_linear();
  linear_8bit_backward(ln_output_grad, mlp_up_weight_grad, mlp_up_bias_grad, mlp_up_output_grad, ln2_output, mlp_up_weight, mlp_up_linear);

  // The second layer norm adds its input's gradient onto residual2_grad, which already holds the residual's part.
  const Tensor& ln2_weight_grad = block_gradients.get_ln2_weight();
  const Tensor& ln2_bias_grad = block_gradients.get_ln2_bias();
  const Tensor& residual2 = block_activations.get_residual2();
  const Tensor& ln2_weight = block.get_ln2_weight();
  const Tensor& ln2_mean = block_activations.get_ln2_mean();
  const Tensor& ln2_rstd = block_activations.get_ln2_rstd();
  layer_norm_bf16_backward(residual2_grad, ln2_weight_grad, ln2_bias_grad, ln_output_grad, residual2, ln2_weight, ln2_mean, ln2_rstd);

  // The attention branch. residual2 was the input plus the branch, so both get residual2's gradient as it is.
  residual_bf16_backward(input_grad, branch_output_grad, residual2_grad);

  const Tensor& attention_output_grad = workspace.get_attention_output_grad();
  const Tensor& attention_out_weight_grad = block_gradients.get_attention_out_weight();
  const Tensor& attention_out_bias_grad = block_gradients.get_attention_out_bias();
  const Tensor& attention_output = block_activations.get_attention_output();
  const Tensor& attention_out_weight = block.get_attention_out_weight();
  const Linear8bitWorkspace& attention_out_linear = workspace.get_attention_out_linear();
  linear_8bit_backward(attention_output_grad, attention_out_weight_grad, attention_out_bias_grad, branch_output_grad, attention_output, attention_out_weight, attention_out_linear);

  const Tensor& qkv_grad = workspace.get_qkv_grad();
  const Tensor& attention_probabilities = block_activations.get_attention_probabilities();
  const Tensor& query_8bit = block_activations.get_query_8bit();
  const Tensor& key_8bit = block_activations.get_key_8bit();
  const Tensor& value_8bit = block_activations.get_value_8bit();
  const Tensor& query_scales = block_activations.get_query_scales();
  const Tensor& key_scales = block_activations.get_key_scales();
  const Tensor& value_scales = block_activations.get_value_scales();
  bidirectional_attention_8bit_backward(qkv_grad, attention_output_grad, attention_probabilities, query_8bit, key_8bit, value_8bit, query_scales, key_scales, value_scales);

  const Tensor& qkv_weight_grad = block_gradients.get_qkv_weight();
  const Tensor& qkv_bias_grad = block_gradients.get_qkv_bias();
  const Tensor& ln1_output = block_activations.get_ln1_output();
  const Tensor& qkv_weight = block.get_qkv_weight();
  const Linear8bitWorkspace& qkv_linear = workspace.get_qkv_linear();
  linear_8bit_backward(ln_output_grad, qkv_weight_grad, qkv_bias_grad, qkv_grad, ln1_output, qkv_weight, qkv_linear);

  // The first layer norm adds its input's gradient onto input_grad, which already holds the residual's part.
  const Tensor& ln1_weight_grad = block_gradients.get_ln1_weight();
  const Tensor& ln1_bias_grad = block_gradients.get_ln1_bias();
  const Tensor& ln1_weight = block.get_ln1_weight();
  const Tensor& ln1_mean = block_activations.get_ln1_mean();
  const Tensor& ln1_rstd = block_activations.get_ln1_rstd();
  layer_norm_bf16_backward(input_grad, ln1_weight_grad, ln1_bias_grad, ln_output_grad, input, ln1_weight, ln1_mean, ln1_rstd);
}

/// Moves every parameter one AdamW step against its gradient, then sets every gradient back to 0 for the next
/// backward. The gradients are first clipped together to max_gradient_norm, so one large step cannot throw the model
/// off.
///
///   cost_model_adamw   AdamW's state for each of the model's tensors
///   step_number        which step this is, from 1; AdamW uses it to correct its moments, which start at 0
///   learning_rate      how far this step moves the parameters, from the schedule
inline void run_adamw_step(const CostModelAdamW& cost_model_adamw, int step_number, float learning_rate) {
  // The norm of all the gradients together: from 0, each tensor's squares are added onto it in turn.
  const std::vector<AdamW8bitState>& adamw_8bit_states = cost_model_adamw.get_adamw_8bit_states();
  const Tensor& gradient_norm = cost_model_adamw.get_gradient_norm();
  const Tensor& gradient_norm_block_sums = cost_model_adamw.get_gradient_norm_block_sums();
  const GradNormBf16 gradient_norm_kernel(gradient_norm_block_sums);
  gradient_norm.zero_();
  for (const AdamW8bitState& adamw_8bit_state : adamw_8bit_states) {
    const Tensor& gradient = adamw_8bit_state.get_gradient();
    gradient_norm_kernel.add(gradient, gradient_norm);
  }

  // Each tensor's step, every one clipped by the same norm.
  const float* gradient_norm_data = gradient_norm.data();
  for (const AdamW8bitState& adamw_8bit_state : adamw_8bit_states) {
    const Tensor& parameter = adamw_8bit_state.get_parameter();
    const Tensor& gradient = adamw_8bit_state.get_gradient();
    const Tensor& master_parameter = adamw_8bit_state.get_master_parameter();
    const Tensor& m = adamw_8bit_state.get_m();
    const Tensor& m_scales = adamw_8bit_state.get_m_scales();
    const Tensor& sqrt_v = adamw_8bit_state.get_sqrt_v();
    const Tensor& sqrt_v_scales = adamw_8bit_state.get_sqrt_v_scales();
    nv_bfloat16* parameter_data = parameter.data_ptr<nv_bfloat16>();
    const nv_bfloat16* gradient_data = gradient.data_ptr<nv_bfloat16>();
    float* master_parameter_data = master_parameter.data();
    __nv_fp8_e4m3* m_data = m.data_ptr<__nv_fp8_e4m3>();
    float* m_scales_data = m_scales.data();
    __nv_fp8_e4m3* sqrt_v_data = sqrt_v.data_ptr<__nv_fp8_e4m3>();
    float* sqrt_v_scales_data = sqrt_v_scales.data();
    const std::size_t value_count = parameter.numel();
    // The kernel decays its first decayed_count values: all of a decayed tensor, none of any other.
    const bool is_decayed = adamw_8bit_state.is_decayed();
    const std::size_t decayed_count = is_decayed ? value_count : 0;
    adamw_update_8bit(parameter_data, gradient_data, m_data, m_scales_data, sqrt_v_data, sqrt_v_scales_data, value_count, decayed_count, gradient_norm_data, max_gradient_norm, learning_rate, adamw_beta1, adamw_beta2, adamw_eps, adamw_weight_decay, step_number, master_parameter_data);
    gradient.zero_();
  }
}

/// Makes the model ready to train: its parameters with their first values, their gradients at 0, and AdamW's state at
/// its start.
///
///   vocab_size   how many token ids there are, 0 included
inline CostModelTraining make_cost_model_training(std::size_t vocab_size) {
  const CostModel cost_model = make_cost_model(vocab_size);
  const CostModel gradients = make_cost_model(vocab_size);
  init_cost_model(cost_model);
  // After the first values, since AdamW's master copies start as them.
  const CostModelAdamW cost_model_adamw = make_cost_model_adamw(cost_model, gradients);

  CostModelTraining cost_model_training;
  cost_model_training.set_cost_model(cost_model);
  cost_model_training.set_gradients(gradients);
  cost_model_training.set_cost_model_adamw(cost_model_adamw);
  return cost_model_training;
}

/// Returns the model's tensors, every one 0 and in GPU memory of its own. The same shapes hold the parameters and the
/// gradients.
///
///   vocab_size   how many token ids there are, 0 included
inline CostModel make_cost_model(std::size_t vocab_size) {
  const std::size_t qkv_dim = 3 * embedding_dim;
  const std::size_t mlp_dim = 4 * embedding_dim;
  const Tensor embedding_table = Tensor::zeros({vocab_size, embedding_dim}, DType::BFloat16);
  const Tensor summary_token = Tensor::zeros({1, embedding_dim}, DType::BFloat16);

  std::vector<CostModelBlock> blocks(block_count);
  for (CostModelBlock& block : blocks) {
    const Tensor qkv_weight = Tensor::zeros({qkv_dim, embedding_dim}, DType::BFloat16);
    const Tensor attention_out_weight = Tensor::zeros({embedding_dim, embedding_dim}, DType::BFloat16);
    const Tensor mlp_up_weight = Tensor::zeros({mlp_dim, embedding_dim}, DType::BFloat16);
    const Tensor mlp_down_weight = Tensor::zeros({embedding_dim, mlp_dim}, DType::BFloat16);
    const Tensor qkv_bias = Tensor::zeros({qkv_dim}, DType::BFloat16);
    const Tensor attention_out_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor mlp_up_bias = Tensor::zeros({mlp_dim}, DType::BFloat16);
    const Tensor mlp_down_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln1_weight = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln1_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln2_weight = Tensor::zeros({embedding_dim}, DType::BFloat16);
    const Tensor ln2_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
    block.set_qkv_weight(qkv_weight);
    block.set_attention_out_weight(attention_out_weight);
    block.set_mlp_up_weight(mlp_up_weight);
    block.set_mlp_down_weight(mlp_down_weight);
    block.set_qkv_bias(qkv_bias);
    block.set_attention_out_bias(attention_out_bias);
    block.set_mlp_up_bias(mlp_up_bias);
    block.set_mlp_down_bias(mlp_down_bias);
    block.set_ln1_weight(ln1_weight);
    block.set_ln1_bias(ln1_bias);
    block.set_ln2_weight(ln2_weight);
    block.set_ln2_bias(ln2_bias);
  }

  const Tensor lnf_weight = Tensor::zeros({embedding_dim}, DType::BFloat16);
  const Tensor lnf_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
  const Tensor readout_weight = Tensor::zeros({embedding_dim, embedding_dim}, DType::BFloat16);
  const Tensor readout_bias = Tensor::zeros({embedding_dim}, DType::BFloat16);
  const Tensor score_weight = Tensor::zeros({embedding_dim}, DType::BFloat16);
  const Tensor score_bias = Tensor::zeros({score_bias_size}, DType::BFloat16);

  CostModel cost_model;
  cost_model.set_embedding_table(embedding_table);
  cost_model.set_summary_token(summary_token);
  cost_model.set_blocks(blocks);
  cost_model.set_lnf_weight(lnf_weight);
  cost_model.set_lnf_bias(lnf_bias);
  cost_model.set_readout_weight(readout_weight);
  cost_model.set_readout_bias(readout_bias);
  cost_model.set_score_weight(score_weight);
  cost_model.set_score_bias(score_bias);
  return cost_model;
}

/// Gives the model's parameters their first values. The table, the summary token and every weight start as small
/// random numbers, so no token or path outweighs the others; the layer norms start by leaving their input as it is,
/// scale 1 and shift 0; the biases stay at the 0 make_cost_model gave them.
///
///   cost_model   the parameters; written
inline void init_cost_model(const CostModel& cost_model) {
  Tensor::manual_seed(cost_model_seed);
  const Tensor& embedding_table = cost_model.get_embedding_table();
  const Tensor& summary_token = cost_model.get_summary_token();
  embedding_table.normal_(0.0f, init_std);
  summary_token.normal_(0.0f, init_std);

  const std::vector<CostModelBlock>& blocks = cost_model.get_blocks();
  for (const CostModelBlock& block : blocks) {
    const Tensor& qkv_weight = block.get_qkv_weight();
    const Tensor& attention_out_weight = block.get_attention_out_weight();
    const Tensor& mlp_up_weight = block.get_mlp_up_weight();
    const Tensor& mlp_down_weight = block.get_mlp_down_weight();
    const Tensor& ln1_weight = block.get_ln1_weight();
    const Tensor& ln2_weight = block.get_ln2_weight();
    qkv_weight.normal_(0.0f, init_std);
    attention_out_weight.normal_(0.0f, init_std);
    mlp_up_weight.normal_(0.0f, init_std);
    mlp_down_weight.normal_(0.0f, init_std);
    ln1_weight.fill_(1.0);
    ln2_weight.fill_(1.0);
  }

  const Tensor& lnf_weight = cost_model.get_lnf_weight();
  const Tensor& readout_weight = cost_model.get_readout_weight();
  const Tensor& score_weight = cost_model.get_score_weight();
  lnf_weight.fill_(1.0);
  readout_weight.normal_(0.0f, init_std);
  score_weight.normal_(0.0f, init_std);
}

/// Returns AdamW's state at its start: for each of the model's tensors, its master copy as the tensor's values and its
/// moments at 0; and the gradient norm's buffers.
///
///   cost_model   the parameters, with their first values
///   gradients    the gradients, each the shape of its parameter
inline CostModelAdamW make_cost_model_adamw(const CostModel& cost_model, const CostModel& gradients) {
  // Both lists come in the same order, so each parameter meets its own gradient.
  const std::vector<Tensor> parameters = list_tensors(cost_model);
  const std::vector<Tensor> parameter_gradients = list_tensors(gradients);
  std::vector<AdamW8bitState> adamw_8bit_states;
  for (std::size_t tensor_index = 0; tensor_index < parameters.size(); ++tensor_index) {
    const Tensor& parameter = parameters[tensor_index];
    const Tensor& gradient = parameter_gradients[tensor_index];
    const AdamW8bitState adamw_8bit_state = make_adamw_8bit_state(parameter, gradient);
    adamw_8bit_states.push_back(adamw_8bit_state);
  }

  const std::size_t gradient_norm_blocks = GRAD_NORM_BF16_BLOCKS;
  const Tensor gradient_norm = Tensor::zeros({1});
  const Tensor gradient_norm_block_sums = Tensor::zeros({2, gradient_norm_blocks});

  CostModelAdamW cost_model_adamw;
  cost_model_adamw.set_adamw_8bit_states(adamw_8bit_states);
  cost_model_adamw.set_gradient_norm(gradient_norm);
  cost_model_adamw.set_gradient_norm_block_sums(gradient_norm_block_sums);
  return cost_model_adamw;
}

/// Returns every one of the model's tensors, in the order a setting passes through them.
///
///   cost_model   the parameters or the gradients
inline std::vector<Tensor> list_tensors(const CostModel& cost_model) {
  const Tensor& embedding_table = cost_model.get_embedding_table();
  const Tensor& summary_token = cost_model.get_summary_token();
  std::vector<Tensor> tensors = {embedding_table, summary_token};

  const std::vector<CostModelBlock>& blocks = cost_model.get_blocks();
  for (const CostModelBlock& block : blocks) {
    const Tensor& ln1_weight = block.get_ln1_weight();
    const Tensor& ln1_bias = block.get_ln1_bias();
    const Tensor& qkv_weight = block.get_qkv_weight();
    const Tensor& qkv_bias = block.get_qkv_bias();
    const Tensor& attention_out_weight = block.get_attention_out_weight();
    const Tensor& attention_out_bias = block.get_attention_out_bias();
    const Tensor& ln2_weight = block.get_ln2_weight();
    const Tensor& ln2_bias = block.get_ln2_bias();
    const Tensor& mlp_up_weight = block.get_mlp_up_weight();
    const Tensor& mlp_up_bias = block.get_mlp_up_bias();
    const Tensor& mlp_down_weight = block.get_mlp_down_weight();
    const Tensor& mlp_down_bias = block.get_mlp_down_bias();
    const std::vector<Tensor> block_tensors = {ln1_weight, ln1_bias, qkv_weight, qkv_bias, attention_out_weight, attention_out_bias, ln2_weight, ln2_bias, mlp_up_weight, mlp_up_bias, mlp_down_weight, mlp_down_bias};
    for (const Tensor& block_tensor : block_tensors) tensors.push_back(block_tensor);
  }

  const Tensor& lnf_weight = cost_model.get_lnf_weight();
  const Tensor& lnf_bias = cost_model.get_lnf_bias();
  const Tensor& readout_weight = cost_model.get_readout_weight();
  const Tensor& readout_bias = cost_model.get_readout_bias();
  const Tensor& score_weight = cost_model.get_score_weight();
  const Tensor& score_bias = cost_model.get_score_bias();
  const std::vector<Tensor> head_tensors = {lnf_weight, lnf_bias, readout_weight, readout_bias, score_weight, score_bias};
  for (const Tensor& head_tensor : head_tensors) tensors.push_back(head_tensor);
  return tensors;
}

/// Returns AdamW's state at its start for one tensor: its master copy as the tensor's values, and its moments at 0.
///
///   parameter   the model's tensor, with its first values
///   gradient    its gradient, the same shape
inline AdamW8bitState make_adamw_8bit_state(const Tensor& parameter, const Tensor& gradient) {
  const Shape& shape = parameter.shape();
  const std::size_t value_count = parameter.numel();
  // One scale for each warp's values; the last warp may have fewer.
  const std::size_t values_per_scale = ADAMW_VALUES_PER_SCALE;
  const std::size_t scale_count = CEIL_DIV(value_count, values_per_scale);
  const Tensor master_parameter = parameter.to(DType::Float32);
  const Tensor m = Tensor::zeros(shape, DType::E4M3);
  const Tensor m_scales = Tensor::zeros({scale_count});
  const Tensor sqrt_v = Tensor::zeros(shape, DType::E4M3);
  const Tensor sqrt_v_scales = Tensor::zeros({scale_count});
  // As nanoGPT does: every matrix is decayed, the table and the summary token among them; no bias or layer norm is.
  const int dimension_count = parameter.dim();
  const bool is_decayed = dimension_count >= 2;

  AdamW8bitState adamw_8bit_state;
  adamw_8bit_state.set_parameter(parameter);
  adamw_8bit_state.set_gradient(gradient);
  adamw_8bit_state.set_master_parameter(master_parameter);
  adamw_8bit_state.set_m(m);
  adamw_8bit_state.set_m_scales(m_scales);
  adamw_8bit_state.set_sqrt_v(sqrt_v);
  adamw_8bit_state.set_sqrt_v_scales(sqrt_v_scales);
  adamw_8bit_state.set_is_decayed(is_decayed);
  return adamw_8bit_state;
}

/// Returns the buffers the forward writes and the backward reads, for a batch of this many settings. The products
/// take rows in multiples of ROUND_8BIT_ROW_LENGTH_MULTIPLE, so settings must be one too.
///
///   settings     how many settings the batch has
///   knob_count   how many knobs a setting has
inline CostModelActivations make_cost_model_activations(std::size_t settings, std::size_t knob_count) {
  const std::size_t token_count = knob_count + 1;
  const std::size_t mlp_dim = 4 * embedding_dim;
  const std::size_t head_size = ATTENTION_8BIT_HEAD_SIZE;
  const std::size_t head_count = embedding_dim / head_size;
  const Tensor token_ids = Tensor::zeros({settings, knob_count}, DType::Int32);
  const Tensor tokens = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);

  std::vector<CostModelBlockActivations> all_block_activations(block_count);
  std::vector<Tensor> block_outputs;
  for (CostModelBlockActivations& block_activations : all_block_activations) {
    const Tensor ln1_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor ln1_mean = Tensor::zeros({settings, token_count});
    const Tensor ln1_rstd = Tensor::zeros({settings, token_count});
    const Tensor attention_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor attention_probabilities = Tensor::zeros({settings, head_count, token_count, token_count});
    const Tensor query_8bit = Tensor::zeros({settings, head_count, token_count, head_size}, DType::E4M3);
    const Tensor key_8bit = Tensor::zeros({settings, head_count, token_count, head_size}, DType::E4M3);
    const Tensor value_8bit = Tensor::zeros({settings, head_count, token_count, head_size}, DType::E4M3);
    const Tensor query_scales = Tensor::zeros({settings, head_count, token_count});
    const Tensor key_scales = Tensor::zeros({settings, head_count, token_count});
    const Tensor value_scales = Tensor::zeros({settings, head_count, token_count});
    const Tensor residual2 = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor ln2_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    const Tensor ln2_mean = Tensor::zeros({settings, token_count});
    const Tensor ln2_rstd = Tensor::zeros({settings, token_count});
    const Tensor mlp_up_output = Tensor::zeros({settings, token_count, mlp_dim}, DType::BFloat16);
    const Tensor gelu_output = Tensor::zeros({settings, token_count, mlp_dim}, DType::BFloat16);
    block_activations.set_ln1_output(ln1_output);
    block_activations.set_ln1_mean(ln1_mean);
    block_activations.set_ln1_rstd(ln1_rstd);
    block_activations.set_attention_output(attention_output);
    block_activations.set_attention_probabilities(attention_probabilities);
    block_activations.set_query_8bit(query_8bit);
    block_activations.set_key_8bit(key_8bit);
    block_activations.set_value_8bit(value_8bit);
    block_activations.set_query_scales(query_scales);
    block_activations.set_key_scales(key_scales);
    block_activations.set_value_scales(value_scales);
    block_activations.set_residual2(residual2);
    block_activations.set_ln2_output(ln2_output);
    block_activations.set_ln2_mean(ln2_mean);
    block_activations.set_ln2_rstd(ln2_rstd);
    block_activations.set_mlp_up_output(mlp_up_output);
    block_activations.set_gelu_output(gelu_output);

    const Tensor block_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
    block_outputs.push_back(block_output);
  }

  const Tensor summary = Tensor::zeros({settings, 1, embedding_dim}, DType::BFloat16);
  const Tensor lnf_output = Tensor::zeros({settings, 1, embedding_dim}, DType::BFloat16);
  const Tensor lnf_mean = Tensor::zeros({settings, 1});
  const Tensor lnf_rstd = Tensor::zeros({settings, 1});
  const Tensor readout_input = Tensor::zeros({settings, embedding_dim}, DType::BFloat16);
  const Tensor readout_hidden = Tensor::zeros({settings, embedding_dim}, DType::BFloat16);
  const Tensor scores = Tensor::zeros({settings});

  CostModelActivations activations;
  activations.set_token_ids(token_ids);
  activations.set_tokens(tokens);
  activations.set_all_block_activations(all_block_activations);
  activations.set_block_outputs(block_outputs);
  activations.set_summary(summary);
  activations.set_lnf_output(lnf_output);
  activations.set_lnf_mean(lnf_mean);
  activations.set_lnf_rstd(lnf_rstd);
  activations.set_readout_input(readout_input);
  activations.set_readout_hidden(readout_hidden);
  activations.set_scores(scores);
  return activations;
}

/// Returns the buffers the forward, the loss and the backward share, for a batch of this many settings. Like the
/// activations, settings must be a multiple of ROUND_8BIT_ROW_LENGTH_MULTIPLE.
///
///   settings             how many settings the batch has
///   knob_count           how many knobs a setting has
///   settings_per_shape   how many settings each shape has in the batch
inline CostModelWorkspace make_cost_model_workspace(std::size_t settings, std::size_t knob_count, std::size_t settings_per_shape) {
  const std::size_t token_count = knob_count + 1;
  const std::size_t qkv_dim = 3 * embedding_dim;
  const std::size_t mlp_dim = 4 * embedding_dim;
  const std::size_t shapes = settings / settings_per_shape;
  // The blocks' products take every token of every setting as a row; the score head's takes one row a setting.
  const std::size_t token_rows = settings * token_count;
  const Tensor qkv = Tensor::zeros({settings, token_count, qkv_dim}, DType::BFloat16);
  const Tensor branch_output = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Linear8bitWorkspace qkv_linear(token_rows, embedding_dim, qkv_dim);
  const Linear8bitWorkspace attention_out_linear(token_rows, embedding_dim, embedding_dim);
  const Linear8bitWorkspace mlp_up_linear(token_rows, embedding_dim, mlp_dim);
  const Linear8bitWorkspace mlp_down_linear(token_rows, mlp_dim, embedding_dim);
  const Linear8bitWorkspace readout_linear(settings, embedding_dim, embedding_dim);
  const Tensor scores_grad = Tensor::zeros({settings});
  const Tensor losses = Tensor::zeros({shapes});
  const Tensor readout_input_grad = Tensor::zeros({settings, embedding_dim}, DType::BFloat16);
  const Tensor lnf_output_grad = Tensor::zeros({settings, embedding_dim}, DType::BFloat16);
  const Tensor summary_grad = Tensor::zeros({settings, 1, embedding_dim}, DType::BFloat16);
  const Tensor block_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor block_input_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor residual2_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor branch_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor mlp_up_output_grad = Tensor::zeros({settings, token_count, mlp_dim}, DType::BFloat16);
  const Tensor ln_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor attention_output_grad = Tensor::zeros({settings, token_count, embedding_dim}, DType::BFloat16);
  const Tensor qkv_grad = Tensor::zeros({settings, token_count, qkv_dim}, DType::BFloat16);

  CostModelWorkspace workspace;
  workspace.set_qkv(qkv);
  workspace.set_branch_output(branch_output);
  workspace.set_qkv_linear(qkv_linear);
  workspace.set_attention_out_linear(attention_out_linear);
  workspace.set_mlp_up_linear(mlp_up_linear);
  workspace.set_mlp_down_linear(mlp_down_linear);
  workspace.set_readout_linear(readout_linear);
  workspace.set_scores_grad(scores_grad);
  workspace.set_losses(losses);
  workspace.set_readout_input_grad(readout_input_grad);
  workspace.set_lnf_output_grad(lnf_output_grad);
  workspace.set_summary_grad(summary_grad);
  workspace.set_block_output_grad(block_output_grad);
  workspace.set_block_input_grad(block_input_grad);
  workspace.set_residual2_grad(residual2_grad);
  workspace.set_branch_output_grad(branch_output_grad);
  workspace.set_mlp_up_output_grad(mlp_up_output_grad);
  workspace.set_ln_output_grad(ln_output_grad);
  workspace.set_attention_output_grad(attention_output_grad);
  workspace.set_qkv_grad(qkv_grad);
  return workspace;
}

}  // namespace tuner

#endif  // TUNER_COST_MODEL_8BIT_CUH
