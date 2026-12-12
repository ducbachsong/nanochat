// cost_model_8bit.cu: the program that tunes one kernel on the GPU, linked with every built copy of it, and its cost
// model, a small transformer that predicts how fast a setting runs, with everything that trains it.
//
// Each training step times the data set's next rows, which generate_dataset.h wrote in a random order, until
// batch_settings of them have run, then trains the model one step on them. Every setting is used for one step only.
//
// Every save_model_every steps, and once more when the training ends, it saves the model's parameters to
// cuda/tuner/models/<kernel>.bin: the tensor count, then for each tensor in list_tensors' order its number of
// dimensions, each dimension's size and its bytes for each value, all as 64-bit numbers, then its values as they are
// on the GPU.
//
// Before the training it picks a validation shape at random, its sizes from outside data_set_config.json's lists, so
// the model has never trained on it. It times one batch of settings at that shape, and prints the model's loss on it
// every validation_every steps and once more when the training ends.
//
// It times with the GPU's SM clock left free, as the GPU runs in use: a setting's time moves a little with the clock,
// which moves with power and heat, and the model learns through that noise.
//
// The build puts the kernel's run file in front of this file (nvcc -include), which gives kernel_name, KernelInput and
// the functions that time one setting, so this program tunes whichever kernel it is built for.
//
// The model is built like main's model_8bit.cuh: every matrix product runs in 8 bits (FP8 E4M3) on the H100's tensor
// cores, while the parameters, their gradients and the activations stay in bfloat16. A setting goes in as one token for
// each knob, with no order between them: a knob read by its value has a token id for each value, and a knob that is a
// number, such as a size, has one token id, with its normalized value times a learned row added to its row
// (token_embedding.cuh). A summary token is added after them, and the transformer's blocks let every token look at
// every other one, so the model can learn how the knobs work together. The summary token's row comes out of the
// blocks, and the score head turns it into the setting's predicted score.
//
// Each training step takes a batch of timed settings picked at random, whatever their shape, and the loss is the mean
// squared error of their scores.
//
// Below, tokens is knob_count + 1.
//
//     tensor                                 type in memory                  shape
//     token_ids                              int                             {settings, knob_count}
//     token_values                           float                           {settings, knob_count}
//     embedding_table, value_weight          bfloat16                        {vocab_size, embedding_dim}
//     summary_token                          bfloat16                        {1, embedding_dim}
//     tokens, block outputs, layer norms     bfloat16                        {settings, tokens, embedding_dim}
//     qkv                                    bfloat16                        {settings, tokens, 3 x embedding_dim}
//     query, key, value                      E4M3, one float scale a row     {settings, heads, tokens, head_size}
//     attention probabilities                float                           {settings, heads, tokens, tokens}
//     mlp_up_output, gelu_output             bfloat16                        {settings, tokens, 4 x embedding_dim}
//     summary                                bfloat16                        {settings, 1, embedding_dim}
//     scores, scores_grad, real_scores       float                           {settings}
//     loss                                   float                           {1}
//     parameters, gradients                  bfloat16                        each tensor its own shape
//     master parameters                      float                           each parameter's shape
//     AdamW's moments                        E4M3, one float scale a warp    each parameter's shape
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "../common/tensor.cuh"
#include "../kernels/adamw_8bit.cuh"
#include "../kernels/attention_8bit.cuh"
#include "../kernels/bidirectional_attention_8bit.cuh"
#include "../kernels/gelu_8bit.cuh"
#include "../kernels/grad_norm.cuh"
#include "../kernels/layer_norm.cuh"
#include "../kernels/linear_8bit.cuh"
#include "../kernels/mse_loss.cuh"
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
#include "structures/Error.h"
#include "structures/KernelBuildConfig.h"
#include "structures/KernelRunResult.h"
#include "structures/KernelSetting.h"
#include "structures/Knob.h"
#include "structures/Tokenizer.h"
#include "structures/TrainStepResult.h"
#include "structures/TrainingBatch.h"
#include "structures/ValidationResult.h"

namespace tuner {

// The learning rate's cosine needs it.
constexpr float pi = 3.14159265f;
// The score bias's values: only the first is used, but AdamW steps a tensor 4 values at a time.
constexpr std::size_t score_bias_size = 4;
// The GPU the tuner runs on.
constexpr int cuda_device = 0;
// The CUDA calls that read the GPU's SM count and its top SM clock, named in their errors.
constexpr const char* cuda_sm_count_name = "cudaDeviceGetAttribute";
constexpr const char* cuda_clock_rate_name = "cudaDeviceGetAttribute";
// The CUDA call that copies a tensor's values to the CPU for a save, named in its error.
constexpr const char* cuda_copy_name = "cudaMemcpy";

double compute_peak_fp8_tflops();
CostModelTraining make_cost_model_training(std::size_t vocab_size);
CostModel make_cost_model(std::size_t vocab_size);
void init_cost_model(const CostModel& cost_model);
CostModelAdamW make_cost_model_adamw(const CostModel& cost_model, const CostModel& gradients);
std::vector<Tensor> list_tensors(const CostModel& cost_model);
AdamW8bitState make_adamw_8bit_state(const Tensor& parameter, const Tensor& gradient);
CostModelActivations make_cost_model_activations(std::size_t settings, std::size_t knob_count);
CostModelWorkspace make_cost_model_workspace(std::size_t settings, std::size_t knob_count);
std::size_t count_parameters(const CostModel& cost_model);
int compute_train_steps(std::size_t parameter_count, std::size_t knob_count);
void print_training_setup(const std::string& settings_path, std::size_t knob_count, std::size_t vocab_size, std::size_t parameter_count, int train_steps, double peak_fp8_tflops);
std::vector<int> make_largest_shape(const KernelBuildConfig& kernel_build_config);
std::vector<int> make_validation_shape(const KernelBuildConfig& kernel_build_config, std::mt19937& validation_generator);
int pick_unlisted_size(const std::vector<int>& listed_sizes, std::mt19937& validation_generator);
TrainingBatch time_validation_settings(KernelInput& kernel_input, const Tokenizer& tokenizer, double peak_fp8_tflops, const std::vector<std::string>& knob_names, const std::string& settings_path, const std::vector<int>& validation_shape);
float real_score(double tflops, double peak_fp8_tflops);
std::string make_model_path();
TrainingBatch time_training_batch(KernelInput& kernel_input, const Tokenizer& tokenizer, double peak_fp8_tflops, const std::vector<std::string>& knob_names, std::ifstream& settings_file);
TrainStepResult train_cost_model_step(const CostModelTraining& cost_model_training, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, const TrainingBatch& training_batch, int step_number, int train_steps);
void copy_training_batch(const CostModelActivations& activations, const Tensor& real_scores, const TrainingBatch& training_batch);
float make_learning_rate(int step_number, int train_steps);
TrainStepResult run_train_step(const CostModel& cost_model, const CostModel& gradients, const CostModelAdamW& cost_model_adamw, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, int step_number, float learning_rate);
void run_forward(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace);
void run_block_forward(const Tensor& output, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace);
float run_loss(const CostModelActivations& activations, const Tensor& real_scores, const CostModelWorkspace& workspace);
void run_backward(const CostModel& gradients, const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace);
void run_block_backward(const Tensor& input_grad, const CostModelBlock& block_gradients, const Tensor& output_grad, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace);
void run_adamw_step(const CostModelAdamW& cost_model_adamw, int step_number, float learning_rate);
void print_train_step(const TrainStepResult& train_step_result, int step_number);
float measure_validation_loss(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, const TrainingBatch& validation_training_batch);
float run_validation_step(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores);
ValidationResult make_validation_result(const CostModelActivations& activations, const TrainingBatch& validation_training_batch, float validation_loss);
float convert_score_to_peak_percent(float score);
void print_validation_loss(const std::vector<int>& validation_shape, const ValidationResult& validation_result, int step_number);
void save_cost_model(const CostModel& cost_model, const std::string& model_path);
void write_number(std::ofstream& model_file, std::uint64_t number);
void write_tensor(std::ofstream& model_file, const Tensor& tensor);
void print_saved_model(const std::string& model_path, int step_number);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const std::string data_set_folder = default_data_set_folder;
    const std::string settings_path = data_set_folder + "/" + kernel_name + kernel_settings_extension;

    const Tokenizer tokenizer;
    const std::vector<std::string> knob_names = KernelSetting::get_all_knob_names(settings_path);
    const std::size_t knob_count = knob_names.size();
    const std::size_t vocab_size = tokenizer.get_vocab_size();
    // Every timed setting is compared with the tensor cores' peak at the GPU's top SM clock.
    const double peak_fp8_tflops = compute_peak_fp8_tflops();

    // The model, and the buffers of one batch, made once: every training step uses them.
    const CostModelTraining cost_model_training = make_cost_model_training(vocab_size);
    const CostModel& cost_model = cost_model_training.get_cost_model();
    const CostModelActivations activations = make_cost_model_activations(batch_settings, knob_count);
    const CostModelWorkspace workspace = make_cost_model_workspace(batch_settings, knob_count);
    const Tensor real_scores = Tensor::zeros({batch_settings});
    const std::size_t parameter_count = count_parameters(cost_model);
    const int train_steps = compute_train_steps(parameter_count, knob_count);
    print_training_setup(settings_path, knob_count, vocab_size, parameter_count, train_steps, peak_fp8_tflops);

    // The kernel's inputs, made once at the largest shape any run takes; each run reads only the part its shape needs.
    const KernelBuildConfig kernel_build_config = KernelBuildConfig::read_kernel_build_config(kernel_name);
    const std::vector<int> largest_shape = make_largest_shape(kernel_build_config);
    const std::size_t largest_m = static_cast<std::size_t>(largest_shape[0]);
    const std::size_t largest_n = static_cast<std::size_t>(largest_shape[1]);
    const std::size_t largest_k = static_cast<std::size_t>(largest_shape[2]);
    KernelInput kernel_input = init_kernel_input(largest_m, largest_n, largest_k);

    // The validation batch, timed once before the training at a shape the model never trains on. The model's loss on
    // it is measured every validation_every steps and once more at the end, which costs no new timing.
    std::mt19937 validation_generator(validation_seed);
    const std::vector<int> validation_shape = make_validation_shape(kernel_build_config, validation_generator);
    const TrainingBatch validation_training_batch = time_validation_settings(kernel_input, tokenizer, peak_fp8_tflops, knob_names, settings_path, validation_shape);

    // Each step trains on settings of its own: the data set's next rows, which generate_dataset.h made random. AdamW
    // counts its steps from 1: its first step divides by 1 - beta^step, which is 0 at step 0.
    std::ifstream settings_file = KernelSetting::open_settings_file(settings_path);
    const std::string model_path = make_model_path();
    int trained_steps = 0;
    for (int step_number = 1; step_number <= train_steps; ++step_number) {
      const TrainingBatch training_batch = time_training_batch(kernel_input, tokenizer, peak_fp8_tflops, knob_names, settings_file);
      // A batch short of batch_settings means the data set ran out: every setting in it is timed.
      const std::vector<float>& batch_real_scores = training_batch.get_real_scores();
      const bool is_batch_full = batch_real_scores.size() == batch_settings;
      if (!is_batch_full) break;
      const TrainStepResult train_step_result = train_cost_model_step(cost_model_training, activations, workspace, real_scores, training_batch, step_number, train_steps);
      print_train_step(train_step_result, step_number);
      trained_steps = step_number;
      const bool is_validation_step = step_number % validation_every == 0;
      if (is_validation_step) {
        const float validation_loss = measure_validation_loss(cost_model, activations, workspace, real_scores, validation_training_batch);
        const ValidationResult validation_result = make_validation_result(activations, validation_training_batch, validation_loss);
        print_validation_loss(validation_shape, validation_result, step_number);
      }
      const bool is_save_step = step_number % save_model_every == 0;
      if (is_save_step) {
        save_cost_model(cost_model, model_path);
        print_saved_model(model_path, step_number);
      }
    }
    // The last steps since the last save and the last validation, or every step when the data set ran out early.
    save_cost_model(cost_model, model_path);
    print_saved_model(model_path, trained_steps);
    const float final_validation_loss = measure_validation_loss(cost_model, activations, workspace, real_scores, validation_training_batch);
    const ValidationResult final_validation_result = make_validation_result(activations, validation_training_batch, final_validation_loss);
    print_validation_loss(validation_shape, final_validation_result, trained_steps);
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Returns the tensor cores' FP8 peak at the GPU's top SM clock, in TFLOP/s: the SMs x fp8_operations_per_sm_per_clock
/// x the top clock.
double compute_peak_fp8_tflops() {
  int sm_count = 0;
  const cudaError_t sm_count_result = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, cuda_device);
  if (sm_count_result != cudaSuccess) {
    const char* error_text = cudaGetErrorString(sm_count_result);
    throw Error(error_message::cuda_failed, cuda_sm_count_name, error_text);
  }
  int clock_khz = 0;
  const cudaError_t clock_result = cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, cuda_device);
  if (clock_result != cudaSuccess) {
    const char* error_text = cudaGetErrorString(clock_result);
    throw Error(error_message::cuda_failed, cuda_clock_rate_name, error_text);
  }
  const double clocks_per_second = static_cast<double>(clock_khz) * 1e3;
  const double operations_per_second = static_cast<double>(sm_count) * fp8_operations_per_sm_per_clock * clocks_per_second;
  return operations_per_second / 1e12;
}

/// Makes the model ready to train: its parameters with their first values, their gradients at 0, and AdamW's state at
/// its start.
///
///   vocab_size   how many token ids there are, 0 included
CostModelTraining make_cost_model_training(std::size_t vocab_size) {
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
CostModel make_cost_model(std::size_t vocab_size) {
  const std::size_t qkv_dim = 3 * embedding_dim;
  const std::size_t mlp_dim = 4 * embedding_dim;
  const Tensor embedding_table = Tensor::zeros({vocab_size, embedding_dim}, DType::BFloat16);
  const Tensor value_weight = Tensor::zeros({vocab_size, embedding_dim}, DType::BFloat16);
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
  cost_model.set_value_weight(value_weight);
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

/// Gives the model's parameters their first values. The table, value_weight, the summary token and every weight start
/// as small random numbers, so no token or path outweighs the others; the layer norms start by leaving their input as
/// it is, scale 1 and shift 0; the biases stay at the 0 make_cost_model gave them.
///
///   cost_model   the parameters; written
void init_cost_model(const CostModel& cost_model) {
  Tensor::manual_seed(cost_model_seed);
  const Tensor& embedding_table = cost_model.get_embedding_table();
  const Tensor& value_weight = cost_model.get_value_weight();
  const Tensor& summary_token = cost_model.get_summary_token();
  embedding_table.normal_(0.0f, init_std);
  value_weight.normal_(0.0f, init_std);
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
CostModelAdamW make_cost_model_adamw(const CostModel& cost_model, const CostModel& gradients) {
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
std::vector<Tensor> list_tensors(const CostModel& cost_model) {
  const Tensor& embedding_table = cost_model.get_embedding_table();
  const Tensor& value_weight = cost_model.get_value_weight();
  const Tensor& summary_token = cost_model.get_summary_token();
  std::vector<Tensor> tensors = {embedding_table, value_weight, summary_token};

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
AdamW8bitState make_adamw_8bit_state(const Tensor& parameter, const Tensor& gradient) {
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
CostModelActivations make_cost_model_activations(std::size_t settings, std::size_t knob_count) {
  const std::size_t token_count = knob_count + 1;
  const std::size_t mlp_dim = 4 * embedding_dim;
  const std::size_t head_size = ATTENTION_8BIT_HEAD_SIZE;
  const std::size_t head_count = embedding_dim / head_size;
  const Tensor token_ids = Tensor::zeros({settings, knob_count}, DType::Int32);
  const Tensor token_values = Tensor::zeros({settings, knob_count});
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
  activations.set_token_values(token_values);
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
///   settings     how many settings the batch has
///   knob_count   how many knobs a setting has
CostModelWorkspace make_cost_model_workspace(std::size_t settings, std::size_t knob_count) {
  const std::size_t token_count = knob_count + 1;
  const std::size_t qkv_dim = 3 * embedding_dim;
  const std::size_t mlp_dim = 4 * embedding_dim;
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
  const Tensor loss = Tensor::zeros({1});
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
  workspace.set_loss(loss);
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

/// Returns how many parameters the model has: the values in all its tensors.
///
///   cost_model   the model's parameters
std::size_t count_parameters(const CostModel& cost_model) {
  const std::vector<Tensor> tensors = list_tensors(cost_model);
  std::size_t parameter_count = 0;
  for (const Tensor& tensor : tensors) parameter_count += tensor.numel();
  return parameter_count;
}

/// Returns how many training steps the model's size calls for by Chinchilla's rule: tokens_per_parameter tokens for
/// each parameter, a setting knob_count + 1 tokens, and batch_settings settings a step.
///
///   parameter_count   how many parameters the model has, as count_parameters gives it
///   knob_count        how many knobs a setting has
int compute_train_steps(std::size_t parameter_count, std::size_t knob_count) {
  const std::size_t training_tokens = parameter_count * tokens_per_parameter;
  // A setting goes in as one token for each knob, then the summary token.
  const std::size_t tokens_per_setting = knob_count + 1;
  const std::size_t training_settings = training_tokens / tokens_per_setting;
  const std::size_t steps = training_settings / batch_settings;
  return static_cast<int>(steps);
}

/// Prints what the run is about to do, before its first timing: the kernel and its data set, the model's size, the
/// training's steps and settings, the learning rate's schedule, AdamW's settings, how each setting is timed, the GPU's
/// held clock and peak, and the random generators' starts.
///
///   settings_path     the data set's settings file
///   knob_count        how many knobs a setting has
///   vocab_size        how many token ids there are, 0 included
///   parameter_count   how many parameters the model has, as count_parameters gives it
///   train_steps       the training's steps, as compute_train_steps gives them
///   peak_fp8_tflops   the tensor cores' FP8 peak at the top SM clock, as compute_peak_fp8_tflops gives it
void print_training_setup(const std::string& settings_path, std::size_t knob_count, std::size_t vocab_size, std::size_t parameter_count, int train_steps, double peak_fp8_tflops) {
  const std::size_t training_settings = static_cast<std::size_t>(train_steps) * batch_settings;
  const std::size_t tokens_per_setting = knob_count + 1;
  std::printf("kernel   %s | data set %s | %zu knobs\n", kernel_name, settings_path.c_str(), knob_count);
  std::printf("model    %zu blocks | embedding_dim %zu | vocab_size %zu | %zu parameters\n", block_count, embedding_dim, vocab_size, parameter_count);
  std::printf("training %d steps x %zu settings = %zu settings | %zu tokens a parameter | %zu tokens a setting\n", train_steps, batch_settings, training_settings, tokens_per_parameter, tokens_per_setting);
  std::printf("lr       peak %.2e | min %.2e | %d warmup steps, then a cosine to step %d\n", adamw_learning_rate, min_learning_rate, warmup_steps, train_steps);
  std::printf("adamw    beta1 %.3f | beta2 %.3f | eps %.0e | weight decay %.3f | gradient norm clipped at %.2f\n", adamw_beta1, adamw_beta2, adamw_eps, adamw_weight_decay, max_gradient_norm);
  std::printf("timing   %d warmup runs, then %d timed runs a setting | a step's loss printed every %d steps\n", warmup_run_count, timed_run_count, print_loss_every);
  std::printf("gpu      SM clock free | FP8 peak %.1f TFLOP/s at the top SM clock\n", peak_fp8_tflops);
  std::printf("init     model seed %u | validation seed %u | init std %.3f | sizes as (log2 - %.1f) / %.1f\n", cost_model_seed, validation_seed, init_std, size_log2_mean, size_log2_spread);
  // The timing that follows takes long; flushing shows these lines before it starts.
  std::fflush(stdout);
}

/// Returns the largest shape any run takes, its m, n and k in that order: each size knob's largest value in
/// data_set_config.json. The validation shape's sizes lie between each list's smallest and largest, so it fits too.
///
///   kernel_build_config   the kernel, for its size knobs' lists of values
std::vector<int> make_largest_shape(const KernelBuildConfig& kernel_build_config) {
  int m = 0;
  int n = 0;
  int k = 0;
  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  for (const Knob& knob : knobs) {
    const std::string& knob_name = knob.get_name();
    const bool is_size = KernelSetting::is_shape_knob(knob_name);
    if (!is_size) continue;
    const std::vector<int>& listed_sizes = knob.get_values();
    const auto largest_place = std::max_element(listed_sizes.begin(), listed_sizes.end());
    const int largest_size = *largest_place;
    if (knob_name == m_knob_name) m = largest_size;
    if (knob_name == n_knob_name) n = largest_size;
    if (knob_name == k_knob_name) k = largest_size;
  }
  const std::vector<int> largest_shape = {m, n, k};
  return largest_shape;
}

/// Returns a shape the model has never trained on, its m, n and k in that order. Each size is picked at random from
/// outside its knob's list in data_set_config.json, between the list's smallest and largest; a knob with one value
/// keeps it.
///
///   kernel_build_config    the kernel, for its size knobs' lists of values
///   validation_generator   picks the sizes; it moves on
std::vector<int> make_validation_shape(const KernelBuildConfig& kernel_build_config, std::mt19937& validation_generator) {
  int m = 0;
  int n = 0;
  int k = 0;
  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  for (const Knob& knob : knobs) {
    const std::string& knob_name = knob.get_name();
    const bool is_size = KernelSetting::is_shape_knob(knob_name);
    if (!is_size) continue;
    const std::vector<int>& listed_sizes = knob.get_values();
    const int size = pick_unlisted_size(listed_sizes, validation_generator);
    if (knob_name == m_knob_name) m = size;
    if (knob_name == n_knob_name) n = size;
    if (knob_name == k_knob_name) k = size;
  }
  const std::vector<int> validation_shape = {m, n, k};
  return validation_shape;
}

/// Returns a size picked at random from the multiples of size_multiple between the listed sizes' smallest and largest
/// that are not listed. With none, there is one listed size, and it is returned: the other sizes make the shape new.
///
///   listed_sizes           the knob's sizes in data_set_config.json
///   validation_generator   picks the size; it moves on
int pick_unlisted_size(const std::vector<int>& listed_sizes, std::mt19937& validation_generator) {
  const auto smallest_place = std::min_element(listed_sizes.begin(), listed_sizes.end());
  const auto largest_place = std::max_element(listed_sizes.begin(), listed_sizes.end());
  const int smallest_size = *smallest_place;
  const int largest_size = *largest_place;
  std::vector<int> unlisted_sizes;
  for (int size = smallest_size; size <= largest_size; size += size_multiple) {
    const auto listed_place = std::find(listed_sizes.begin(), listed_sizes.end(), size);
    const bool is_listed = listed_place != listed_sizes.end();
    if (!is_listed) unlisted_sizes.push_back(size);
  }
  if (unlisted_sizes.empty()) return smallest_size;
  const std::size_t unlisted_count = unlisted_sizes.size();
  std::uniform_int_distribution<std::size_t> size_distribution(0, unlisted_count - 1);
  const std::size_t size_index = size_distribution(validation_generator);
  return unlisted_sizes[size_index];
}

/// Times settings at the validation shape until batch_settings of them have run, and returns them as one batch: their
/// token ids, token values and real scores. Each is a data set setting in the file's order moved to the validation
/// shape, its other knobs kept, and none is timed twice. The file is read batch_settings rows at a time.
///
///   kernel_input       what the kernel runs on; it changes
///   tokenizer          dictionary.json's tokenizer
///   peak_fp8_tflops    the tensor cores' FP8 peak at the top SM clock, as compute_peak_fp8_tflops gives it
///   knob_names         the knobs' names, in the order the settings give their values
///   settings_path      the data set's settings file
///   validation_shape   the validation shape's m, n and k, in that order
TrainingBatch time_validation_settings(KernelInput& kernel_input, const Tokenizer& tokenizer, double peak_fp8_tflops, const std::vector<std::string>& knob_names, const std::string& settings_path, const std::vector<int>& validation_shape) {
  // Two data set settings of different shapes but the same other knobs become the same setting at the validation shape.
  std::set<std::vector<int>> timed_knob_values;
  std::vector<int> token_ids;
  std::vector<float> token_values;
  std::vector<float> real_scores;
  std::ifstream settings_file = KernelSetting::open_settings_file(settings_path);
  std::vector<KernelSetting> next_kernel_settings = KernelSetting::take_next_settings(settings_file, batch_settings);
  while (!next_kernel_settings.empty() && real_scores.size() < batch_settings) {
    for (const KernelSetting& kernel_setting : next_kernel_settings) {
      const std::size_t validation_count = real_scores.size();
      if (validation_count == batch_settings) break;
      const KernelSetting validation_kernel_setting = kernel_setting.make_setting_at_shape(knob_names, validation_shape);
      const std::vector<int>& knob_values = validation_kernel_setting.get_knob_values();
      const bool is_timed = timed_knob_values.count(knob_values) > 0;
      if (is_timed) continue;
      timed_knob_values.insert(knob_values);

      const KernelRunResult kernel_run_result = KernelRunResult::time_kernel_setting(kernel_input, knob_names, validation_kernel_setting);
      const bool ran = kernel_run_result.has_run();
      if (!ran) continue;
      const double tflops = kernel_run_result.get_tflops();
      const float score = real_score(tflops, peak_fp8_tflops);
      const std::vector<int> setting_token_ids = tokenizer.convert_setting_to_token_ids(knob_names, knob_values);
      const std::vector<float> setting_token_values = tokenizer.convert_setting_to_token_values(knob_names, knob_values);
      for (const int token_id : setting_token_ids) token_ids.push_back(token_id);
      for (const float token_value : setting_token_values) token_values.push_back(token_value);
      real_scores.push_back(score);
    }
    next_kernel_settings = KernelSetting::take_next_settings(settings_file, batch_settings);
  }
  const std::size_t validation_count = real_scores.size();
  if (validation_count < batch_settings) throw Error(error_message::wrong_count, validation_batch_name, batch_settings, validation_count);

  TrainingBatch validation_training_batch;
  validation_training_batch.set_token_ids(token_ids);
  validation_training_batch.set_token_values(token_values);
  validation_training_batch.set_real_scores(real_scores);
  return validation_training_batch;
}

/// Returns a timed setting's real score, its TFLOP/s compared with the peak: ln(tflops / peak_fp8_tflops). 0 is the
/// peak itself, and each 1 below it is e times slower.
///
///   tflops            the setting's TFLOP/s, as KernelRunResult's get_tflops gives it
///   peak_fp8_tflops   the tensor cores' FP8 peak at the top SM clock, as compute_peak_fp8_tflops gives it
float real_score(double tflops, double peak_fp8_tflops) {
  return static_cast<float>(std::log(tflops / peak_fp8_tflops));
}

/// Returns the path the model's parameters are saved to: default_model_folder, the kernel's name and model_extension.
std::string make_model_path() {
  const std::string model_folder = default_model_folder;
  return model_folder + "/" + kernel_name + model_extension;
}

/// Times the data set's next settings until batch_settings of them have run, and returns them as one batch: their
/// token ids, token values and real scores. A batch with fewer means the data set ran out.
///
///   kernel_input      what the kernel runs on; it changes
///   tokenizer         dictionary.json's tokenizer
///   peak_fp8_tflops   the tensor cores' FP8 peak at the top SM clock, as compute_peak_fp8_tflops gives it
///   knob_names        the knobs' names, in the order the settings give their values
///   settings_file     the data set's settings file, as open_settings_file opens it; it moves past the rows read
TrainingBatch time_training_batch(KernelInput& kernel_input, const Tokenizer& tokenizer, double peak_fp8_tflops, const std::vector<std::string>& knob_names, std::ifstream& settings_file) {
  std::vector<int> token_ids;
  std::vector<float> token_values;
  std::vector<float> real_scores;
  // A setting that does not run leaves the batch short, so the next rows are read for the settings still missing.
  std::vector<KernelSetting> next_kernel_settings = KernelSetting::take_next_settings(settings_file, batch_settings);
  while (!next_kernel_settings.empty()) {
    for (const KernelSetting& kernel_setting : next_kernel_settings) {
      const KernelRunResult kernel_run_result = KernelRunResult::time_kernel_setting(kernel_input, knob_names, kernel_setting);
      const bool ran = kernel_run_result.has_run();
      if (!ran) continue;
      const double tflops = kernel_run_result.get_tflops();
      const float score = real_score(tflops, peak_fp8_tflops);
      const std::vector<int>& knob_values = kernel_setting.get_knob_values();
      const std::vector<int> setting_token_ids = tokenizer.convert_setting_to_token_ids(knob_names, knob_values);
      const std::vector<float> setting_token_values = tokenizer.convert_setting_to_token_values(knob_names, knob_values);
      for (const int token_id : setting_token_ids) token_ids.push_back(token_id);
      for (const float token_value : setting_token_values) token_values.push_back(token_value);
      real_scores.push_back(score);
    }
    const std::size_t missing_count = batch_settings - real_scores.size();
    next_kernel_settings = KernelSetting::take_next_settings(settings_file, missing_count);
  }

  TrainingBatch training_batch;
  training_batch.set_token_ids(token_ids);
  training_batch.set_token_values(token_values);
  training_batch.set_real_scores(real_scores);
  return training_batch;
}

/// Trains the model one step on a batch and returns what the step gave, its learning rate and its time included.
///
///   cost_model_training   the model, its gradients and AdamW's state; they change
///   activations           the batch's buffers; written
///   workspace             the buffers the step shares
///   real_scores           {batch_settings} float: the batch's real scores; written
///   training_batch        the batch, as time_training_batch gives it, with batch_settings settings
///   step_number           which step this is, from 1
///   train_steps           the training's steps in all, as compute_train_steps gives them
TrainStepResult train_cost_model_step(const CostModelTraining& cost_model_training, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, const TrainingBatch& training_batch, int step_number, int train_steps) {
  const CostModel& cost_model = cost_model_training.get_cost_model();
  const CostModel& gradients = cost_model_training.get_gradients();
  const CostModelAdamW& cost_model_adamw = cost_model_training.get_cost_model_adamw();
  // The step's time counts copying its batch to the GPU, not timing its settings. Reading the loss and the norm back
  // waits for the GPU, so the time includes the GPU's work.
  const auto start_time = std::chrono::steady_clock::now();
  copy_training_batch(activations, real_scores, training_batch);
  const float learning_rate = make_learning_rate(step_number, train_steps);
  TrainStepResult train_step_result = run_train_step(cost_model, gradients, cost_model_adamw, activations, workspace, real_scores, step_number, learning_rate);
  const auto end_time = std::chrono::steady_clock::now();
  const std::chrono::duration<double, std::milli> step_duration = end_time - start_time;
  const double milliseconds = step_duration.count();
  train_step_result.set_learning_rate(learning_rate);
  train_step_result.set_milliseconds(milliseconds);
  return train_step_result;
}

/// Copies a batch's token ids, token values and real scores to the GPU, where the model reads them.
///
///   activations      its token_ids and token_values are written
///   real_scores      {batch_settings} float: written
///   training_batch   the batch, with batch_settings settings
void copy_training_batch(const CostModelActivations& activations, const Tensor& real_scores, const TrainingBatch& training_batch) {
  const Tensor& token_ids = activations.get_token_ids();
  const Tensor& token_values = activations.get_token_values();
  const std::vector<int>& batch_token_ids = training_batch.get_token_ids();
  const std::vector<float>& batch_token_values = training_batch.get_token_values();
  const std::vector<float>& batch_real_scores = training_batch.get_real_scores();
  const int* batch_token_ids_data = batch_token_ids.data();
  const float* batch_token_values_data = batch_token_values.data();
  const float* batch_real_scores_data = batch_real_scores.data();
  token_ids.copy_from_cpu(batch_token_ids_data);
  token_values.copy_from_cpu(batch_token_values_data);
  real_scores.copy_from_cpu(batch_real_scores_data);
}

/// Returns a step's learning rate: a straight line up to adamw_learning_rate over the first warmup_steps steps, then
/// half a cosine down to min_learning_rate at train_steps, the last step.
///
///   step_number   which step this is, from 1
///   train_steps   the training's steps in all, as compute_train_steps gives them
float make_learning_rate(int step_number, int train_steps) {
  // A small learning rate at first, while AdamW's moments still know little, keeps the first steps from throwing the
  // model off.
  if (step_number <= warmup_steps) {
    const float warmup_share = static_cast<float>(step_number) / static_cast<float>(warmup_steps);
    return adamw_learning_rate * warmup_share;
  }
  // How far the step is from the warmup's end to the last step: 0 there, 1 at the last step.
  const float decay_steps = static_cast<float>(train_steps - warmup_steps);
  const float progress = static_cast<float>(step_number - warmup_steps) / decay_steps;
  const float cosine = 0.5f * (1.0f + std::cos(pi * progress));
  return min_learning_rate + cosine * (adamw_learning_rate - min_learning_rate);
}

/// Trains the model one step on a batch of timed settings and returns the batch's loss before the step and the
/// gradients' norm: the forward, the loss, the backward, then one AdamW step. The step's time is left for the caller.
///
///   cost_model         the model's parameters; the step changes them
///   gradients          the parameters' gradients, all 0 before; they are 0 again after the step
///   cost_model_adamw   AdamW's state for each of the model's tensors; the step changes it
///   activations        its token_ids and token_values hold the batch's settings; the rest is written
///   workspace          the buffers the steps share, used only inside this call
///   real_scores        {settings} float: each setting's real score, in the same order as token_ids
///   step_number        which step this is, from 1
///   learning_rate      how far this step moves the parameters, from the schedule
TrainStepResult run_train_step(const CostModel& cost_model, const CostModel& gradients, const CostModelAdamW& cost_model_adamw, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, int step_number, float learning_rate) {
  run_forward(cost_model, activations, workspace);
  const float loss = run_loss(activations, real_scores, workspace);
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

/// Works out every setting's predicted score: each token's row from the table plus its value times its row of
/// value_weight, the summary token after them, the blocks one after another, then the summary token's row through the
/// final layer norm and the score head.
///
///   cost_model    the model's parameters
///   activations   its token_ids and token_values are read; everything else in it is written
///   workspace     the buffers the blocks and the score head share, used only inside this call
void run_forward(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
  const Tensor& token_ids = activations.get_token_ids();
  const std::size_t settings = token_ids.size(0);

  // Each token's row from the table, found by its token id, plus its value times its row of value_weight, and the
  // summary token last.
  const Tensor& tokens = activations.get_tokens();
  const Tensor& token_values = activations.get_token_values();
  const Tensor& embedding_table = cost_model.get_embedding_table();
  const Tensor& value_weight = cost_model.get_value_weight();
  const Tensor& summary_token = cost_model.get_summary_token();
  token_embedding_forward(tokens, token_ids, token_values, embedding_table, value_weight, summary_token);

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
void run_block_forward(const Tensor& output, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace) {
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

/// Works out the loss of the forward's scores and how it changes with each score, and returns the loss: the mean
/// squared error of the scores against the real ones.
///
///   activations   its scores are read
///   real_scores   {settings} float: each setting's real score, in the same order as the scores
///   workspace     its scores_grad and loss are written
float run_loss(const CostModelActivations& activations, const Tensor& real_scores, const CostModelWorkspace& workspace) {
  const Tensor& scores = activations.get_scores();
  const Tensor& scores_grad = workspace.get_scores_grad();
  const Tensor& loss = workspace.get_loss();
  mse_loss_forward_backward(loss, scores_grad, scores, real_scores);

  const std::vector<float> loss_values = loss.tolist<float>();
  return loss_values[0];
}

/// Works out every parameter's gradient from the loss's gradient of the scores, going through the forward's steps in
/// reverse: the score head, the final layer norm, the blocks from the last to the first, then the embedding table,
/// value_weight and the summary token.
///
///   gradients     where every gradient goes; must be 0 before, since some are added onto
///   cost_model    the model's parameters
///   activations   what the forward kept
///   workspace     its scores_grad is read; its other gradient buffers are used only inside this call
void run_backward(const CostModel& gradients, const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace) {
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

  // The embedding table, value_weight and the summary token, from the first block's input gradient.
  const Tensor& embedding_table_grad = gradients.get_embedding_table();
  const Tensor& value_weight_grad = gradients.get_value_weight();
  const Tensor& summary_token_grad = gradients.get_summary_token();
  const Tensor& token_values = activations.get_token_values();
  token_embedding_backward(embedding_table_grad, value_weight_grad, summary_token_grad, output_grad, token_ids, token_values);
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
void run_block_backward(const Tensor& input_grad, const CostModelBlock& block_gradients, const Tensor& output_grad, const Tensor& input, const CostModelBlock& block, const CostModelBlockActivations& block_activations, const CostModelWorkspace& workspace) {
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
void run_adamw_step(const CostModelAdamW& cost_model_adamw, int step_number, float learning_rate) {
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

/// Prints a training step on a line of its own when it is a print_loss_every-th one: its number, its loss, the
/// gradients' norm before clipping, the learning rate, how long it took and how many settings a second it trained on.
///
///   train_step_result   what the step gave, as train_cost_model_step gives it
///   step_number         which step it was, from 1
void print_train_step(const TrainStepResult& train_step_result, int step_number) {
  const bool is_printed = step_number % print_loss_every == 0;
  if (!is_printed) return;
  const float loss = train_step_result.get_loss();
  const float gradient_norm = train_step_result.get_gradient_norm();
  const float learning_rate = train_step_result.get_learning_rate();
  const double milliseconds = train_step_result.get_milliseconds();
  const double settings = static_cast<double>(batch_settings);
  const double settings_per_second = settings * 1000.0 / milliseconds;
  std::printf("step %6d | loss %.4f | norm %.4f | lr %.2e | %.2f ms | %.0f settings/s\n", step_number, loss, gradient_norm, learning_rate, milliseconds, settings_per_second);
  // A pipe holds printed lines until its buffer fills; flushing shows each step as soon as it is trained.
  std::fflush(stdout);
}

/// Returns the model's loss on the validation batch, without training on it.
///
///   cost_model                  the model's parameters
///   activations                 the batch's buffers; written
///   workspace                   the buffers the forward shares
///   real_scores                 {batch_settings} float: the batch's real scores; written
///   validation_training_batch   the validation batch, as time_validation_settings gives it
float measure_validation_loss(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, const TrainingBatch& validation_training_batch) {
  copy_training_batch(activations, real_scores, validation_training_batch);
  return run_validation_step(cost_model, activations, workspace, real_scores);
}

/// Returns the model's loss on a batch without training on it: the forward and the loss only, so nothing changes.
///
///   cost_model    the model's parameters
///   activations   its token_ids and token_values hold the batch's settings; the rest is written
///   workspace     the buffers the steps share, used only inside this call
///   real_scores   {settings} float: each setting's real score, in the same order as token_ids
float run_validation_step(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores) {
  run_forward(cost_model, activations, workspace);
  return run_loss(activations, real_scores, workspace);
}

/// Returns what a measure on the validation batch gives: the loss, and the percent of the FP8 peak reached by the
/// setting the model ranks first, by the batch's fastest setting and by its median setting.
///
///   activations                 its scores hold the model's predictions for the validation batch, in its order
///   validation_training_batch   the validation batch, with its real scores
///   validation_loss             the model's loss on it, as measure_validation_loss gives it
ValidationResult make_validation_result(const CostModelActivations& activations, const TrainingBatch& validation_training_batch, float validation_loss) {
  const Tensor& scores = activations.get_scores();
  const std::vector<float> predicted_scores = scores.tolist<float>();
  const std::vector<float>& batch_real_scores = validation_training_batch.get_real_scores();
  // The model's pick is the setting it predicts fastest; what counts is how fast that setting really runs.
  const auto picked_place = std::max_element(predicted_scores.begin(), predicted_scores.end());
  const std::size_t picked_index = static_cast<std::size_t>(picked_place - predicted_scores.begin());
  const float picked_real_score = batch_real_scores[picked_index];
  std::vector<float> sorted_real_scores = batch_real_scores;
  std::sort(sorted_real_scores.begin(), sorted_real_scores.end());
  const std::size_t setting_count = sorted_real_scores.size();
  const float best_real_score = sorted_real_scores[setting_count - 1];
  const float median_real_score = sorted_real_scores[setting_count / 2];

  const float picked_peak_percent = convert_score_to_peak_percent(picked_real_score);
  const float best_peak_percent = convert_score_to_peak_percent(best_real_score);
  const float median_peak_percent = convert_score_to_peak_percent(median_real_score);
  ValidationResult validation_result;
  validation_result.set_loss(validation_loss);
  validation_result.set_picked_peak_percent(picked_peak_percent);
  validation_result.set_best_peak_percent(best_peak_percent);
  validation_result.set_median_peak_percent(median_peak_percent);
  return validation_result;
}

/// Returns the percent of the FP8 peak a real score stands for: a score is ln(tflops / peak_fp8_tflops).
///
///   score   a real score, as real_score gives it
float convert_score_to_peak_percent(float score) {
  return 100.0f * std::exp(score);
}

/// Prints a measure on the validation batch on a line of its own: the step it was measured after, the loss, the
/// percent of the FP8 peak the model's pick, the batch's best and its median reach, and the validation shape.
///
///   validation_shape    the validation shape's m, n and k, in that order
///   validation_result   what the measure gave, as make_validation_result gives it
///   step_number         the last step trained before it was measured
void print_validation_loss(const std::vector<int>& validation_shape, const ValidationResult& validation_result, int step_number) {
  const float validation_loss = validation_result.get_loss();
  const float picked_peak_percent = validation_result.get_picked_peak_percent();
  const float best_peak_percent = validation_result.get_best_peak_percent();
  const float median_peak_percent = validation_result.get_median_peak_percent();
  std::printf("val      step %6d | val loss %.4f | peak: pick %.1f%% best %.1f%% median %.1f%% | shape m %d n %d k %d\n", step_number, validation_loss, picked_peak_percent, best_peak_percent, median_peak_percent, validation_shape[0], validation_shape[1], validation_shape[2]);
  std::fflush(stdout);
}

/// Saves the model's parameters to a file, in the layout this file's first comment gives. The file is written under
/// another name first and renamed when whole, so a run stopped during a save leaves the last whole save as it was.
///
///   cost_model   the model's parameters
///   model_path   the file to save to, as make_model_path gives it
void save_cost_model(const CostModel& cost_model, const std::string& model_path) {
  const std::filesystem::path model_file_path = model_path;
  const std::filesystem::path model_folder = model_file_path.parent_path();
  std::filesystem::create_directories(model_folder);
  const std::string unfinished_path = model_path + unfinished_extension;
  std::ofstream model_file(unfinished_path, std::ios::binary);
  if (!model_file) throw Error(error_message::cannot_open, unfinished_path);

  const std::vector<Tensor> tensors = list_tensors(cost_model);
  const std::uint64_t tensor_count = tensors.size();
  write_number(model_file, tensor_count);
  for (const Tensor& tensor : tensors) write_tensor(model_file, tensor);
  model_file.close();
  if (!model_file) throw Error(error_message::cannot_open, unfinished_path);
  std::filesystem::rename(unfinished_path, model_path);
}

/// Writes one 64-bit number, in the CPU's byte order.
///
///   model_file   the file being saved
///   number       the number to write
void write_number(std::ofstream& model_file, std::uint64_t number) {
  const char* number_bytes = reinterpret_cast<const char*>(&number);
  model_file.write(number_bytes, sizeof(number));
}

/// Writes one tensor: its number of dimensions, each dimension's size and its bytes for each value, then its values
/// as they are on the GPU.
///
///   model_file   the file being saved
///   tensor       one of the model's tensors
void write_tensor(std::ofstream& model_file, const Tensor& tensor) {
  const Shape& shape = tensor.shape();
  const std::uint64_t dim_count = shape.size();
  write_number(model_file, dim_count);
  for (const std::size_t dim_size : shape) write_number(model_file, dim_size);
  const std::uint64_t element_size = tensor.element_size();
  write_number(model_file, element_size);

  const std::size_t value_count = tensor.numel();
  const std::size_t byte_count = value_count * element_size;
  std::vector<char> values(byte_count);
  char* values_data = values.data();
  const void* tensor_data = tensor.data_ptr();
  const cudaError_t copy_result = cudaMemcpy(values_data, tensor_data, byte_count, cudaMemcpyDeviceToHost);
  if (copy_result != cudaSuccess) {
    const char* error_text = cudaGetErrorString(copy_result);
    throw Error(error_message::cuda_failed, cuda_copy_name, error_text);
  }
  const std::streamsize stream_byte_count = static_cast<std::streamsize>(byte_count);
  model_file.write(values_data, stream_byte_count);
}

/// Prints that the model was saved, and after which step.
///
///   model_path    the file it was saved to
///   step_number   the last step trained before the save
void print_saved_model(const std::string& model_path, int step_number) {
  const char* model_text = model_path.c_str();
  std::printf("saved    %s after step %d\n", model_text, step_number);
  std::fflush(stdout);
}

}  // namespace tuner
