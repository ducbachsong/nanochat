// tune_kernel.cu: the program that tunes one kernel on the GPU, linked with every built copy of it.
//
// Its goal: for each shape, the setting of the other knobs that runs fastest. It times a few random settings of each
// shape first, then repeats rounds: train the model on every setting timed so far, let it pick, for each shape, the
// settings it predicts fastest that are not timed yet, and time those. At the end it times, for each shape, the setting the model predicts
// fastest, and prints it beside the fastest one timed.
//
// The model is the transformer in cost_model_8bit.cuh. Each training step takes a batch of the same number of timed
// settings from each of a few shapes, so its loss compares settings only within a shape.
//
// The build puts the kernel's run file in front of this file (nvcc -include), which gives kernel_name, KernelInput and
// the functions that time one setting, so this program tunes whichever kernel it is built for.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "config/config.h"
#include "cost_model_8bit.cuh"
#include "structures/Error.h"
#include "structures/KernelRunResult.h"
#include "structures/KernelSetting.h"
#include "structures/ShapeTrainingSet.h"
#include "structures/TimedSetting.h"
#include "structures/Tokenizer.h"
#include "structures/TrainingBatch.h"

namespace tuner {

std::vector<KernelSetting> pick_random_settings(const std::vector<KernelSetting>& kernel_settings, const std::map<std::vector<int>, std::vector<std::size_t>>& shape_places);
float real_score(double tflops);
void add_shape_training_setting(ShapeTrainingSet& shape_training_set, const std::vector<int>& token_ids, float real_score);
float train_cost_model(const CostModelTraining& cost_model_training, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, const std::map<std::vector<int>, ShapeTrainingSet>& shape_training_sets, std::mt19937& batch_generator, int first_step_number);
TrainingBatch make_training_batch(const std::map<std::vector<int>, ShapeTrainingSet>& shape_training_sets, std::mt19937& batch_generator);
std::vector<float> predict_setting_scores(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace, const std::vector<std::vector<int>>& setting_token_ids);
void print_round(int round, std::size_t timed_count, float loss, const std::map<std::vector<int>, TimedSetting>& best_timed_settings);
std::vector<std::size_t> rank_settings(const std::vector<float>& predicted_scores, const std::vector<std::size_t>& places);
void print_shape_result(const std::vector<std::string>& knob_names, const std::vector<int>& shape, const TimedSetting& predicted_timed_setting, const TimedSetting& best_timed_setting);
void print_timed_setting(const std::vector<std::string>& knob_names, const TimedSetting& timed_setting);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const std::string data_set_folder = default_data_set_folder;
    const std::string settings_path = data_set_folder + "/" + kernel_name + kernel_settings_extension;

    // Every setting of the kernel, each as its token ids for the model, and their places grouped by shape.
    const Tokenizer tokenizer;
    const std::vector<std::string> knob_names = KernelSetting::get_all_knob_names(settings_path);
    const std::vector<KernelSetting> kernel_settings = KernelSetting::read_kernel_settings(settings_path);
    const std::vector<std::vector<int>> setting_token_ids = tokenizer.convert_settings_to_token_ids(knob_names, kernel_settings);
    const std::map<std::vector<int>, std::vector<std::size_t>> shape_places = KernelSetting::group_places_by_shape(kernel_settings, knob_names);
    const std::size_t knob_count = knob_names.size();
    const std::size_t vocab_size = tokenizer.get_vocab_size();

    // The model, and the buffers of one batch, made once: every training step and every prediction uses them.
    const CostModelTraining cost_model_training = make_cost_model_training(vocab_size);
    const CostModel& cost_model = cost_model_training.get_cost_model();
    const std::size_t batch_settings = batch_shapes * batch_settings_per_shape;
    const CostModelActivations activations = make_cost_model_activations(batch_settings, knob_count);
    const CostModelWorkspace workspace = make_cost_model_workspace(batch_settings, knob_count, batch_settings_per_shape);
    const Tensor real_scores = Tensor::zeros({batch_settings});
    std::mt19937 batch_generator(batch_seed);
    // AdamW counts its steps across the rounds, so its moments keep what earlier rounds taught them.
    int step_number = 1;

    KernelInput kernel_input;
    // What every timed setting that ran gave, by shape, for training; and every timed setting, so none is timed twice.
    std::map<std::vector<int>, ShapeTrainingSet> shape_training_sets;
    std::set<std::vector<int>> timed_token_ids;
    // The fastest timed setting of each shape, to compare with the model's pick at the end.
    std::map<std::vector<int>, TimedSetting> best_timed_settings;

    // Every setting's predicted score, in the settings' order, from the latest round's model.
    std::vector<float> predicted_scores;

    // Round 0 times random settings, since the model has learned nothing yet; each round after it times the model's
    // picks.
    std::vector<KernelSetting> train_kernel_settings = pick_random_settings(kernel_settings, shape_places);
    for (int round = 0; round <= round_count; ++round) {
      for (const KernelSetting& train_kernel_setting : train_kernel_settings) {
        const KernelRunResult kernel_run_result = KernelRunResult::time_kernel_setting(kernel_input, knob_names, train_kernel_setting);
        const std::vector<int>& knob_values = train_kernel_setting.get_knob_values();
        const std::vector<int> token_ids = tokenizer.convert_setting_to_token_ids(knob_names, knob_values);
        timed_token_ids.insert(token_ids);
        const bool ran = kernel_run_result.has_run();
        if (!ran) continue;

        // Settings are compared only within their shape: a bigger shape reaches more TFLOP/s whatever its setting.
        const double tflops = kernel_run_result.get_tflops();
        const float score = real_score(tflops);
        const std::vector<int> shape = train_kernel_setting.make_shape(knob_names);
        ShapeTrainingSet& shape_training_set = shape_training_sets[shape];
        add_shape_training_setting(shape_training_set, token_ids, score);

        TimedSetting& best_timed_setting = best_timed_settings[shape];
        const KernelRunResult& best_kernel_run_result = best_timed_setting.get_kernel_run_result();
        const double best_tflops = best_kernel_run_result.get_tflops();
        if (tflops > best_tflops) {
          best_timed_setting.set_kernel_setting(train_kernel_setting);
          best_timed_setting.set_kernel_run_result(kernel_run_result);
        }
      }

      const float loss = train_cost_model(cost_model_training, activations, workspace, real_scores, shape_training_sets, batch_generator, step_number);
      step_number += train_steps_per_round;
      const std::size_t timed_count = timed_token_ids.size();
      print_round(round, timed_count, loss, best_timed_settings);

      // For each shape, the model ranks its settings, and the first ones not timed yet are timed next.
      predicted_scores = predict_setting_scores(cost_model, activations, workspace, setting_token_ids);
      train_kernel_settings.clear();
      for (const auto& shape_entry : shape_places) {
        const std::vector<std::size_t>& places = shape_entry.second;
        const std::vector<std::size_t> ranked_places = rank_settings(predicted_scores, places);
        const std::vector<KernelSetting> picked_kernel_settings = KernelSetting::pick_untimed_settings(kernel_settings, setting_token_ids, ranked_places, timed_token_ids, picks_per_shape);
        for (const KernelSetting& picked_kernel_setting : picked_kernel_settings) train_kernel_settings.push_back(picked_kernel_setting);
      }
    }

    // The answer for each shape: the setting the last round's model predicts fastest, timed to see how close it comes
    // to the fastest one timed.
    for (const auto& shape_entry : shape_places) {
      const std::vector<int>& shape = shape_entry.first;
      const std::vector<std::size_t>& places = shape_entry.second;
      const std::vector<std::size_t> ranked_places = rank_settings(predicted_scores, places);
      const std::size_t predicted_place = ranked_places.front();
      const KernelSetting& predicted_kernel_setting = kernel_settings[predicted_place];
      const KernelRunResult predicted_kernel_run_result = KernelRunResult::time_kernel_setting(kernel_input, knob_names, predicted_kernel_setting);
      TimedSetting predicted_timed_setting;
      predicted_timed_setting.set_kernel_setting(predicted_kernel_setting);
      predicted_timed_setting.set_kernel_run_result(predicted_kernel_run_result);
      // A shape with no setting that ran has no fastest one: it gets an empty one, not_run.
      const TimedSetting& best_timed_setting = best_timed_settings[shape];
      print_shape_result(knob_names, shape, predicted_timed_setting, best_timed_setting);
    }
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Returns, for each shape, random_picks_per_shape of its settings picked at random, none twice: the first settings to
/// time, before the model has learned anything.
///
///   kernel_settings   every setting of the kernel
///   shape_places      each shape's settings' places in kernel_settings
std::vector<KernelSetting> pick_random_settings(const std::vector<KernelSetting>& kernel_settings, const std::map<std::vector<int>, std::vector<std::size_t>>& shape_places) {
  std::mt19937 pick_generator(random_pick_seed);
  std::vector<KernelSetting> random_kernel_settings;
  for (const auto& shape_entry : shape_places) {
    // The shape's places in a random order: the first ones are the picks.
    std::vector<std::size_t> shuffled_places = shape_entry.second;
    std::shuffle(shuffled_places.begin(), shuffled_places.end(), pick_generator);
    const std::size_t shape_setting_count = shuffled_places.size();
    const std::size_t pick_count = std::min(random_picks_per_shape, shape_setting_count);
    for (std::size_t pick = 0; pick < pick_count; ++pick) {
      const std::size_t place = shuffled_places[pick];
      const KernelSetting& kernel_setting = kernel_settings[place];
      random_kernel_settings.push_back(kernel_setting);
    }
  }
  return random_kernel_settings;
}

/// Returns a timed setting's real score, its TFLOP/s compared with the fixed peak: ln(tflops / peak_bf16_tflops). 0 is
/// the peak itself, and each 1 below it is e times slower.
///
///   tflops   the setting's TFLOP/s, as KernelRunResult's get_tflops gives it
float real_score(double tflops) {
  return static_cast<float>(std::log(tflops / peak_bf16_tflops));
}

/// Adds one timed setting that ran to its shape's training set.
///
///   shape_training_set   the setting's shape's training set; it changes
///   token_ids            the setting's token ids
///   real_score           its real score, as real_score gives it
void add_shape_training_setting(ShapeTrainingSet& shape_training_set, const std::vector<int>& token_ids, float real_score) {
  std::vector<std::vector<int>> setting_token_ids = shape_training_set.get_setting_token_ids();
  std::vector<float> real_scores = shape_training_set.get_real_scores();
  setting_token_ids.push_back(token_ids);
  real_scores.push_back(real_score);
  shape_training_set.set_setting_token_ids(setting_token_ids);
  shape_training_set.set_real_scores(real_scores);
}

/// Trains the model train_steps_per_round steps, each on a new batch of timed settings, and returns the mean of the
/// steps' losses. With nothing timed to train on yet, it trains nothing and returns 0.
///
///   cost_model_training   the model, its gradients and AdamW's state; they change
///   activations           the batch's buffers; written
///   workspace             the buffers the steps share
///   real_scores           {batch_settings} float: the batch's real scores; written
///   shape_training_sets   every shape's timed settings that ran
///   batch_generator       picks each batch's shapes and settings; it moves on
///   first_step_number     the number of this round's first step, counted across the rounds from 1
float train_cost_model(const CostModelTraining& cost_model_training, const CostModelActivations& activations, const CostModelWorkspace& workspace, const Tensor& real_scores, const std::map<std::vector<int>, ShapeTrainingSet>& shape_training_sets, std::mt19937& batch_generator, int first_step_number) {
  if (shape_training_sets.empty()) return 0.0f;
  const CostModel& cost_model = cost_model_training.get_cost_model();
  const CostModel& gradients = cost_model_training.get_gradients();
  const CostModelAdamW& cost_model_adamw = cost_model_training.get_cost_model_adamw();
  const Tensor& token_ids = activations.get_token_ids();
  float loss_sum = 0.0f;
  for (int step = 0; step < train_steps_per_round; ++step) {
    const TrainingBatch training_batch = make_training_batch(shape_training_sets, batch_generator);
    const std::vector<int>& batch_token_ids = training_batch.get_token_ids();
    const std::vector<float>& batch_real_scores = training_batch.get_real_scores();
    const int* batch_token_ids_data = batch_token_ids.data();
    const float* batch_real_scores_data = batch_real_scores.data();
    token_ids.copy_from_cpu(batch_token_ids_data);
    real_scores.copy_from_cpu(batch_real_scores_data);
    const int step_number = first_step_number + step;
    const float loss = run_train_step(cost_model, gradients, cost_model_adamw, activations, workspace, real_scores, batch_settings_per_shape, step_number);
    loss_sum += loss;
  }
  return loss_sum / static_cast<float>(train_steps_per_round);
}

/// Returns a batch of timed settings: batch_shapes shapes picked at random, each with batch_settings_per_shape of its
/// settings picked at random. A shape or a setting can be picked more than once, so a shape with few timed settings
/// still fills its part of the batch.
///
///   shape_training_sets   every shape's timed settings that ran; not empty
///   batch_generator       picks the shapes and the settings; it moves on
TrainingBatch make_training_batch(const std::map<std::vector<int>, ShapeTrainingSet>& shape_training_sets, std::mt19937& batch_generator) {
  std::vector<std::vector<int>> shapes;
  for (const auto& shape_entry : shape_training_sets) shapes.push_back(shape_entry.first);
  const std::size_t shape_count = shapes.size();
  std::uniform_int_distribution<std::size_t> shape_distribution(0, shape_count - 1);

  std::vector<int> token_ids;
  std::vector<float> real_scores;
  for (std::size_t batch_shape = 0; batch_shape < batch_shapes; ++batch_shape) {
    const std::size_t shape_index = shape_distribution(batch_generator);
    const std::vector<int>& shape = shapes[shape_index];
    const ShapeTrainingSet& shape_training_set = shape_training_sets.at(shape);
    const std::vector<std::vector<int>>& shape_setting_token_ids = shape_training_set.get_setting_token_ids();
    const std::vector<float>& shape_real_scores = shape_training_set.get_real_scores();
    const std::size_t shape_setting_count = shape_setting_token_ids.size();
    std::uniform_int_distribution<std::size_t> setting_distribution(0, shape_setting_count - 1);
    for (std::size_t batch_setting = 0; batch_setting < batch_settings_per_shape; ++batch_setting) {
      const std::size_t setting_index = setting_distribution(batch_generator);
      const std::vector<int>& setting_token_ids = shape_setting_token_ids[setting_index];
      for (const int token_id : setting_token_ids) token_ids.push_back(token_id);
      const float real_score = shape_real_scores[setting_index];
      real_scores.push_back(real_score);
    }
  }

  TrainingBatch training_batch;
  training_batch.set_token_ids(token_ids);
  training_batch.set_real_scores(real_scores);
  return training_batch;
}

/// Returns every setting's predicted score, in the settings' order, running the model on one batch of them at a time.
///
///   cost_model          the model's parameters
///   activations         the batch's buffers; written
///   workspace           the buffers the forward shares
///   setting_token_ids   every setting's token ids
std::vector<float> predict_setting_scores(const CostModel& cost_model, const CostModelActivations& activations, const CostModelWorkspace& workspace, const std::vector<std::vector<int>>& setting_token_ids) {
  const Tensor& token_ids = activations.get_token_ids();
  const Tensor& scores = activations.get_scores();
  const std::size_t batch_setting_count = token_ids.size(0);
  const std::size_t setting_count = setting_token_ids.size();
  std::vector<float> predicted_scores;
  for (std::size_t first_setting = 0; first_setting < setting_count; first_setting += batch_setting_count) {
    // The last batch may have fewer settings than the buffers hold: its other rows repeat its first setting, and their
    // scores are left out.
    std::vector<int> batch_token_ids;
    for (std::size_t batch_row = 0; batch_row < batch_setting_count; ++batch_row) {
      const std::size_t row_setting = first_setting + batch_row;
      const bool is_past_end = row_setting >= setting_count;
      const std::size_t setting = is_past_end ? first_setting : row_setting;
      const std::vector<int>& one_setting_token_ids = setting_token_ids[setting];
      for (const int token_id : one_setting_token_ids) batch_token_ids.push_back(token_id);
    }
    const int* batch_token_ids_data = batch_token_ids.data();
    token_ids.copy_from_cpu(batch_token_ids_data);
    run_forward(cost_model, activations, workspace);

    const std::vector<float> batch_scores = scores.tolist<float>();
    const std::size_t settings_left = setting_count - first_setting;
    const std::size_t kept_count = std::min(batch_setting_count, settings_left);
    for (std::size_t batch_row = 0; batch_row < kept_count; ++batch_row) {
      const float batch_score = batch_scores[batch_row];
      predicted_scores.push_back(batch_score);
    }
  }
  return predicted_scores;
}

/// Prints a round: how many settings are timed so far and the model's loss, then a line for each shape with the
/// fastest setting timed for it so far.
///
///   round                 the round's number, 0 for the random settings
///   timed_count           how many settings are timed so far, those that failed included
///   loss                  the mean loss of the round's training steps, as train_cost_model gives it
///   best_timed_settings   the fastest timed setting of each shape
void print_round(int round, std::size_t timed_count, float loss, const std::map<std::vector<int>, TimedSetting>& best_timed_settings) {
  std::printf("round %d: %zu timed, loss %.4f\n", round, timed_count, loss);
  for (const auto& shape_entry : best_timed_settings) {
    // The shape is m, n and k, in that order.
    const std::vector<int>& shape = shape_entry.first;
    const int m = shape[0];
    const int n = shape[1];
    const int k = shape[2];
    const TimedSetting& best_timed_setting = shape_entry.second;
    const KernelRunResult& best_kernel_run_result = best_timed_setting.get_kernel_run_result();
    const double best_milliseconds = best_kernel_run_result.get_milliseconds();
    const double best_tflops = best_kernel_run_result.get_tflops();
    const double best_fp8_peak_percent = best_kernel_run_result.get_fp8_peak_percent();
    std::printf("  %d x %d x %d: best %.4f ms, %.1f TFLOP/s, %.1f%% of the FP8 peak\n", m, n, k, best_milliseconds, best_tflops, best_fp8_peak_percent);
  }
}

/// Returns the given settings' places ranked by their predicted scores: the one predicted fastest first.
///
///   predicted_scores   every setting's predicted score, in the settings' order, as predict_setting_scores gives them
///   places             the places of the settings to rank
std::vector<std::size_t> rank_settings(const std::vector<float>& predicted_scores, const std::vector<std::size_t>& places) {
  std::vector<std::size_t> ranked_places = places;
  const auto is_faster = [&predicted_scores](std::size_t left_place, std::size_t right_place) {
    return predicted_scores[left_place] > predicted_scores[right_place];
  };
  // A stable sort keeps settings with the same score in their order in the data, so a rank is the same every run.
  std::stable_sort(ranked_places.begin(), ranked_places.end(), is_faster);
  return ranked_places;
}

/// Prints one shape's answer: the setting the model predicts fastest and the fastest one timed, each with its timing.
///
///   knob_names                the knobs' names, in the order the settings give their values
///   shape                     the shape's m, n and k, in that order
///   predicted_timed_setting   the setting the model predicts fastest, timed
///   best_timed_setting        the fastest setting timed during the rounds
void print_shape_result(const std::vector<std::string>& knob_names, const std::vector<int>& shape, const TimedSetting& predicted_timed_setting, const TimedSetting& best_timed_setting) {
  const int m = shape[0];
  const int n = shape[1];
  const int k = shape[2];
  std::printf("%d x %d x %d\n", m, n, k);
  std::printf("  model's pick:");
  print_timed_setting(knob_names, predicted_timed_setting);
  std::printf("  best timed:  ");
  print_timed_setting(knob_names, best_timed_setting);
}

/// Prints a timed setting on the rest of the line: each knob's name and value but the sizes, then its timing.
///
///   knob_names      the knobs' names, in the order the setting gives their values
///   timed_setting   the setting and its timing
void print_timed_setting(const std::vector<std::string>& knob_names, const TimedSetting& timed_setting) {
  const KernelRunResult& kernel_run_result = timed_setting.get_kernel_run_result();
  const bool ran = kernel_run_result.has_run();
  if (!ran) {
    std::printf(" did not run\n");
    return;
  }

  const KernelSetting& kernel_setting = timed_setting.get_kernel_setting();
  const std::vector<int>& knob_values = kernel_setting.get_knob_values();
  for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
    const std::string& knob_name = knob_names[knob_index];
    // The sizes are the shape, already printed above.
    const bool is_shape_knob = KernelSetting::is_shape_knob(knob_name);
    if (is_shape_knob) continue;
    const char* knob_name_text = knob_name.c_str();
    const int knob_value = knob_values[knob_index];
    std::printf(" %s %d", knob_name_text, knob_value);
  }
  const double milliseconds = kernel_run_result.get_milliseconds();
  const double milliseconds_spread_percent = kernel_run_result.get_milliseconds_spread_percent();
  const double tflops = kernel_run_result.get_tflops();
  const double fp8_peak_percent = kernel_run_result.get_fp8_peak_percent();
  std::printf(": %.4f ms (spread %.1f%%), %.1f TFLOP/s, %.1f%% of the FP8 peak\n", milliseconds, milliseconds_spread_percent, tflops, fp8_peak_percent);
}

}  // namespace tuner
