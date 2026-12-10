// tune_kernel.cu: the program that tunes one kernel on the GPU, linked with every built copy of it.
//
// Its goal: for each shape, the setting of the other knobs that runs fastest. It times the warmup settings first, then
// repeats rounds: train the model on every setting timed so far, let it pick, for each shape, the settings it predicts
// fastest that are not timed yet, and time those. At the end it times, for each shape, the setting the model predicts
// fastest, and prints it beside the fastest one timed.
//
// The model starts with an embedding table: one row of learned numbers for each token id of dictionary.json. A
// setting's row is the rows of its token ids added together, and a score head turns that row into its predicted score.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "config/config.h"
#include "helpers/generate_warmup_data.h"
#include "kernel_runs/qkv_run.cuh"
#include "structures/EmbeddingTable.h"
#include "structures/Error.h"
#include "structures/KernelRunResult.h"
#include "structures/KernelSetting.h"
#include "structures/ScoreHead.h"
#include "structures/TimedSetting.h"
#include "structures/Tokenizer.h"

namespace tuner {

float real_score(double tflops);
float train_epoch(EmbeddingTable& embedding_table, ScoreHead& score_head, const std::vector<std::vector<int>>& settings, const std::vector<float>& real_scores);
float train_step(EmbeddingTable& embedding_table, ScoreHead& score_head, const std::vector<int>& token_ids, float real_score);
float predict_setting_score(const ScoreHead& score_head, const std::vector<float>& row);
void print_round(int round, std::size_t timed_count, float loss, const std::map<std::vector<int>, TimedSetting>& best_timed_settings);
std::vector<std::size_t> rank_settings(const EmbeddingTable& embedding_table, const ScoreHead& score_head, const std::vector<std::vector<int>>& setting_token_ids, const std::vector<std::size_t>& places);
void print_shape_result(const std::vector<std::string>& knob_names, const std::vector<int>& shape, const TimedSetting& predicted_timed_setting, const TimedSetting& best_timed_setting);
void print_timed_setting(const std::vector<std::string>& knob_names, const TimedSetting& timed_setting);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const std::string data_set_folder = default_data_set_folder;
    const std::string settings_path = data_set_folder + "/" + kernel_name + kernel_settings_extension;
    const std::string warmup_path = data_set_folder + "/" + kernel_name + warmup_suffix + kernel_settings_extension;

    // Every setting of the kernel, each as its token ids for the model, and their places grouped by shape.
    const Tokenizer tokenizer;
    const std::vector<std::string> knob_names = KernelSetting::get_all_knob_names(settings_path);
    const std::vector<KernelSetting> kernel_settings = KernelSetting::read_kernel_settings(settings_path);
    const std::vector<std::vector<int>> setting_token_ids = tokenizer.convert_settings_to_token_ids(knob_names, kernel_settings);
    const std::map<std::vector<int>, std::vector<std::size_t>> shape_places = KernelSetting::group_places_by_shape(kernel_settings, knob_names);
    const int vocab_size = tokenizer.get_vocab_size();

    EmbeddingTable embedding_table = EmbeddingTable::make_embedding_table(vocab_size);
    ScoreHead score_head = ScoreHead::make_score_head();
    KernelInput kernel_input;
    // What every timed setting gave, for training, and the set of them, so none is timed twice.
    std::vector<std::vector<int>> trained_token_ids;
    std::vector<float> trained_scores;
    std::set<std::vector<int>> timed_token_ids;
    // The fastest timed setting of each shape, to compare with the model's pick at the end.
    std::map<std::vector<int>, TimedSetting> best_timed_settings;

    // Round 0 times the warmup settings; each round after it times the model's picks.
    std::vector<KernelSetting> settings_to_time = KernelSetting::read_kernel_settings(warmup_path);
    for (int round = 0; round <= round_count; ++round) {
      for (const KernelSetting& kernel_setting : settings_to_time) {
        const KernelRunResult kernel_run_result = KernelRunResult::time_kernel_setting(kernel_input, knob_names, kernel_setting);
        const std::vector<int>& knob_values = kernel_setting.get_knob_values();
        const std::vector<int> token_ids = tokenizer.convert_setting_to_token_ids(knob_names, knob_values);
        timed_token_ids.insert(token_ids);
        const bool ran = kernel_run_result.has_run();
        if (!ran) continue;

        const double tflops = kernel_run_result.get_tflops();
        const float score = real_score(tflops);
        trained_token_ids.push_back(token_ids);
        trained_scores.push_back(score);

        // Settings are compared only within their shape: a bigger shape reaches more TFLOP/s whatever its setting.
        const std::vector<int> shape = kernel_setting.make_shape(knob_names);
        TimedSetting& best_timed_setting = best_timed_settings[shape];
        const KernelRunResult& best_result = best_timed_setting.get_kernel_run_result();
        const double best_tflops = best_result.get_tflops();
        if (tflops > best_tflops) {
          best_timed_setting.set_kernel_setting(kernel_setting);
          best_timed_setting.set_kernel_run_result(kernel_run_result);
        }
      }

      float loss = 0.0f;
      for (int epoch = 0; epoch < epochs_per_round; ++epoch) {
        loss = train_epoch(embedding_table, score_head, trained_token_ids, trained_scores);
      }
      const std::size_t timed_count = timed_token_ids.size();
      print_round(round, timed_count, loss, best_timed_settings);

      // For each shape, the model ranks its settings, and the first ones not timed yet are timed next.
      settings_to_time.clear();
      for (const auto& shape_entry : shape_places) {
        const std::vector<std::size_t>& places = shape_entry.second;
        const std::vector<std::size_t> ranked_places = rank_settings(embedding_table, score_head, setting_token_ids, places);
        const std::vector<KernelSetting> shape_picks = KernelSetting::pick_untimed_settings(kernel_settings, setting_token_ids, ranked_places, timed_token_ids, picks_per_shape);
        for (const KernelSetting& shape_pick : shape_picks) settings_to_time.push_back(shape_pick);
      }
    }

    // The answer for each shape: the setting the model predicts fastest, timed to see how close it comes to the fastest
    // one timed.
    for (const auto& shape_entry : shape_places) {
      const std::vector<int>& shape = shape_entry.first;
      const std::vector<std::size_t>& places = shape_entry.second;
      const std::vector<std::size_t> ranked_places = rank_settings(embedding_table, score_head, setting_token_ids, places);
      const std::size_t predicted_place = ranked_places.front();
      const KernelSetting& predicted_setting = kernel_settings[predicted_place];
      const KernelRunResult predicted_result = KernelRunResult::time_kernel_setting(kernel_input, knob_names, predicted_setting);
      TimedSetting predicted_timed_setting;
      predicted_timed_setting.set_kernel_setting(predicted_setting);
      predicted_timed_setting.set_kernel_run_result(predicted_result);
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

/// Returns a timed setting's real score, its TFLOP/s compared with the fixed peak: ln(tflops / peak_bf16_tflops). 0 is
/// the peak itself, and each 1 below it is e times slower.
///
///   tflops   the setting's TFLOP/s, as KernelRunResult's get_tflops gives it
float real_score(double tflops) {
  return static_cast<float>(std::log(tflops / peak_bf16_tflops));
}

/// Trains the model once on every setting, in order: one epoch. Returns the loss: the mean of the settings' squared errors.
///
///   embedding_table   the table of rows; it changes
///   score_head        the weights and the bias; they change
///   settings          each setting's token ids
///   real_scores       each setting's real score, in the same order
float train_epoch(EmbeddingTable& embedding_table, ScoreHead& score_head, const std::vector<std::vector<int>>& settings, const std::vector<float>& real_scores) {
  const std::size_t setting_count = settings.size();
  float loss_sum = 0.0f;
  for (std::size_t index = 0; index < setting_count; ++index) {
    const std::vector<int>& token_ids = settings[index];
    const float real_score = real_scores[index];
    const float setting_loss = train_step(embedding_table, score_head, token_ids, real_score);
    loss_sum += setting_loss;
  }
  return loss_sum / static_cast<float>(setting_count);
}

/// Trains the model on one setting: works out its score, then moves the table's rows and the layer a small step so the
/// score comes closer to the setting's real score. Returns the setting's loss before the step: its squared error.
///
///   embedding_table   the table of rows; the setting's rows change
///   score_head        the weights and the bias; they change
///   token_ids         the setting's token ids
///   real_score        the score the setting really has, from its timing
float train_step(EmbeddingTable& embedding_table, ScoreHead& score_head, const std::vector<int>& token_ids, float real_score) {
  const std::vector<float> row = embedding_table.make_token_row(token_ids);
  const float predicted_score = predict_setting_score(score_head, row);
  const float error = predicted_score - real_score;
  // The squared error grows by 2 x error for each step the score goes up, so each number moves against that.
  const float error_slope = 2.0f * error;

  // Each token's row moved its number by the weight it is multiplied with, so it moves by the weight as it was
  // before this step.
  const std::vector<float> old_weights = score_head.get_weights();
  for (const int token_id : token_ids) {
    std::vector<float> token_row = embedding_table.get_row(token_id);
    for (std::size_t index = 0; index < embedding_dim; ++index) {
      token_row[index] -= learning_rate * error_slope * old_weights[index];
    }
    embedding_table.set_row(token_id, token_row);
  }
  std::vector<float> weights = old_weights;
  for (std::size_t index = 0; index < embedding_dim; ++index) {
    weights[index] -= learning_rate * error_slope * row[index];
  }
  score_head.set_weights(weights);
  const float old_bias = score_head.get_bias();
  const float bias = old_bias - learning_rate * error_slope;
  score_head.set_bias(bias);
  return error * error;
}

/// Returns the setting's predicted score: each number of its row times its weight, added up, plus the bias.
///
///   score_head    the weights and the bias
///   row           the setting's row, as EmbeddingTable's make_token_row gives it
float predict_setting_score(const ScoreHead& score_head, const std::vector<float>& row) {
  const std::vector<float>& weights = score_head.get_weights();
  float score = score_head.get_bias();
  for (std::size_t index = 0; index < embedding_dim; ++index) score += weights[index] * row[index];
  return score;
}

/// Prints a round: how many settings are timed so far and the model's loss, then a line for each shape with the
/// fastest setting timed for it so far.
///
///   round                 the round's number, 0 for the warmup
///   timed_count           how many settings are timed so far, those that failed included
///   loss                  the loss of the round's last epoch, as train_epoch gives it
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
    const KernelRunResult& best_result = best_timed_setting.get_kernel_run_result();
    const double best_milliseconds = best_result.get_milliseconds();
    const double best_tflops = best_result.get_tflops();
    const double best_fp8_peak_percent = best_result.get_fp8_peak_percent();
    std::printf("  %d x %d x %d: best %.4f ms, %.1f TFLOP/s, %.1f%% of the FP8 peak\n", m, n, k, best_milliseconds, best_tflops, best_fp8_peak_percent);
  }
}

/// Returns the given settings' places ranked by the model: the one it predicts fastest first.
///
///   embedding_table     the table of rows
///   score_head          the weights and the bias
///   setting_token_ids   every setting's token ids
///   places              the places of the settings to rank
std::vector<std::size_t> rank_settings(const EmbeddingTable& embedding_table, const ScoreHead& score_head, const std::vector<std::vector<int>>& setting_token_ids, const std::vector<std::size_t>& places) {
  // Each setting's predicted score, in the order of places.
  std::vector<float> predicted_scores;
  for (const std::size_t place : places) {
    const std::vector<int>& token_ids = setting_token_ids[place];
    const std::vector<float> row = embedding_table.make_token_row(token_ids);
    const float predicted_score = predict_setting_score(score_head, row);
    predicted_scores.push_back(predicted_score);
  }

  // The sort moves indexes into places, so each one still finds its score.
  std::vector<std::size_t> place_indexes;
  for (std::size_t place_index = 0; place_index < places.size(); ++place_index) place_indexes.push_back(place_index);
  const auto is_faster = [&predicted_scores](std::size_t left, std::size_t right) {
    return predicted_scores[left] > predicted_scores[right];
  };
  std::sort(place_indexes.begin(), place_indexes.end(), is_faster);

  std::vector<std::size_t> ranked_places;
  for (const std::size_t place_index : place_indexes) {
    const std::size_t place = places[place_index];
    ranked_places.push_back(place);
  }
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
