// generate_dataset.h: writes a kernel's data set of settings from data_set_config.json to a CSV file, such as
// cuda/tuner/data-set/qkv.csv: data_set_settings different combinations of its knobs' values, picked at random.
//
// A setting is everything a run of the kernel is given except its matrices, which can be made from it: one value for
// each knob, its sizes m, n and k among them, in kernels_build_config.json's order.
#ifndef TUNER_GENERATE_DATASET_H
#define TUNER_GENERATE_DATASET_H

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "../config/config.h"
#include "../structures/Error.h"
#include "../structures/KernelBuildConfig.h"
#include "../structures/Knob.h"

namespace tuner {

inline std::string write_kernel_settings(const KernelBuildConfig& kernel_build_config, const std::string& folder = default_data_set_folder);
inline void write_knob_names(std::ofstream& file, const std::vector<Knob>& knobs);
inline std::size_t count_combinations(const std::vector<Knob>& knobs);
inline std::vector<std::size_t> pick_value_indexes(const std::vector<Knob>& knobs, std::mt19937_64& setting_generator);
inline std::size_t make_combination_number(const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes);
inline void write_setting(std::ofstream& file, const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes);

/// Writes data_set_settings settings of the kernel, or all of them when it has fewer, to a CSV file named for it, and
/// returns the file's path. The file holds a first line of the knobs' names, then one setting a line, its values apart
/// by commas. The settings are picked at random, so the tuner can read them one row after another and still get a
/// fair sample of every knob; the same knobs always give the same file.
///
///   kernel_build_config   the kernel, for its name, its knobs and their lists of values
///   folder                where to save the file; default_data_set_folder when not given
inline std::string write_kernel_settings(const KernelBuildConfig& kernel_build_config, const std::string& folder) {
  std::filesystem::create_directories(folder);
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string path = folder + "/" + kernel_name + kernel_settings_extension;
  std::ofstream file(path);
  if (!file) throw Error(error_message::cannot_open, path);

  const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
  write_knob_names(file, knobs);
  const std::size_t combination_count = count_combinations(knobs);
  const std::size_t setting_count = std::min(data_set_settings, combination_count);
  // Each combination is known by its number, so one picked twice is left out the second time.
  std::unordered_set<std::size_t> written_combinations;
  std::mt19937_64 setting_generator(data_set_seed);
  while (written_combinations.size() < setting_count) {
    const std::vector<std::size_t> value_indexes = pick_value_indexes(knobs, setting_generator);
    const std::size_t combination_number = make_combination_number(knobs, value_indexes);
    const bool is_written = written_combinations.count(combination_number) > 0;
    if (is_written) continue;
    written_combinations.insert(combination_number);
    write_setting(file, knobs, value_indexes);
  }
  return path;
}

/// Writes the file's first line: the knobs' names, apart by commas.
///
///   file    the settings file being written
///   knobs   the kernel's knobs, in kernels_build_config.json's order
inline void write_knob_names(std::ofstream& file, const std::vector<Knob>& knobs) {
  for (std::size_t knob_index = 0; knob_index < knobs.size(); ++knob_index) {
    const Knob& knob = knobs[knob_index];
    const std::string& knob_name = knob.get_name();
    if (knob_index > 0) file << ",";
    file << knob_name;
  }
  file << "\n";
}

/// Returns how many combinations of the knobs' values there are: the product of their lists' lengths.
///
///   knobs   the kernel's knobs
inline std::size_t count_combinations(const std::vector<Knob>& knobs) {
  std::size_t combination_count = 1;
  for (const Knob& knob : knobs) {
    const std::vector<int>& knob_values = knob.get_values();
    combination_count *= knob_values.size();
  }
  return combination_count;
}

/// Returns a random setting as each knob's place in its list of values. Each knob's place is picked on its own and
/// evenly, so every combination is as likely as any other.
///
///   knobs               the kernel's knobs
///   setting_generator   the random generator; it moves on
inline std::vector<std::size_t> pick_value_indexes(const std::vector<Knob>& knobs, std::mt19937_64& setting_generator) {
  std::vector<std::size_t> value_indexes;
  for (const Knob& knob : knobs) {
    const std::vector<int>& knob_values = knob.get_values();
    std::uniform_int_distribution<std::size_t> value_index_distribution(0, knob_values.size() - 1);
    const std::size_t value_index = value_index_distribution(setting_generator);
    value_indexes.push_back(value_index);
  }
  return value_indexes;
}

/// Returns a combination's own number, from 0 to count_combinations - 1: its knobs' places read as the digits of one
/// number, each knob's digit counting up to its list's length.
///
///   knobs           the kernel's knobs
///   value_indexes   each knob's place in its list of values
inline std::size_t make_combination_number(const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes) {
  std::size_t combination_number = 0;
  for (std::size_t knob_index = 0; knob_index < knobs.size(); ++knob_index) {
    const Knob& knob = knobs[knob_index];
    const std::vector<int>& knob_values = knob.get_values();
    const std::size_t value_index = value_indexes[knob_index];
    combination_number = combination_number * knob_values.size() + value_index;
  }
  return combination_number;
}

/// Writes one setting as a line: each knob's value, apart by commas.
///
///   file            the settings file being written
///   knobs           the kernel's knobs
///   value_indexes   each knob's place in its list of values
inline void write_setting(std::ofstream& file, const std::vector<Knob>& knobs, const std::vector<std::size_t>& value_indexes) {
  for (std::size_t knob_index = 0; knob_index < knobs.size(); ++knob_index) {
    const Knob& knob = knobs[knob_index];
    const std::vector<int>& knob_values = knob.get_values();
    const std::size_t value_index = value_indexes[knob_index];
    const int knob_value = knob_values[value_index];
    if (knob_index > 0) file << ",";
    file << knob_value;
  }
  file << "\n";
}

}  // namespace tuner

#endif  // TUNER_GENERATE_DATASET_H
