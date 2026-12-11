// generate_dataset.h: writes a kernel's data set of settings from kernels_config.json to a CSV file: every
// combination of its knobs' values, in a random order, such as cuda/tuner/data-set/qkv.csv.
//
// A setting is everything a run of the kernel is given except its matrices, which can be made from it: one value for
// each knob, its sizes m, n and k among them, in kernels_config.json's order.
#ifndef TUNER_GENERATE_DATASET_H
#define TUNER_GENERATE_DATASET_H

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../config/config.h"
#include "../structures/Error.h"
#include "../structures/KernelConfig.h"
#include "../structures/KernelSetting.h"

namespace tuner {

/// Writes every setting of the kernel to a CSV file named for it: a first line of the knobs' names, then one setting
/// a line, its values apart by commas. The settings are in a random order, the same every time, so the tuner can read
/// them one row after another and still get a fair sample of every knob.
///
///   kernel_config   the kernel, for its name, its knobs and their lists of values
///   folder          where to save the file; default_data_set_folder when not given
inline void write_kernel_settings(const KernelConfig& kernel_config,
                                  const std::string& folder = default_data_set_folder) {
  std::filesystem::create_directories(folder);
  const std::string& kernel_name = kernel_config.get_name();
  const std::string path = folder + "/" + kernel_name + kernel_settings_extension;
  std::ofstream file(path);
  if (!file) throw Error(error_message::cannot_open, path);

  const std::vector<Knob>& knobs = kernel_config.get_knobs();
  for (std::size_t knob_index = 0; knob_index < knobs.size(); ++knob_index) {
    const Knob& knob = knobs[knob_index];
    const std::string& knob_name = knob.get_name();
    file << (knob_index == 0 ? "" : ",") << knob_name;
  }
  file << "\n";

  // Each knob's place in its list, counted like the digits of a counter. Every setting is made into its line first,
  // and the lines are written once they are shuffled.
  std::vector<std::string> setting_lines;
  const std::size_t knob_count = knobs.size();
  std::vector<std::size_t> positions(knob_count, 0);
  bool has_next = true;
  while (has_next) {
    std::ostringstream setting_line;
    for (std::size_t knob_index = 0; knob_index < positions.size(); ++knob_index) {
      const Knob& knob = knobs[knob_index];
      const std::vector<int>& knob_values = knob.get_values();
      const std::size_t value_index = positions[knob_index];
      setting_line << (knob_index == 0 ? "" : ",") << knob_values[value_index];
    }
    const std::string setting_text = setting_line.str();
    setting_lines.push_back(setting_text);

    // Move the counter on by one: the last knob goes to its next value; a knob past its last value starts again
    // and carries one to the knob before it. When the first knob carries, every setting is written.
    has_next = false;
    for (std::size_t knob_index = positions.size(); knob_index > 0 && !has_next; --knob_index) {
      std::size_t& position = positions[knob_index - 1];
      ++position;
      const Knob& knob = knobs[knob_index - 1];
      const std::vector<int>& knob_values = knob.get_values();
      has_next = position < knob_values.size();
      if (!has_next) position = 0;
    }
  }

  std::mt19937 shuffle_generator(data_set_seed);
  std::shuffle(setting_lines.begin(), setting_lines.end(), shuffle_generator);
  for (const std::string& setting_text : setting_lines) file << setting_text << "\n";
}

}  // namespace tuner

#endif  // TUNER_GENERATE_DATASET_H
