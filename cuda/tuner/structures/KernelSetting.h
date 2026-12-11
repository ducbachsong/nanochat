// KernelSetting.h: one setting of a kernel, one value for each of its knobs.
#ifndef TUNER_STRUCTURES_KERNEL_SETTING_H
#define TUNER_STRUCTURES_KERNEL_SETTING_H

#include <cstddef>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../config/config.h"
#include "Error.h"

namespace tuner {

/// One setting of a kernel: one value for each of its knobs.
class KernelSetting {
 private:
  std::vector<int> knob_values_;  // One value for each knob, in kernels_config.json's order.

 public:
  const std::vector<int>& get_knob_values() const { return knob_values_; }
  void set_knob_values(const std::vector<int>& knob_values) { knob_values_ = knob_values; }

  /// Returns the setting's shape: its m, n and k, in that order.
  ///
  ///   knob_names   the knobs' names, in the order the setting gives their values
  std::vector<int> make_shape(const std::vector<std::string>& knob_names) const {
    const std::vector<int>& knob_values = get_knob_values();
    int m = 0;
    int n = 0;
    int k = 0;
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      const int knob_value = knob_values[knob_index];
      if (knob_name == m_knob_name) m = knob_value;
      if (knob_name == n_knob_name) n = knob_value;
      if (knob_name == k_knob_name) k = knob_value;
    }
    const std::vector<int> shape = {m, n, k};
    return shape;
  }

  /// Returns whether a knob is one of the sizes, m, n or k, which together make the shape.
  ///
  ///   knob_name   the knob's name
  static bool is_shape_knob(const std::string& knob_name) {
    return knob_name == m_knob_name || knob_name == n_knob_name || knob_name == k_knob_name;
  }

  /// Returns every setting's place in kernel_settings, grouped by its shape.
  ///
  ///   kernel_settings   every setting of the kernel
  ///   knob_names        the knobs' names, in the order the settings give their values
  static std::map<std::vector<int>, std::vector<std::size_t>> group_places_by_shape(const std::vector<KernelSetting>& kernel_settings, const std::vector<std::string>& knob_names) {
    std::map<std::vector<int>, std::vector<std::size_t>> shape_places;
    for (std::size_t place = 0; place < kernel_settings.size(); ++place) {
      const KernelSetting& kernel_setting = kernel_settings[place];
      const std::vector<int> shape = kernel_setting.make_shape(knob_names);
      shape_places[shape].push_back(place);
    }
    return shape_places;
  }

  /// Returns the knobs' names from a settings file's first line, in the order its settings give their values.
  ///
  ///   settings_path   the settings file to read
  static std::vector<std::string> get_all_knob_names(const std::string& settings_path) {
    std::ifstream settings_file(settings_path);
    if (!settings_file) throw Error(error_message::cannot_open, settings_path);
    std::string names_line;
    std::getline(settings_file, names_line);

    std::stringstream names_stream(names_line);
    std::vector<std::string> knob_names;
    std::string knob_name;
    while (std::getline(names_stream, knob_name, ',')) {
      knob_names.push_back(knob_name);
    }
    return knob_names;
  }

  /// Returns every setting in a settings file, in the file's order: one setting a line, its values apart by commas.
  ///
  ///   settings_path   the settings file to read
  static std::vector<KernelSetting> read_kernel_settings(const std::string& settings_path) {
    std::ifstream settings_file(settings_path);
    if (!settings_file) throw Error(error_message::cannot_open, settings_path);
    // The first line holds the knobs' names, not a setting.
    std::string names_line;
    std::getline(settings_file, names_line);

    std::vector<KernelSetting> kernel_settings;
    std::string line;
    while (std::getline(settings_file, line)) {
      std::stringstream line_stream(line);
      std::vector<int> knob_values;
      std::string value_text;
      while (std::getline(line_stream, value_text, ',')) {
        const int knob_value = std::stoi(value_text);
        knob_values.push_back(knob_value);
      }
      KernelSetting kernel_setting;
      kernel_setting.set_knob_values(knob_values);
      kernel_settings.push_back(kernel_setting);
    }
    return kernel_settings;
  }

  /// Returns the first settings in this order that are not timed yet, and adds them to timed_token_ids, since each one
  /// picked is timed in the same round.
  ///
  ///   kernel_settings     every setting of the kernel
  ///   setting_token_ids   each setting's token ids, in the same order
  ///   ranked_places       the settings' places, in the order to pick them
  ///   timed_token_ids     the token ids of every setting already timed or picked; written
  ///   count               how many to pick
  static std::vector<KernelSetting> pick_untimed_settings(const std::vector<KernelSetting>& kernel_settings, const std::vector<std::vector<int>>& setting_token_ids, const std::vector<std::size_t>& ranked_places, std::set<std::vector<int>>& timed_token_ids, std::size_t count) {
    std::vector<KernelSetting> untimed_settings;
    for (const std::size_t place : ranked_places) {
      if (untimed_settings.size() == count) break;
      const std::vector<int>& token_ids = setting_token_ids[place];
      const bool is_timed = timed_token_ids.count(token_ids) > 0;
      if (is_timed) continue;
      timed_token_ids.insert(token_ids);
      const KernelSetting& kernel_setting = kernel_settings[place];
      untimed_settings.push_back(kernel_setting);
    }
    return untimed_settings;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_KERNEL_SETTING_H
