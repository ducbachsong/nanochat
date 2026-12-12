// KernelSetting.h: one setting of a kernel, one value for each of its knobs.
#ifndef TUNER_STRUCTURES_KERNEL_SETTING_H
#define TUNER_STRUCTURES_KERNEL_SETTING_H

#include <cstddef>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../config/config.h"
#include "Error.h"

namespace tuner {

/// One setting of a kernel: one value for each of its knobs.
class KernelSetting {
 private:
  std::vector<int> knob_values_;  // One value for each knob, in kernels_build_config.json's order.

 public:
  const std::vector<int>& get_knob_values() const { return knob_values_; }
  void set_knob_values(const std::vector<int>& knob_values) { knob_values_ = knob_values; }

  /// Returns the same setting at another shape: its m, n and k replaced, every other knob kept.
  ///
  ///   knob_names   the knobs' names, in the order the setting gives their values
  ///   shape        the new m, n and k, in that order
  KernelSetting make_setting_at_shape(const std::vector<std::string>& knob_names, const std::vector<int>& shape) const {
    std::vector<int> knob_values = get_knob_values();
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      if (knob_name == m_knob_name) knob_values[knob_index] = shape[0];
      if (knob_name == n_knob_name) knob_values[knob_index] = shape[1];
      if (knob_name == k_knob_name) knob_values[knob_index] = shape[2];
    }
    KernelSetting kernel_setting;
    kernel_setting.set_knob_values(knob_values);
    return kernel_setting;
  }

  /// Returns whether a knob is one of the sizes, m, n or k, which together make the shape.
  ///
  ///   knob_name   the knob's name
  static bool is_shape_knob(const std::string& knob_name) {
    return knob_name == m_knob_name || knob_name == n_knob_name || knob_name == k_knob_name;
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

  /// Returns a settings file opened for take_next_settings, past its first line of names.
  ///
  ///   settings_path   the settings file to open: a first line of names, then one setting a line
  static std::ifstream open_settings_file(const std::string& settings_path) {
    std::ifstream settings_file(settings_path);
    if (!settings_file) throw Error(error_message::cannot_open, settings_path);
    std::string names_line;
    std::getline(settings_file, names_line);
    return settings_file;
  }

  /// Returns the file's next count settings, or the ones left when fewer are. The file stays where they end, so the
  /// next call reads on from there, and only the settings asked for are ever held.
  ///
  ///   settings_file   the settings file, as open_settings_file opens it; it moves past the settings read
  ///   count           how many to take
  static std::vector<KernelSetting> take_next_settings(std::ifstream& settings_file, std::size_t count) {
    std::vector<KernelSetting> next_kernel_settings;
    std::string line;
    while (next_kernel_settings.size() < count && std::getline(settings_file, line)) {
      const KernelSetting kernel_setting = read_kernel_setting(line);
      next_kernel_settings.push_back(kernel_setting);
    }
    return next_kernel_settings;
  }

  /// Returns the setting one line of a settings file holds: its values apart by commas.
  ///
  ///   line   the line, without its end
  static KernelSetting read_kernel_setting(const std::string& line) {
    std::stringstream line_stream(line);
    std::vector<int> knob_values;
    std::string value_text;
    while (std::getline(line_stream, value_text, ',')) {
      const int knob_value = std::stoi(value_text);
      knob_values.push_back(knob_value);
    }
    KernelSetting kernel_setting;
    kernel_setting.set_knob_values(knob_values);
    return kernel_setting;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_KERNEL_SETTING_H
