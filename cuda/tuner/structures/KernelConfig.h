// KernelConfig.h: one kernel as kernels_config.json describes it, with its knobs, and the reading of that file.
//
// A kernel multiplies an m x k matrix by a k x n one. Its sizes m, n and k are knobs too, launched ones, each with the
// real sizes to try.
//
// A compiled knob is a template parameter of the kernel, so trying a new value needs a new nvcc build. A launched
// knob is an argument of the launch, so a new value runs without building again.
#ifndef TUNER_STRUCTURES_KERNEL_CONFIG_H
#define TUNER_STRUCTURES_KERNEL_CONFIG_H

#include <fstream>
#include <string>
#include <vector>

#include "../config/config.h"
#include "../lib/json.hpp"
#include "Enums.h"
#include "Error.h"
#include "Knob.h"

namespace tuner {

/// One kernel as kernels_config.json describes it: its name and its knobs.
class KernelConfig {
 private:
  std::string name_;  // The kernel's name.
  std::vector<Knob> knobs_;  // Its knobs, in kernels_config.json's order.

 public:
  const std::string& get_name() const { return name_; }
  void set_name(const std::string& name) { name_ = name; }
  const std::vector<Knob>& get_knobs() const { return knobs_; }
  void set_knobs(const std::vector<Knob>& knobs) { knobs_ = knobs; }

  /// Returns the kernel with this name from kernels_config.json.
  ///
  ///   name   the kernel's name, such as "qkv"
  ///   path   the kernels_config.json to read; default_kernels_config_path when not given
  static KernelConfig read_kernel_config(const std::string& name, const std::string& path = default_kernels_config_path) {
    const std::vector<KernelConfig> kernel_configs = read_kernels_config(path);
    for (const KernelConfig& kernel_config : kernel_configs) {
      if (kernel_config.get_name() == name) return kernel_config;
    }
    throw Error(error_message::not_found, name, path);
  }

  /// Returns the kernels in kernels_config.json, in the file's order.
  ///
  ///   path   the kernels_config.json to read; default_kernels_config_path when not given
  static std::vector<KernelConfig> read_kernels_config(const std::string& path = default_kernels_config_path) {
    std::ifstream file(path);
    // A file that cannot be opened would otherwise read as empty JSON, and the error would not name the file.
    if (!file) throw Error(error_message::cannot_open, path);
    // ordered_json keeps the kernels and their knobs in the file's order; plain json would sort them by name.
    const nlohmann::ordered_json document = nlohmann::ordered_json::parse(file);

    std::vector<KernelConfig> kernel_configs;
    // Each kernel in the file is a key, its name, and a value, its knobs.
    const auto kernel_entries = document.items();
    for (const auto& kernel_entry : kernel_entries) {
      const nlohmann::ordered_json& kernel_json = kernel_entry.value();

      // Each knob is a key, its name, and a value, its values and run type.
      std::vector<Knob> knobs;
      const nlohmann::ordered_json& knobs_json = kernel_json.at(knobs_key);
      const auto knob_entries = knobs_json.items();
      for (const auto& knob_entry : knob_entries) {
        const nlohmann::ordered_json& knob_json = knob_entry.value();

        const std::string knob_name = knob_entry.key();
        const nlohmann::ordered_json& values_json = knob_json.at(values_key);
        const std::vector<int> knob_values = values_json.get<std::vector<int>>();
        const nlohmann::ordered_json& run_type_json = knob_json.at(run_type_key);
        const std::string run_type_text = run_type_json.get<std::string>();
        const RunType run_type = run_type_from(run_type_text);

        Knob knob;
        knob.set_name(knob_name);
        knob.set_values(knob_values);
        knob.set_run_type(run_type);
        knobs.push_back(knob);
      }

      const std::string kernel_name = kernel_entry.key();
      KernelConfig kernel_config;
      kernel_config.set_name(kernel_name);
      kernel_config.set_knobs(knobs);
      kernel_configs.push_back(kernel_config);
    }
    return kernel_configs;
  }

  /// Returns the run type kernels_config.json spells as "compiled" or "launched".
  ///
  ///   text   the run_type as kernels_config.json writes it
  static RunType run_type_from(const std::string& text) {
    if (text == compiled_text) return RunType::compiled;
    if (text == launched_text) return RunType::launched;
    throw Error(error_message::unknown_value, run_type_key, text);
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_KERNEL_CONFIG_H
