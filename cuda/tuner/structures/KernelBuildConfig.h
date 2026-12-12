// KernelBuildConfig.h: one kernel as kernels_build_config.json and data_set_config.json describe it, with its knobs,
// and the reading of those files. kernels_build_config.json says which knobs a kernel has and whether each is compiled
// or launched; data_set_config.json gives each knob's values.
//
// A kernel multiplies an m x k matrix by a k x n one. Its sizes m, n and k are knobs too, launched ones, each with the
// real sizes to try.
//
// A compiled knob is a template parameter of the kernel, so trying a new value needs a new nvcc build. A launched
// knob is an argument of the launch, so a new value runs without building again.
#ifndef TUNER_STRUCTURES_KERNEL_BUILD_CONFIG_H
#define TUNER_STRUCTURES_KERNEL_BUILD_CONFIG_H

#include <fstream>
#include <string>
#include <vector>

#include "../config/config.h"
#include "../lib/json.hpp"
#include "Enums.h"
#include "Error.h"
#include "Knob.h"

namespace tuner {

/// One kernel as kernels_build_config.json and data_set_config.json describe it: its name and its knobs.
class KernelBuildConfig {
 private:
  std::string name_;  // The kernel's name.
  std::vector<Knob> knobs_;  // Its knobs, in kernels_build_config.json's order.

 public:
  const std::string& get_name() const { return name_; }
  void set_name(const std::string& name) { name_ = name; }
  const std::vector<Knob>& get_knobs() const { return knobs_; }
  void set_knobs(const std::vector<Knob>& knobs) { knobs_ = knobs; }

  /// Returns the kernel with this name from kernels_build_config.json and data_set_config.json.
  ///
  ///   name                   the kernel's name, such as "qkv"
  ///   path                   the kernels_build_config.json to read; default_kernels_build_config_path when not given
  ///   data_set_config_path   the data_set_config.json to read; default_data_set_config_path when not given
  static KernelBuildConfig read_kernel_build_config(const std::string& name, const std::string& path = default_kernels_build_config_path, const std::string& data_set_config_path = default_data_set_config_path) {
    const std::vector<KernelBuildConfig> kernel_build_configs = read_kernels_build_config(path, data_set_config_path);
    for (const KernelBuildConfig& kernel_build_config : kernel_build_configs) {
      if (kernel_build_config.get_name() == name) return kernel_build_config;
    }
    throw Error(error_message::not_found, name, path);
  }

  /// Returns the kernels in kernels_build_config.json, in the file's order, each with its knobs' values from
  /// data_set_config.json.
  ///
  ///   path                   the kernels_build_config.json to read; default_kernels_build_config_path when not given
  ///   data_set_config_path   the data_set_config.json to read; default_data_set_config_path when not given
  static std::vector<KernelBuildConfig> read_kernels_build_config(const std::string& path = default_kernels_build_config_path, const std::string& data_set_config_path = default_data_set_config_path) {
    const nlohmann::ordered_json document = read_json_file(path);
    const nlohmann::ordered_json data_set_document = read_json_file(data_set_config_path);

    std::vector<KernelBuildConfig> kernel_build_configs;
    // Each kernel in the file is a key, its name, and a value, its knobs.
    const auto kernel_entries = document.items();
    for (const auto& kernel_entry : kernel_entries) {
      const std::string kernel_name = kernel_entry.key();
      const nlohmann::ordered_json& kernel_json = kernel_entry.value();
      const bool has_data_set_kernel = data_set_document.contains(kernel_name);
      if (!has_data_set_kernel) throw Error(error_message::not_found, kernel_name, data_set_config_path);
      const nlohmann::ordered_json& data_set_kernel_json = data_set_document.at(kernel_name);

      const std::vector<Knob> knobs = read_knobs(kernel_json, data_set_kernel_json);
      KernelBuildConfig kernel_build_config;
      kernel_build_config.set_name(kernel_name);
      kernel_build_config.set_knobs(knobs);
      kernel_build_configs.push_back(kernel_build_config);
    }
    return kernel_build_configs;
  }

  /// Returns a JSON file as it is, its keys in the file's order.
  ///
  ///   path   the file to read
  static nlohmann::ordered_json read_json_file(const std::string& path) {
    std::ifstream file(path);
    // A file that cannot be opened would otherwise read as empty JSON, and the error would not name the file.
    if (!file) throw Error(error_message::cannot_open, path);
    // ordered_json keeps the kernels and their knobs in the file's order; plain json would sort them by name.
    return nlohmann::ordered_json::parse(file);
  }

  /// Returns a kernel's knobs in kernels_build_config.json's order, each with its run type from
  /// kernels_build_config.json and its values from data_set_config.json.
  ///
  ///   kernel_json            the kernel's part of kernels_build_config.json
  ///   data_set_kernel_json   the kernel's part of data_set_config.json
  static std::vector<Knob> read_knobs(const nlohmann::ordered_json& kernel_json, const nlohmann::ordered_json& data_set_kernel_json) {
    const nlohmann::ordered_json& knobs_json = kernel_json.at(knobs_key);
    const nlohmann::ordered_json& data_set_knobs_json = data_set_kernel_json.at(knobs_key);
    std::vector<Knob> knobs;
    // Each knob is a key, its name, and a value: its run type in one file, its values in the other.
    const auto knob_entries = knobs_json.items();
    for (const auto& knob_entry : knob_entries) {
      const std::string knob_name = knob_entry.key();
      const nlohmann::ordered_json& knob_json = knob_entry.value();
      const nlohmann::ordered_json& run_type_json = knob_json.at(run_type_key);
      const std::string run_type_text = run_type_json.get<std::string>();
      const RunType run_type = run_type_from(run_type_text);

      const nlohmann::ordered_json& data_set_knob_json = data_set_knobs_json.at(knob_name);
      const nlohmann::ordered_json& values_json = data_set_knob_json.at(values_key);
      const std::vector<int> knob_values = values_json.get<std::vector<int>>();

      Knob knob;
      knob.set_name(knob_name);
      knob.set_values(knob_values);
      knob.set_run_type(run_type);
      knobs.push_back(knob);
    }
    return knobs;
  }

  /// Returns the run type kernels_build_config.json spells as "compiled" or "launched".
  ///
  ///   text   the run_type as kernels_build_config.json writes it
  static RunType run_type_from(const std::string& text) {
    if (text == compiled_text) return RunType::compiled;
    if (text == launched_text) return RunType::launched;
    throw Error(error_message::unknown_value, run_type_key, text);
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_KERNEL_BUILD_CONFIG_H
