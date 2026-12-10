// Tokenizer.h: turns a kernel's settings into the model's token ids, using dictionary.json.
#ifndef TUNER_STRUCTURES_TOKENIZER_H
#define TUNER_STRUCTURES_TOKENIZER_H

#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

#include "../config/config.h"
#include "Error.h"
#include "KernelSetting.h"
#include "../lib/json.hpp"

namespace tuner {

/// Turns settings into token ids: each value of each knob has a token id of its own in dictionary.json.
class Tokenizer {
 private:
  nlohmann::ordered_json dictionary_;  // dictionary.json as it is in the file.
  int vocab_size_ = 0;  // How many token ids there are, 0 included: the model's table has one row for each.

 public:
  const nlohmann::ordered_json& get_dictionary() const { return dictionary_; }
  void set_dictionary(const nlohmann::ordered_json& dictionary) { dictionary_ = dictionary; }
  int get_vocab_size() const { return vocab_size_; }
  void set_vocab_size(int vocab_size) { vocab_size_ = vocab_size; }

  /// Makes a tokenizer holding dictionary.json and its vocab_size, read when the tokenizer is made.
  ///
  ///   path   the dictionary.json to read; default_dictionary_path when not given
  explicit Tokenizer(const std::string& path = default_dictionary_path) {
    std::ifstream file(path);
    if (!file) throw Error(error_message::cannot_open, path);
    const nlohmann::ordered_json dictionary = nlohmann::ordered_json::parse(file);
    const int vocab_size = count_vocab_size(dictionary);
    set_dictionary(dictionary);
    set_vocab_size(vocab_size);
  }

  /// Returns every setting's token ids, in the settings' order.
  ///
  ///   knob_names        the knobs' names, as the settings file's first line gives them
  ///   kernel_settings   the settings
  std::vector<std::vector<int>> convert_settings_to_token_ids(const std::vector<std::string>& knob_names, const std::vector<KernelSetting>& kernel_settings) const {
    std::vector<std::vector<int>> settings_token_ids;
    for (const KernelSetting& kernel_setting : kernel_settings) {
      const std::vector<int>& knob_values = kernel_setting.get_knob_values();
      const std::vector<int> token_ids = convert_setting_to_token_ids(knob_names, knob_values);
      settings_token_ids.push_back(token_ids);
    }
    return settings_token_ids;
  }

  /// Returns one setting's token ids: each knob's value looked up in the dictionary, in the setting's order.
  ///
  ///   knob_names    the knobs' names, as the settings file's first line gives them
  ///   knob_values   the setting's values, in the same order
  std::vector<int> convert_setting_to_token_ids(const std::vector<std::string>& knob_names, const std::vector<int>& knob_values) const {
    const nlohmann::ordered_json& dictionary = get_dictionary();
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    std::vector<int> token_ids;
    for (std::size_t knob_index = 0; knob_index < knob_names.size(); ++knob_index) {
      const std::string& knob_name = knob_names[knob_index];
      // JSON keys are text, so the value is looked up as text.
      const int knob_value = knob_values[knob_index];
      const std::string value_text = std::to_string(knob_value);
      const nlohmann::ordered_json& knob_json = knobs_json.at(knob_name);
      const nlohmann::ordered_json& token_json = knob_json.at(value_text);
      const int token_id = token_json.get<int>();
      token_ids.push_back(token_id);
    }
    return token_ids;
  }

  /// Returns how many token ids there are, 0 included: the dictionary's largest token id + 1.
  ///
  ///   dictionary   dictionary.json as it is in the file
  static int count_vocab_size(const nlohmann::ordered_json& dictionary) {
    const nlohmann::ordered_json& kernels_json = dictionary.at(dictionary_kernel_key);
    const nlohmann::ordered_json& knobs_json = dictionary.at(dictionary_knobs_key);
    const nlohmann::ordered_json& categories_json = dictionary.at(dictionary_categories_key);
    const int largest_kernel_token_id = find_largest_token_id(kernels_json);
    const int largest_knob_token_id = find_largest_token_id(knobs_json);
    const int largest_category_token_id = find_largest_token_id(categories_json);
    int largest_token_id = largest_kernel_token_id;
    if (largest_knob_token_id > largest_token_id) largest_token_id = largest_knob_token_id;
    if (largest_category_token_id > largest_token_id) largest_token_id = largest_category_token_id;
    return largest_token_id + 1;
  }

  /// Returns the largest token id in a part of the dictionary, looking inside each knob or category it holds.
  ///
  ///   part_json   a part of dictionary.json: token ids, or groups of them
  static int find_largest_token_id(const nlohmann::ordered_json& part_json) {
    int largest_token_id = 0;
    for (const nlohmann::ordered_json& entry_json : part_json) {
      // A knob or a category is a group of token ids; a kernel is one token id.
      int token_id = 0;
      if (entry_json.is_object()) {
        token_id = find_largest_token_id(entry_json);
      } else {
        token_id = entry_json.get<int>();
      }
      if (token_id > largest_token_id) largest_token_id = token_id;
    }
    return largest_token_id;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TOKENIZER_H
