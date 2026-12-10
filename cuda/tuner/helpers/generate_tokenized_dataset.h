// generate_tokenized_dataset.h: turns a kernel's settings file, its raw data set or its warmup, into a tokenized
// data set the model reads: each setting's values replaced by their token ids from dictionary.json. It also reads a
// tokenized file back.
#ifndef TUNER_GENERATE_TOKENIZED_DATASET_H
#define TUNER_GENERATE_TOKENIZED_DATASET_H

#include <cstddef>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../structures/Error.h"
#include "../structures/Tokenizer.h"

namespace tuner {

inline void write_setting_tokens(const Tokenizer& tokenizer, const std::string& settings_path, const std::string& tokens_path);
inline std::vector<std::vector<int>> read_setting_tokens(const std::string& tokens_path);

/// Reads a settings file and writes each setting as its tokens to another file: one setting a line, its tokens apart by
/// commas, under the same first line of names.
///
///   tokenizer       dictionary.json's tokenizer
///   settings_path   the settings file to read, such as cuda/tuner/data-set/qkv_warmup.csv
///   tokens_path     the file to write the tokens to
inline void write_setting_tokens(const Tokenizer& tokenizer, const std::string& settings_path, const std::string& tokens_path) {
  std::ifstream settings_file(settings_path);
  if (!settings_file) throw Error(error_message::cannot_open, settings_path);
  std::ofstream tokens_file(tokens_path);
  if (!tokens_file) throw Error(error_message::cannot_open, tokens_path);

  std::string names_line;
  std::getline(settings_file, names_line);
  tokens_file << names_line << "\n";
  std::vector<std::string> setting_names;
  std::stringstream names_stream(names_line);
  for (std::string name; std::getline(names_stream, name, ',');) setting_names.push_back(name);

  for (std::string line; std::getline(settings_file, line);) {
    std::vector<int> setting_values;
    std::stringstream values_stream(line);
    for (std::string value; std::getline(values_stream, value, ',');) {
      const int setting_value = std::stoi(value);
      setting_values.push_back(setting_value);
    }

    const std::vector<int> tokens = tokenizer.convert_setting_to_token_ids(setting_names, setting_values);
    for (std::size_t index = 0; index < tokens.size(); ++index) tokens_file << (index == 0 ? "" : ",") << tokens[index];
    tokens_file << "\n";
  }
}

/// Returns every setting of a tokens file as its token ids, in the file's order.
///
///   tokens_path   the tokens file to read, as write_setting_tokens writes it
inline std::vector<std::vector<int>> read_setting_tokens(const std::string& tokens_path) {
  std::ifstream tokens_file(tokens_path);
  if (!tokens_file) throw Error(error_message::cannot_open, tokens_path);

  // The first line holds the names, not token ids.
  std::string names_line;
  std::getline(tokens_file, names_line);

  std::vector<std::vector<int>> settings;
  for (std::string line; std::getline(tokens_file, line);) {
    std::vector<int> token_ids;
    std::stringstream line_stream(line);
    for (std::string token_id_text; std::getline(line_stream, token_id_text, ',');) {
      const int token_id = std::stoi(token_id_text);
      token_ids.push_back(token_id);
    }
    settings.push_back(token_ids);
  }
  return settings;
}

}  // namespace tuner

#endif  // TUNER_GENERATE_TOKENIZED_DATASET_H
