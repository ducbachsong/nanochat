// generate_warmup_data.h: picks the warmup data, the first settings to time before the model has learned anything.
//
// The kernel's settings (generate_dataset.h's CSV file) are cut into warmup_range_count equal ranges, one after
// another. From each range a random set of settings is picked, the same share of the whole data from each, so the
// warmup covers every part of the data evenly and all the ranges together make warmup_share of it. No setting is
// picked twice. The picked settings are written to their own CSV file, such as
// cuda/tuner/data-set/qkv_warmup.csv.
#ifndef TUNER_GENERATE_WARMUP_DATA_H
#define TUNER_GENERATE_WARMUP_DATA_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "../config/config.h"
#include "../structures/Error.h"
#include "generate_dataset.h"
#include "../structures/KernelConfig.h"

namespace tuner {

inline void write_warmup_settings(const KernelConfig& kernel_config,
                                  const std::string& folder = default_data_set_folder);
inline std::vector<std::size_t> pick_warmup_rows(std::size_t row_count);

/// Reads the kernel's settings file, picks its warmup rows and writes them, under the same first line of names, to a
/// file of their own beside it.
///
///   kernel_config   the kernel, for its name
///   folder          where the settings file is and the warmup file goes; default_data_set_folder when not given
inline void write_warmup_settings(const KernelConfig& kernel_config, const std::string& folder) {
  const std::string& kernel_name = kernel_config.get_name();
  const std::string settings_path = folder + "/" + kernel_name + kernel_settings_extension;
  std::ifstream settings_file(settings_path);
  if (!settings_file) throw Error(error_message::cannot_open, settings_path);

  std::string names_line;
  std::getline(settings_file, names_line);
  std::vector<std::string> rows;
  for (std::string row; std::getline(settings_file, row);) rows.push_back(row);

  const std::string warmup_path = folder + "/" + kernel_name + warmup_suffix + kernel_settings_extension;
  std::ofstream warmup_file(warmup_path);
  if (!warmup_file) throw Error(error_message::cannot_open, warmup_path);
  warmup_file << names_line << "\n";
  const std::size_t row_count = rows.size();
  const std::vector<std::size_t> warmup_rows = pick_warmup_rows(row_count);
  for (const std::size_t row_index : warmup_rows) warmup_file << rows[row_index] << "\n";
}

/// Returns the warmup's row numbers, counted from 0 and in order: from each of the equal ranges, a random set of its
/// rows, each range giving the same share of all the rows.
///
///   row_count   how many settings there are
inline std::vector<std::size_t> pick_warmup_rows(std::size_t row_count) {
  std::mt19937 random(warmup_seed);
  std::vector<std::size_t> picked_rows;
  for (std::size_t range_index = 0; range_index < warmup_range_count; ++range_index) {
    // The range's rows, first to last: the ranges split the rows evenly, the last one ending at the last row.
    const std::size_t first_row = range_index * row_count / warmup_range_count;
    const std::size_t end_row = (range_index + 1) * row_count / warmup_range_count;
    std::vector<std::size_t> range_rows;
    for (std::size_t row = first_row; row < end_row; ++row) range_rows.push_back(row);

    // The range's share of the warmup: warmup_share of its own rows, so every range gives the same amount.
    const std::size_t range_row_count = range_rows.size();
    const long long rounded_count = std::llround(range_row_count * warmup_share);
    const std::size_t pick_count = static_cast<std::size_t>(rounded_count);
    // std::sample keeps the rows it picks in their order, so the file stays in the settings' order.
    std::sample(range_rows.begin(), range_rows.end(), std::back_inserter(picked_rows), pick_count, random);
  }
  return picked_rows;
}

}  // namespace tuner

#endif  // TUNER_GENERATE_WARMUP_DATA_H
