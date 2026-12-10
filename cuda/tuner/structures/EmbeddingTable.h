// EmbeddingTable.h: the model's embedding table, one row of learned numbers for each token id.
#ifndef TUNER_STRUCTURES_EMBEDDING_TABLE_H
#define TUNER_STRUCTURES_EMBEDDING_TABLE_H

#include <cstddef>
#include <random>
#include <vector>

#include "../config/config.h"

namespace tuner {

/// One row of learned numbers for each token id; row 0 is for a value the dictionary has never seen.
class EmbeddingTable {
 private:
  std::vector<std::vector<float>> rows_;  // Every row, rows[token_id], embedding_dim numbers each.

 public:
  const std::vector<std::vector<float>>& get_rows() const { return rows_; }
  void set_rows(const std::vector<std::vector<float>>& rows) { rows_ = rows; }
  const std::vector<float>& get_row(std::size_t token_id) const { return rows_[token_id]; }
  void set_row(std::size_t token_id, const std::vector<float>& row) { rows_[token_id] = row; }

  /// Returns a table with a row for each token id, filled with small random numbers.
  ///
  ///   vocab_size   how many token ids there are, 0 included: the dictionary's largest id + 1
  static EmbeddingTable make_embedding_table(std::size_t vocab_size) {
    std::mt19937 random(embedding_table_seed);
    std::normal_distribution<float> start_numbers(0.0f, init_std);
    const std::vector<float> empty_row(embedding_dim);
    std::vector<std::vector<float>> rows(vocab_size, empty_row);
    for (std::vector<float>& row : rows) {
      for (float& number : row) number = start_numbers(random);
    }
    EmbeddingTable embedding_table;
    embedding_table.set_rows(rows);
    return embedding_table;
  }

  /// Returns one row for the whole setting: the rows of its token ids added together.
  ///
  ///   token_ids   the setting's token ids, as Tokenizer's convert_setting_to_token_ids gives them
  std::vector<float> make_token_row(const std::vector<int>& token_ids) const {
    std::vector<float> row(embedding_dim, 0.0f);
    for (const int token_id : token_ids) {
      const std::vector<float>& token_row = get_row(token_id);
      for (std::size_t index = 0; index < embedding_dim; ++index) row[index] += token_row[index];
    }
    return row;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_EMBEDDING_TABLE_H
