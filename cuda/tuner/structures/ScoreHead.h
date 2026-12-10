// ScoreHead.h: the model's score head, its last layer.
#ifndef TUNER_STRUCTURES_SCORE_HEAD_H
#define TUNER_STRUCTURES_SCORE_HEAD_H

#include <random>
#include <vector>

#include "../config/config.h"
#include "EmbeddingTable.h"

namespace tuner {

/// The score head, the model's last layer: it turns a setting's row into its score with a weight for each number of
/// the row, and a bias.
class ScoreHead {
 private:
  // One weight for each number of a setting's row.
  std::vector<float> weights_ = std::vector<float>(embedding_dim, 0.0f);
  float bias_ = 0.0f;  // The number added to every score.

 public:
  const std::vector<float>& get_weights() const { return weights_; }
  void set_weights(const std::vector<float>& weights) { weights_ = weights; }
  float get_bias() const { return bias_; }
  void set_bias(float bias) { bias_ = bias; }

  /// Returns a score head whose weights are small random numbers and whose bias is 0.
  static ScoreHead make_score_head() {
    // Weights of 0 would give the table's rows no push in the first steps, since each row's change is scaled by
    // the weights, so the model would learn only the bias for a long time.
    std::mt19937 random(score_head_seed);
    std::normal_distribution<float> start_numbers(0.0f, init_std);
    std::vector<float> weights(embedding_dim);
    for (float& weight : weights) weight = start_numbers(random);
    ScoreHead score_head;
    score_head.set_weights(weights);
    return score_head;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_SCORE_HEAD_H
