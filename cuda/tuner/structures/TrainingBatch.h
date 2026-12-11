// TrainingBatch.h: one batch of timed settings for one training step, laid out as the cost model reads it.
#ifndef TUNER_STRUCTURES_TRAINING_BATCH_H
#define TUNER_STRUCTURES_TRAINING_BATCH_H

#include <vector>

namespace tuner {

/// One batch of timed settings: batch_shapes shapes, each with batch_settings_per_shape of its settings, one shape's
/// after another.
class TrainingBatch {
 private:
  std::vector<int> token_ids_;  // {settings x knob_count}: each setting's token ids, one setting after another.
  std::vector<float> real_scores_;  // {settings}: each setting's real score, in the same order.

 public:
  const std::vector<int>& get_token_ids() const { return token_ids_; }
  void set_token_ids(const std::vector<int>& token_ids) { token_ids_ = token_ids; }
  const std::vector<float>& get_real_scores() const { return real_scores_; }
  void set_real_scores(const std::vector<float>& real_scores) { real_scores_ = real_scores; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAINING_BATCH_H
