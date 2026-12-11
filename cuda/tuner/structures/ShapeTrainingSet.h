// ShapeTrainingSet.h: what the cost model trains on for one shape: every timed setting of it that ran.
#ifndef TUNER_STRUCTURES_SHAPE_TRAINING_SET_H
#define TUNER_STRUCTURES_SHAPE_TRAINING_SET_H

#include <vector>

namespace tuner {

/// One shape's timed settings that ran, each as its token ids, and the real score each one got.
class ShapeTrainingSet {
 private:
  std::vector<std::vector<int>> setting_token_ids_;  // Each setting's token ids.
  std::vector<float> real_scores_;  // Each setting's real score, in the same order.

 public:
  const std::vector<std::vector<int>>& get_setting_token_ids() const { return setting_token_ids_; }
  void set_setting_token_ids(const std::vector<std::vector<int>>& setting_token_ids) { setting_token_ids_ = setting_token_ids; }
  const std::vector<float>& get_real_scores() const { return real_scores_; }
  void set_real_scores(const std::vector<float>& real_scores) { real_scores_ = real_scores; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_SHAPE_TRAINING_SET_H
