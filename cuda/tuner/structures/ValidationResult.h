// ValidationResult.h: what one measure of the model on the validation batch gives, printed to watch how well it
// predicts settings at a shape it never trained on.
#ifndef TUNER_STRUCTURES_VALIDATION_RESULT_H
#define TUNER_STRUCTURES_VALIDATION_RESULT_H

namespace tuner {

/// What one measure on the validation batch gives: the model's loss, and how close to the FP8 peak the setting it
/// ranks first, the batch's best setting and its median setting run.
class ValidationResult {
 private:
  float loss_ = 0.0f;  // The model's loss on the validation batch.
  float picked_peak_percent_ = 0.0f;  // The percent of the peak the setting with the highest predicted score reaches.
  float best_peak_percent_ = 0.0f;  // The percent of the peak the batch's fastest setting reaches.
  float median_peak_percent_ = 0.0f;  // The percent of the peak the batch's median setting reaches.

 public:
  float get_loss() const { return loss_; }
  void set_loss(float loss) { loss_ = loss; }
  float get_picked_peak_percent() const { return picked_peak_percent_; }
  void set_picked_peak_percent(float picked_peak_percent) { picked_peak_percent_ = picked_peak_percent; }
  float get_best_peak_percent() const { return best_peak_percent_; }
  void set_best_peak_percent(float best_peak_percent) { best_peak_percent_ = best_peak_percent; }
  float get_median_peak_percent() const { return median_peak_percent_; }
  void set_median_peak_percent(float median_peak_percent) { median_peak_percent_ = median_peak_percent; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_VALIDATION_RESULT_H
