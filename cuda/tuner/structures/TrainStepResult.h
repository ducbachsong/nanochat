// TrainStepResult.h: what one training step of the cost model gives, printed to watch how the training goes.
#ifndef TUNER_STRUCTURES_TRAIN_STEP_RESULT_H
#define TUNER_STRUCTURES_TRAIN_STEP_RESULT_H

namespace tuner {

/// What one training step gives: the batch's loss, the gradients' norm, the learning rate it used and how long it
/// took.
class TrainStepResult {
 private:
  float loss_ = 0.0f;  // The batch's loss before the step.
  float gradient_norm_ = 0.0f;  // The norm of all the gradients together, before they are clipped.
  float learning_rate_ = 0.0f;  // The learning rate the step used, from the schedule.
  double milliseconds_ = 0.0;  // How long the step took, its GPU work included.

 public:
  float get_loss() const { return loss_; }
  void set_loss(float loss) { loss_ = loss; }
  float get_gradient_norm() const { return gradient_norm_; }
  void set_gradient_norm(float gradient_norm) { gradient_norm_ = gradient_norm; }
  float get_learning_rate() const { return learning_rate_; }
  void set_learning_rate(float learning_rate) { learning_rate_ = learning_rate; }
  double get_milliseconds() const { return milliseconds_; }
  void set_milliseconds(double milliseconds) { milliseconds_ = milliseconds; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TRAIN_STEP_RESULT_H
