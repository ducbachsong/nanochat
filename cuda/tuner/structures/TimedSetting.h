// TimedSetting.h: a setting together with what timing it gave.
#ifndef TUNER_STRUCTURES_TIMED_SETTING_H
#define TUNER_STRUCTURES_TIMED_SETTING_H

#include "KernelRunResult.h"
#include "KernelSetting.h"

namespace tuner {

/// A setting and what timing it gave.
class TimedSetting {
 private:
  KernelSetting kernel_setting_;  // The setting that was timed.
  KernelRunResult kernel_run_result_;  // What its timing gave; not_run until it is timed.

 public:
  const KernelSetting& get_kernel_setting() const { return kernel_setting_; }
  void set_kernel_setting(const KernelSetting& kernel_setting) { kernel_setting_ = kernel_setting; }
  const KernelRunResult& get_kernel_run_result() const { return kernel_run_result_; }
  void set_kernel_run_result(const KernelRunResult& kernel_run_result) { kernel_run_result_ = kernel_run_result; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_TIMED_SETTING_H
