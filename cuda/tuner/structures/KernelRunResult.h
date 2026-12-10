// KernelRunResult.h: what one run of a kernel gives back, for the dictionary's fields that are known only after it.
#ifndef TUNER_STRUCTURES_KERNEL_RUN_RESULT_H
#define TUNER_STRUCTURES_KERNEL_RUN_RESULT_H

#include <cstddef>
#include <string>
#include <vector>

#include "../config/config.h"
#include "Enums.h"
#include "KernelSetting.h"

namespace tuner {

/// What one run of a kernel gives back.
class KernelRunResult {
 private:
  RunStatus status_ = RunStatus::not_run;  // How the run ended; not_run until it runs.
  double milliseconds_ = 0.0;  // How long the run took on the GPU; 0 when it did not run.
  double milliseconds_spread_percent_ = 0.0;  // How far apart the slowest and fastest of several runs were, in % of the mean.
  double tflops_ = 0.0;  // Trillions of operations a second the run reached.
  double fp8_peak_percent_ = 0.0;  // Its tflops as a share of the GPU's FP8 tensor-core peak.

 public:
  RunStatus get_status() const { return status_; }
  void set_status(RunStatus status) { status_ = status; }
  double get_milliseconds() const { return milliseconds_; }
  void set_milliseconds(double milliseconds) { milliseconds_ = milliseconds; }
  double get_milliseconds_spread_percent() const { return milliseconds_spread_percent_; }
  void set_milliseconds_spread_percent(double milliseconds_spread_percent) { milliseconds_spread_percent_ = milliseconds_spread_percent; }
  double get_tflops() const { return tflops_; }
  void set_tflops(double tflops) { tflops_ = tflops; }
  double get_fp8_peak_percent() const { return fp8_peak_percent_; }
  void set_fp8_peak_percent(double fp8_peak_percent) { fp8_peak_percent_ = fp8_peak_percent; }

  /// Returns one setting's result: puts the setting into the kernel's input, runs it several times, and adds its speed.
  ///
  ///   kernel_input     what the kernel runs on; it takes the setting's sizes and knobs
  ///   knob_names       the knobs' names, as the settings file's first line gives them
  ///   kernel_setting   the setting to time
  template <typename Input>
  static KernelRunResult time_kernel_setting(Input& kernel_input, const std::vector<std::string>& knob_names, const KernelSetting& kernel_setting) {
    // A template, so set_kernel_setting and run_kernel_several_times come from whichever run file the program includes.
    const std::vector<int>& knob_values = kernel_setting.get_knob_values();
    set_kernel_setting(kernel_input, knob_names, knob_values);
    KernelRunResult kernel_run_result = run_kernel_several_times(kernel_input);
    const std::size_t m = kernel_input.get_m();
    const std::size_t n = kernel_input.get_n();
    const std::size_t k = kernel_input.get_k();
    kernel_run_result.set_speed(m, n, k);
    return kernel_run_result;
  }

  /// Returns whether the kernel ran to the end, so its numbers can be used.
  bool has_run() const {
    const RunStatus status = get_status();
    return status == RunStatus::ran;
  }

  /// Adds the run's speed from its milliseconds: the tflops it reached and their share of the FP8 peak. A run that
  /// did not run keeps both at 0.
  ///
  ///   m   the output's rows
  ///   n   the output's columns
  ///   k   the length of each sum
  void set_speed(std::size_t m, std::size_t n, std::size_t k) {
    const bool ran = has_run();
    if (!ran) return;
    const double milliseconds = get_milliseconds();
    const double tflops = compute_tflops(m, n, k, milliseconds);
    const double fp8_peak_percent = 100.0 * tflops / peak_fp8_tflops;
    set_tflops(tflops);
    set_fp8_peak_percent(fp8_peak_percent);
  }

  /// Returns how many TFLOP/s a product of these sizes ran at in this time.
  ///
  ///   m              the output's rows
  ///   n              the output's columns
  ///   k              the length of each sum
  ///   milliseconds   how long the product took
  static double compute_tflops(double m, double n, double k, double milliseconds) {
    // A product of these sizes does 2 x m x n x k operations: one multiply and one add for each.
    return 2.0 * m * n * k / (milliseconds * 1e-3) / 1e12;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_KERNEL_RUN_RESULT_H
