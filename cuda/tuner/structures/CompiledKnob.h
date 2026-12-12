// CompiledKnob.h: a knob built into the kernel, so each of its values needs its own build.
#ifndef TUNER_STRUCTURES_COMPILED_KNOB_H
#define TUNER_STRUCTURES_COMPILED_KNOB_H

#include <string>
#include <vector>

#include "Enums.h"
#include "KernelBuildConfig.h"
#include "Knob.h"

namespace tuner {

/// A knob built into the kernel: a knob whose run type is compiled.
class CompiledKnob : public Knob {
 public:
  /// Returns the kernel's compiled knobs, in kernels_build_config.json's order: only they make a build, since a
  /// launched knob's value is given when the kernel runs, not when it is built.
  ///
  ///   kernel_build_config   the kernel, for its knobs
  static std::vector<CompiledKnob> get_compiled_knobs(const KernelBuildConfig& kernel_build_config) {
    const std::vector<Knob>& knobs = kernel_build_config.get_knobs();
    std::vector<CompiledKnob> compiled_knobs;
    for (const Knob& knob : knobs) {
      const RunType run_type = knob.get_run_type();
      if (run_type != RunType::compiled) continue;
      const std::string& knob_name = knob.get_name();
      const std::vector<int>& knob_values = knob.get_values();
      CompiledKnob compiled_knob;
      compiled_knob.set_name(knob_name);
      compiled_knob.set_values(knob_values);
      compiled_knob.set_run_type(run_type);
      compiled_knobs.push_back(compiled_knob);
    }
    return compiled_knobs;
  }

  /// Returns every combination of the compiled knobs' values, one value for each knob in their order: one build each.
  ///
  ///   compiled_knobs   the kernel's compiled knobs, as get_compiled_knobs gives them
  static std::vector<std::vector<int>> get_compiled_combinations(const std::vector<CompiledKnob>& compiled_knobs) {
    // Start from one empty combination and add the knobs one at a time: each combination made so far is copied once
    // for each value of the next knob, with that value added at its end.
    const std::vector<int> empty_combination;
    std::vector<std::vector<int>> combinations = {empty_combination};
    for (const CompiledKnob& compiled_knob : compiled_knobs) {
      std::vector<std::vector<int>> longer_combinations;
      const std::vector<int>& knob_values = compiled_knob.get_values();
      for (const std::vector<int>& combination : combinations) {
        for (const int knob_value : knob_values) {
          std::vector<int> longer_combination = combination;
          longer_combination.push_back(knob_value);
          longer_combinations.push_back(longer_combination);
        }
      }
      combinations = longer_combinations;
    }
    return combinations;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_COMPILED_KNOB_H
