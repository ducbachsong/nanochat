// Knob.h: one knob of a kernel, the values to try for it and whether it is compiled or launched.
#ifndef TUNER_STRUCTURES_KNOB_H
#define TUNER_STRUCTURES_KNOB_H

#include <string>
#include <vector>

#include "Enums.h"

namespace tuner {

/// One knob: the values to try for it and whether it is compiled or launched.
class Knob {
 private:
  std::string name_;  // The knob's name.
  std::vector<int> values_;  // The values to try for it.
  RunType run_type_ = RunType::compiled;  // Whether it is compiled or launched.

 public:
  const std::string& get_name() const { return name_; }
  void set_name(const std::string& name) { name_ = name; }
  const std::vector<int>& get_values() const { return values_; }
  void set_values(const std::vector<int>& values) { values_ = values; }
  RunType get_run_type() const { return run_type_; }
  void set_run_type(RunType run_type) { run_type_ = run_type; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_KNOB_H
