// Enums.h: every enum class the tuner uses, side by side.
#ifndef TUNER_STRUCTURES_ENUMS_H
#define TUNER_STRUCTURES_ENUMS_H

namespace tuner {

/// Whether a knob is built into the kernel or given to it when it is launched.
enum class RunType { compiled, launched };

/// How a setting's run ended, as the dictionary's status names it.
enum class RunStatus { not_run, ran, compile_failed, launch_failed, wrong_result };

}  // namespace tuner

#endif  // TUNER_STRUCTURES_ENUMS_H
