// Error.h: the tuner's error, and every message it can carry.
//
// A file reports a problem by throwing tuner::Error with one of the messages below, then any details of this case,
// such as a path or a name: Error(error_message::cannot_open, path) reads "cannot open the file: cuda/tuner/x.json".
// main catches it and prints it with print().
#ifndef TUNER_STRUCTURES_ERROR_H
#define TUNER_STRUCTURES_ERROR_H

#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tuner {

// Every message the tuner's errors start with, in one place. Each one is general: what it is about comes in the
// details the thrower adds.
namespace error_message {
constexpr const char* cannot_open = "cannot open the file";
constexpr const char* unknown_value = "unknown value";
constexpr const char* not_found = "not found";
constexpr const char* cuda_failed = "a CUDA call failed";
constexpr const char* nvml_failed = "an NVML call failed";
constexpr const char* command_failed = "a command failed";
constexpr const char* wrong_count = "wrong number of values (what for, how many it needs, how many it got)";
}  // namespace error_message

/// An error the tuner reports: one of error_message's messages, then the details of this case.
class Error : public std::runtime_error {
 private:
  /// Returns the message with the details after it.
  ///
  ///   message   the message
  ///   details   the values to add
  template <typename... Details>
  static std::string join(const std::string& message, const Details&... details) {
    std::ostringstream text;
    text << message;
    // ": " before the first detail and ", " before each one after it.
    [[maybe_unused]] const char* separator = ": ";
    ((text << separator << details, separator = ", "), ...);
    return text.str();
  }

 public:
  /// Makes the error "message: detail, detail, ...".
  ///
  ///   message   one of error_message's
  ///   details   any number of values to add, of any type std::ostream can print: a path, a name, a number
  template <typename... Details>
  explicit Error(const std::string& message, const Details&... details)
      : std::runtime_error(join(message, details...)) {}

  /// Prints "error: " and the whole message to stderr.
  void print() const {
    const char* message = what();
    std::fprintf(stderr, "error: %s\n", message);
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_ERROR_H
