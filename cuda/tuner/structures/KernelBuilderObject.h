// KernelBuilderObject.h: one built copy of a kernel, the object file nvcc made for one combination of its compiled knobs.
#ifndef TUNER_STRUCTURES_KERNEL_BUILDER_OBJECT_H
#define TUNER_STRUCTURES_KERNEL_BUILDER_OBJECT_H

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "KernelRunResult.h"

namespace tuner {

/// One built copy of a kernel: the compiled knobs' values it is built for, the nvcc command that builds it, where
/// its object file is, and how its build ended.
class KernelBuilderObject {
 private:
  std::vector<int> compiled_values_;  // One value for each compiled knob, in kernels_build_config.json's order.
  std::string command_;  // The nvcc command that builds it.
  std::string path_;  // The object file nvcc wrote.
  // How its build ended: compile_failed when nvcc could not build it. A failed build is kept, because the model learns
  // from it which settings cannot be built.
  KernelRunResult kernel_run_result_;

 public:
  const std::vector<int>& get_compiled_values() const { return compiled_values_; }
  void set_compiled_values(const std::vector<int>& compiled_values) { compiled_values_ = compiled_values; }
  const std::string& get_command() const { return command_; }
  void set_command(const std::string& command) { command_ = command; }
  const std::string& get_path() const { return path_; }
  void set_path(const std::string& path) { path_ = path; }
  const KernelRunResult& get_kernel_run_result() const { return kernel_run_result_; }
  void set_kernel_run_result(const KernelRunResult& kernel_run_result) { kernel_run_result_ = kernel_run_result; }

  /// Returns the nvcc commands of the copies, in their order.
  ///
  ///   kernel_objects   the copies of a kernel
  static std::vector<std::string> get_all_commands(const std::vector<KernelBuilderObject>& kernel_objects) {
    std::vector<std::string> commands;
    for (const KernelBuilderObject& kernel_object : kernel_objects) {
      const std::string& command = kernel_object.get_command();
      commands.push_back(command);
    }
    return commands;
  }

  /// Runs every command, as many at once as there are workers, and returns each command's exit code in the commands'
  /// order: 0 when it succeeded.
  ///
  ///   commands   the shell commands to run, such as nvcc commands
  ///   workers    how many commands run at once; cpu_count() when not given
  static std::vector<int> run_commands_in_parallel(const std::vector<std::string>& commands,
                                                   std::size_t workers = cpu_count()) {
    const std::size_t command_count = commands.size();
    std::vector<int> exit_codes(command_count, 0);
    // The next command no worker has taken yet: each worker takes one, runs it, then takes the next.
    std::atomic<std::size_t> next_index(0);
    const auto work = [&commands, &exit_codes, &next_index, command_count]() {
      for (std::size_t index = next_index++; index < command_count; index = next_index++) {
        const std::string& command = commands[index];
        const char* command_text = command.c_str();
        exit_codes[index] = std::system(command_text);
      }
    };

    // More workers than commands would only start threads with nothing to do.
    const std::size_t thread_count = std::min(workers, command_count);
    std::vector<std::thread> threads;
    for (std::size_t thread_index = 0; thread_index < thread_count; ++thread_index) threads.emplace_back(work);
    for (std::thread& thread : threads) thread.join();
    return exit_codes;
  }

  /// Returns how many commands the machine can run at once: its CPU cores, counting each hardware thread.
  static std::size_t cpu_count() {
    // The standard library gives 0 when it cannot tell; one at a time still works.
    const std::size_t count = std::thread::hardware_concurrency();
    return count == 0 ? 1 : count;
  }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_KERNEL_BUILDER_OBJECT_H
