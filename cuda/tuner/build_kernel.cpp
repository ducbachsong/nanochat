// build_kernel.cpp: the program that builds the tuner's program for one kernel, on the CPU, using every core at once.
//
// It writes the copy file into the build folder, compiles it once for every combination of the kernel's compiled knobs'
// values in data_set_config.json, each into its own object file with its log beside it, then links them all with the
// tuner's main file into one program. It runs from the repository's root.
//
// A compiled knob is a template parameter of the kernel, so each value needs its own build: each nvcc command passes
// each compiled knob as a macro of its own, KNOB_ and the knob's name in capitals (-DKNOB_ROW_GROUPS=2). Launched
// knobs are not in it. KernelBuilderObject's run_commands_in_parallel runs the commands with one on each core at a
// time: when a command finishes, its core takes the next one not yet started.
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "config/config.h"
#include "structures/CompiledKnob.h"
#include "structures/Enums.h"
#include "structures/Error.h"
#include "structures/KernelBuilderObject.h"
#include "structures/KernelBuildConfig.h"
#include "structures/KernelRunResult.h"

namespace tuner {

// The copy file, the same for every kernel. It includes no run file itself: each build puts the kernel's run file in
// front of it (nvcc -include), which gives add_kernel_copy and KERNEL_COMPILED_KNOBS, and passes the knobs as KNOB_
// macros. Setting is_added when the program starts, before main runs, adds the copy to kernel_copies(); the unnamed
// namespace keeps is_added private to its object file, so the many copies linked together do not clash.
constexpr const char* kernel_copy_source = R"(namespace tuner {
namespace {
const bool is_added = add_kernel_copy<KERNEL_COMPILED_KNOBS>();
}  // namespace
}  // namespace tuner
)";

std::string write_kernel_copy_source(const std::string& build_folder = default_build_folder);
std::string make_run_path(const std::string& kernel_name);
std::vector<KernelBuilderObject> build_kernel(const KernelBuildConfig& kernel_build_config, const std::string& source_path, const std::string& run_path, const std::string& build_folder = default_build_folder);
std::string make_file_stem_from_compiled_values(const std::vector<int>& compiled_values);
std::string build_command(const std::vector<CompiledKnob>& compiled_knobs, const std::vector<int>& compiled_values, const std::string& source_path, const std::string& run_path, const std::string& object_path, const std::string& log_path);
std::string make_nvcc_flags();
std::string make_knob_macro_name(const std::string& knob_name);
std::vector<KernelBuilderObject> select_built_kernel_objects(const std::vector<KernelBuilderObject>& kernel_objects);
std::string link_objects_into_program(const KernelBuildConfig& kernel_build_config, const std::vector<KernelBuilderObject>& built_kernel_objects, const std::string& run_path, const std::string& main_path, const std::string& build_folder = default_build_folder);
void write_object_list(const std::vector<KernelBuilderObject>& built_kernel_objects, const std::string& object_list_path);
std::string make_link_command(const std::string& run_path, const std::string& main_path, const std::string& object_list_path, const std::string& program_path);

}  // namespace tuner

int main() {
  using namespace tuner;
  try {
    const KernelBuildConfig kernel_build_config = KernelBuildConfig::read_kernel_build_config(built_kernel_name);
    const std::string source_path = write_kernel_copy_source();
    const std::string run_path = make_run_path(built_kernel_name);
    const std::vector<KernelBuilderObject> kernel_objects = build_kernel(kernel_build_config, source_path, run_path);
    const std::vector<KernelBuilderObject> built_kernel_objects = select_built_kernel_objects(kernel_objects);
    const std::size_t copy_count = kernel_objects.size();
    const std::size_t built_count = built_kernel_objects.size();
    const std::size_t failed_count = copy_count - built_count;
    std::printf("%zu copies built, %zu failed\n", built_count, failed_count);

    const std::string program_path = link_objects_into_program(kernel_build_config, built_kernel_objects, run_path, tune_main_path);
    const char* program_text = program_path.c_str();
    std::printf("program: %s\n", program_text);
  } catch (const std::exception& error) {
    const char* message = error.what();
    const Error tuner_error(message);
    tuner_error.print();
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

namespace tuner {

/// Writes the copy file into the build folder and returns its path.
///
///   build_folder   where the copy file goes; default_build_folder when not given
std::string write_kernel_copy_source(const std::string& build_folder) {
  std::filesystem::create_directories(build_folder);
  const std::string source_path = build_folder + "/" + copy_source_file_name;
  std::ofstream source_file(source_path);
  if (!source_file) throw Error(error_message::cannot_open, source_path);
  source_file << kernel_copy_source;
  return source_path;
}

/// Returns the path of a kernel's run file, made from its name.
///
///   kernel_name   the kernel's name, as kernels_build_config.json names it
std::string make_run_path(const std::string& kernel_name) {
  const std::string folder_path = kernel_runs_folder;
  return folder_path + "/" + kernel_name + run_file_suffix;
}

/// Compiles the source once for every combination of the kernel's compiled knobs, all at once, each into its own object
/// file with its log beside it, and returns every copy with how its build ended.
///
///   kernel_build_config   the kernel, for its name and its knobs
///   source_path           the file nvcc compiles, the same for every kernel
///   run_path              the kernel's run file, put in front of the source
///   build_folder          where the kernel's folder of object files goes; default_build_folder when not given
std::vector<KernelBuilderObject> build_kernel(const KernelBuildConfig& kernel_build_config, const std::string& source_path, const std::string& run_path, const std::string& build_folder) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string kernel_folder = build_folder + "/" + kernel_name;
  std::filesystem::create_directories(kernel_folder);

  const std::vector<CompiledKnob> compiled_knobs = CompiledKnob::get_compiled_knobs(kernel_build_config);
  const std::vector<std::vector<int>> compiled_combinations = CompiledKnob::get_compiled_combinations(compiled_knobs);
  std::vector<KernelBuilderObject> kernel_objects;
  for (const std::vector<int>& compiled_values : compiled_combinations) {
    const std::string file_stem = make_file_stem_from_compiled_values(compiled_values);
    const std::string object_path = kernel_folder + "/" + file_stem + object_extension;
    const std::string log_path = kernel_folder + "/" + file_stem + log_extension;
    const std::string command = build_command(compiled_knobs, compiled_values, source_path, run_path, object_path, log_path);
    KernelBuilderObject kernel_object;
    kernel_object.set_compiled_values(compiled_values);
    kernel_object.set_path(object_path);
    kernel_object.set_command(command);
    kernel_objects.push_back(kernel_object);
  }

  const std::vector<std::string> commands = KernelBuilderObject::get_all_commands(kernel_objects);
  const std::vector<int> exit_codes = KernelBuilderObject::run_commands_in_parallel(commands);
  // A copy nvcc could not build is kept, marked compile_failed: the model learns from it which settings cannot be
  // built. A copy that built keeps not_run until it is timed.
  for (std::size_t index = 0; index < kernel_objects.size(); ++index) {
    const bool built = exit_codes[index] == 0;
    if (built) continue;
    KernelRunResult kernel_run_result;
    kernel_run_result.set_status(RunStatus::compile_failed);
    KernelBuilderObject& kernel_object = kernel_objects[index];
    kernel_object.set_kernel_run_result(kernel_run_result);
  }
  return kernel_objects;
}

/// Returns the file name, without its extension, that a copy's object file and log share: its compiled knobs' values
/// joined by "_".
///
///   compiled_values   one value for each compiled knob
///
///   example output -> 2_128_4_2_168_3_8
std::string make_file_stem_from_compiled_values(const std::vector<int>& compiled_values) {
  std::string file_stem;
  for (std::size_t index = 0; index < compiled_values.size(); ++index) {
    const std::string separator = index == 0 ? "" : "_";
    const int compiled_value = compiled_values[index];
    const std::string value_text = std::to_string(compiled_value);
    file_stem += separator + value_text;
  }
  return file_stem;
}

/// Returns the nvcc command that compiles the source into an object file at the compiled knobs' values, and writes what
/// nvcc prints into a log.
///
///   compiled_knobs    the kernel's compiled knobs, for their names
///   compiled_values   one value for each compiled knob, in the same order
///   source_path       the file nvcc compiles
///   run_path          the kernel's run file, put in front of the source
///   object_path       where nvcc writes the object file
///   log_path          where what nvcc prints goes
///
///   example output -> nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -c -DKNOB_ROW_GROUPS=2
///       -DKNOB_COLUMNS=128 -DKNOB_STAGES=4 -DKNOB_CLUSTER=2 -DKNOB_PRODUCER_REGISTERS=168 -DKNOB_IN_FLIGHT=3
///       -DKNOB_PROMOTION_STEPS=8 -include cuda/tuner/kernel_runs/qkv_run.cuh cuda/tuner/build/kernel_copy.cu
///       -o cuda/tuner/build/qkv/2_128_4_2_168_3_8.o
///       > cuda/tuner/build/qkv/2_128_4_2_168_3_8.log 2>&1
std::string build_command(const std::vector<CompiledKnob>& compiled_knobs, const std::vector<int>& compiled_values, const std::string& source_path, const std::string& run_path, const std::string& object_path, const std::string& log_path) {
  const std::string flags = make_nvcc_flags();
  std::ostringstream command;
  command << nvcc_path << ' ' << flags << ' ' << compile_only_flag;
  for (std::size_t knob_index = 0; knob_index < compiled_knobs.size(); ++knob_index) {
    const CompiledKnob& compiled_knob = compiled_knobs[knob_index];
    const std::string& knob_name = compiled_knob.get_name();
    const std::string macro_name = make_knob_macro_name(knob_name);
    const int knob_value = compiled_values[knob_index];
    command << ' ' << define_flag << macro_name << '=' << knob_value;
  }
  command << ' ' << pre_include_flag << ' ' << run_path << ' ' << source_path << ' ' << output_flag << ' ' << object_path;
  command << ' ' << output_redirect << ' ' << log_path << ' ' << errors_to_output_redirect;
  return command.str();
}

/// Returns the flags every build uses, made from config.h's build settings: -O3 -std=c++17 -gencode
/// arch=compute_90a,code=sm_90a.
std::string make_nvcc_flags() {
  std::ostringstream flags;
  flags << optimization_flag << optimization_level << ' ' << standard_flag << cpp_standard << ' ' << gencode_flag
        << ' ' << virtual_architecture_prefix << gpu_architecture << ',' << real_architecture_prefix
        << gpu_architecture;
  return flags.str();
}

/// Returns the macro a compiled knob is passed as: "row_groups" gives "KNOB_ROW_GROUPS".
///
///   knob_name   the knob's name as kernels_build_config.json writes it
std::string make_knob_macro_name(const std::string& knob_name) {
  std::string macro_name = knob_macro_prefix;
  for (const char letter : knob_name) {
    // std::toupper takes the letter as an unsigned char and gives back an int.
    const unsigned char letter_code = static_cast<unsigned char>(letter);
    const int capital_code = std::toupper(letter_code);
    macro_name += static_cast<char>(capital_code);
  }
  return macro_name;
}

/// Returns the copies whose build succeeded, the only ones with an object file to link.
///
///   kernel_objects   every copy build_kernel returned, failed builds included
std::vector<KernelBuilderObject> select_built_kernel_objects(const std::vector<KernelBuilderObject>& kernel_objects) {
  std::vector<KernelBuilderObject> built_kernel_objects;
  for (const KernelBuilderObject& kernel_object : kernel_objects) {
    const KernelRunResult& kernel_run_result = kernel_object.get_kernel_run_result();
    const RunStatus status = kernel_run_result.get_status();
    const bool failed = status == RunStatus::compile_failed;
    if (failed) continue;
    built_kernel_objects.push_back(kernel_object);
  }
  return built_kernel_objects;
}

/// Compiles the tuner's main file and links it with every built copy into the program that tunes the kernel, and
/// returns the program's path. The program is named for the kernel and sits beside its object files.
///
///   kernel_build_config    the kernel, for its name
///   built_kernel_objects   the copies whose build succeeded, as select_built_kernel_objects returns them
///   run_path               the kernel's run file, put in front of the main file
///   main_path              the file with the program's main
///   build_folder           where the kernel's folder of object files is; default_build_folder when not given
std::string link_objects_into_program(const KernelBuildConfig& kernel_build_config, const std::vector<KernelBuilderObject>& built_kernel_objects, const std::string& run_path, const std::string& main_path, const std::string& build_folder) {
  const std::string& kernel_name = kernel_build_config.get_name();
  const std::string kernel_folder = build_folder + "/" + kernel_name;
  const std::string object_list_path = kernel_folder + "/" + object_list_file_name;
  const std::string program_path = kernel_folder + "/" + kernel_name;
  write_object_list(built_kernel_objects, object_list_path);
  const std::string command = make_link_command(run_path, main_path, object_list_path, program_path);
  const char* command_text = command.c_str();
  const int exit_code = std::system(command_text);
  if (exit_code != 0) throw Error(error_message::command_failed, command);
  return program_path;
}

/// Writes the copies' object file paths into a file, one on each line, for nvcc to read during the link.
///
///   built_kernel_objects   the copies to link
///   object_list_path       where to write the list
void write_object_list(const std::vector<KernelBuilderObject>& built_kernel_objects, const std::string& object_list_path) {
  std::ofstream object_list(object_list_path);
  if (!object_list) throw Error(error_message::cannot_open, object_list_path);
  // Each object file is named on its own, not packed into a library: the linker would leave out of a library any
  // object file nothing calls, and these copies are only reached through the table they add themselves to.
  for (const KernelBuilderObject& kernel_object : built_kernel_objects) {
    const std::string& object_path = kernel_object.get_path();
    object_list << object_path << '\n';
  }
}

/// Returns the nvcc command that compiles the main file, with the kernel's run file in front of it, and links it with
/// the object files the list names into one program.
///
///   run_path           the kernel's run file, which says which kernel the main file tunes
///   main_path          the file with the program's main
///   object_list_path   the file that lists the object files, as write_object_list writes it
///   program_path       where nvcc writes the program
///
///   example output -> nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -include
///       cuda/tuner/kernel_runs/qkv_run.cuh cuda/tuner/cost_model_8bit.cu --options-file cuda/tuner/build/qkv/objects.txt
///       -o cuda/tuner/build/qkv/qkv
std::string make_link_command(const std::string& run_path, const std::string& main_path, const std::string& object_list_path, const std::string& program_path) {
  const std::string flags = make_nvcc_flags();
  std::ostringstream command;
  command << nvcc_path << ' ' << flags << ' ' << pre_include_flag << ' ' << run_path << ' ' << main_path;
  command << ' ' << options_file_flag << ' ' << object_list_path;
  command << ' ' << output_flag << ' ' << program_path;
  return command.str();
}

}  // namespace tuner
