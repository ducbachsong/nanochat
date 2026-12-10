// config.h: every setting the tuner's code uses, in one place: the paths, the kernel to build, how nvcc builds it,
// how the data set and its warmup are made, how the model trains, and the keys and words of the JSON files.
//
// Each path starts from the repository's root, where the programs run.
#ifndef TUNER_CONFIG_CONFIG_H
#define TUNER_CONFIG_CONFIG_H

#include <cstddef>

namespace tuner {

// ---- Paths ----

// The kernels the tuner knows: each one's knobs and their values.
constexpr const char* default_kernels_config_path = "cuda/tuner/config/kernels_config.json";
// The token id of each kernel, each knob's value and each category.
constexpr const char* default_dictionary_path = "cuda/tuner/config/dictionary.json";
// Where each kernel's settings files go: its data set, its warmup and their tokens.
constexpr const char* default_data_set_folder = "cuda/tuner/data-set";
// Where the build writes each kernel's object files, logs and program, one folder for each kernel inside.
constexpr const char* default_build_folder = "cuda/tuner/build";
// The copy file, the same for every kernel, compiled once for each combination of the kernel's compiled knobs.
constexpr const char* copy_source_path = "cuda/tuner/kernel_runs/kernel_copy.cu";
// The file with the main of the program that tunes the kernel.
constexpr const char* tune_main_path = "cuda/tuner/tune_kernel.cu";
// Where each kernel's run file is, and the end of its name after the kernel's name: qkv_run.cuh.
constexpr const char* kernel_runs_folder = "cuda/tuner/kernel_runs";
constexpr const char* run_file_suffix = "_run.cuh";

// ---- The kernel to build ----

// The kernel to build, as kernels_config.json names it.
constexpr const char* built_kernel_name = "qkv";

// ---- The build ----

// The compiler, and the values its flags carry: optimized, C++17, for the H100 (sm_90a, which WGMMA and TMA need).
constexpr const char* nvcc_path = "nvcc";
constexpr const char* optimization_level = "3";
constexpr const char* cpp_standard = "c++17";
constexpr const char* gpu_architecture = "90a";
// nvcc's own spellings of its flags.
constexpr const char* optimization_flag = "-O";
constexpr const char* standard_flag = "-std=";
constexpr const char* gencode_flag = "-gencode";
constexpr const char* virtual_architecture_prefix = "arch=compute_";
constexpr const char* real_architecture_prefix = "code=sm_";
constexpr const char* define_flag = "-D";
constexpr const char* output_flag = "-o";
// Compile only, into an object file: the copy has no main of its own.
constexpr const char* compile_only_flag = "-c";
// nvcc reads more of its command from this file: the link names the object files there, too many for one command.
constexpr const char* options_file_flag = "--options-file";
// nvcc reads this file in front of the source: the copy file is the same for every kernel, and the kernel's run file
// put in front of it says which kernel it is.
constexpr const char* pre_include_flag = "-include";
// The start of the macro each compiled knob is passed as.
constexpr const char* knob_macro_prefix = "KNOB_";
constexpr const char* object_extension = ".o";
// Each copy's log beside its object file: everything nvcc prints while building it, such as why a build failed.
constexpr const char* log_extension = ".log";
// The shell's own spellings: send what a command prints to a file, and its errors to the same place.
constexpr const char* output_redirect = ">";
constexpr const char* errors_to_output_redirect = "2>&1";
// The file in the kernel's folder that lists its object files for the link.
constexpr const char* object_list_file_name = "objects.txt";

// ---- The data set and its warmup ----

// The end of a settings file's name, after the kernel's name.
constexpr const char* kernel_settings_extension = ".csv";
// How many equal ranges the settings are cut into: each one 10% of the data.
constexpr std::size_t warmup_range_count = 10;
// The share of all the settings the warmup takes, from all the ranges together.
constexpr double warmup_share = 0.10;
// The random generator's start, so the same data always gives the same warmup.
constexpr unsigned warmup_seed = 0;
// What the warmup file adds to the kernel's name: qkv_warmup.csv.
constexpr const char* warmup_suffix = "_warmup";

// ---- The model ----

// How many numbers each token's row holds.
constexpr std::size_t embedding_dim = 32;
// The spread of the random numbers a row starts with: small, so no token outweighs the others before training.
constexpr float init_std = 0.02f;
// The random generator's start, so the same table is made every time.
constexpr unsigned embedding_table_seed = 0;
// The random generator's start for the weights, so the same score head is made every time. It differs from the
// table's, so the weights do not repeat the table's first row.
constexpr unsigned score_head_seed = 1;

// ---- The tuning ----

// Rounds of train, pick and time after the warmup.
constexpr int round_count = 10;
// Settings the model picks to time for each shape in each round.
constexpr std::size_t picks_per_shape = 10;
// Times the model trains on every timed setting in each round.
constexpr int epochs_per_round = 20;
// How far one training step moves the numbers toward the right score.
constexpr float learning_rate = 0.01f;

// ---- The GPU ----

// The fixed peak every timed setting is compared with: the H100 PCIe's bfloat16 tensor-core peak.
constexpr double peak_bf16_tflops = 819.5;
// The FP8 tensor cores run at twice the bfloat16 rate.
constexpr double peak_fp8_tflops = 2.0 * peak_bf16_tflops;

// ---- The JSON files' keys and words, and the settings files' size knobs ----

// The keys kernels_config.json uses for each kernel and each knob.
constexpr const char* knobs_key = "knobs";
constexpr const char* values_key = "values";
constexpr const char* run_type_key = "run_type";
// The two words kernels_config.json writes for a knob's run_type.
constexpr const char* compiled_text = "compiled";
constexpr const char* launched_text = "launched";
// The keys of the parts of dictionary.json that hold token ids.
constexpr const char* dictionary_kernel_key = "kernel";
constexpr const char* dictionary_knobs_key = "knobs";
constexpr const char* dictionary_categories_key = "categories";
// The size knobs' names, as kernels_config.json and the settings files write them: together they are a setting's shape.
constexpr const char* m_knob_name = "m";
constexpr const char* n_knob_name = "n";
constexpr const char* k_knob_name = "k";

}  // namespace tuner

#endif  // TUNER_CONFIG_CONFIG_H
