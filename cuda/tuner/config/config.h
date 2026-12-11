// config.h: every setting the tuner's code uses, in one place: the paths, the kernel to build, how nvcc builds it,
// how the data set is made, how the model trains, and the keys and words of the JSON files.
//
// Each path starts from the repository's root, where the programs run.
#ifndef TUNER_CONFIG_CONFIG_H
#define TUNER_CONFIG_CONFIG_H

#include <cstddef>
#include <cstdint>

namespace tuner {

// ---- Paths ----

// The kernels the tuner knows: each one's knobs and their values.
constexpr const char* default_kernels_config_path = "cuda/tuner/config/kernels_config.json";
// The token id of each kernel, each knob's value and each category.
constexpr const char* default_dictionary_path = "cuda/tuner/config/dictionary.json";
// Where each kernel's settings files go: its data set and its tokens.
constexpr const char* default_data_set_folder = "cuda/tuner/data-set";
// Where the build writes each kernel's object files, logs and program, one folder for each kernel inside.
constexpr const char* default_build_folder = "cuda/tuner/build";
// The name of the copy file the build writes into the build folder, the same for every kernel.
constexpr const char* copy_source_file_name = "kernel_copy.cu";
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

// ---- The data set ----

// The end of a settings file's name, after the kernel's name.
constexpr const char* kernel_settings_extension = ".csv";
// The random generator's start for the data set's order of settings, so the same knobs always give the same file.
constexpr unsigned data_set_seed = 4;

// ---- The model ----

// How many numbers each token's row holds. The 8-bit attention takes heads of exactly 128 numbers, and a row is its
// heads side by side, so this is a whole number of 128s: 128 is one head.
constexpr std::size_t embedding_dim = 128;
// How many transformer blocks the tokens pass through, one after another.
constexpr std::size_t block_count = 3;
// The spread of the random numbers the parameters start with: small, so no token outweighs the others before training.
constexpr float init_std = 0.02f;
// The random generator's start for the cost model's first parameters, so the same model is made every time.
constexpr unsigned cost_model_seed = 2;

// ---- The cost model's training ----

// AdamW's settings. The learning rate is how far a step moves the parameters, here its peak, which the schedule below
// rises to; beta1 and beta2 are how much of the old first and second moments each step keeps; eps keeps its division
// from dividing by 0; weight decay pulls the decayed parameters a little toward 0 each step.
constexpr float adamw_learning_rate = 1e-3f;
constexpr float adamw_beta1 = 0.9f;
constexpr float adamw_beta2 = 0.95f;
constexpr float adamw_eps = 1e-8f;
constexpr float adamw_weight_decay = 0.01f;
// The norm all the gradients together are clipped to before a step, so one large gradient cannot throw the model off.
constexpr float max_gradient_norm = 1.0f;
// The ranking loss's softness: the smaller, the more it cares only about which setting is fastest.
constexpr float ranking_temperature = 0.05f;
// The weight of the squared error added to the ranking loss, which keeps the scores near the real ones.
constexpr float regression_weight = 0.1f;
// A batch: this many shapes, each with this many of its timed settings, so the loss compares settings within a shape.
// The 8-bit products take rows in multiples of 16, so the batch's settings, shapes times settings, must be one too.
constexpr std::size_t batch_shapes = 16;
constexpr std::size_t batch_settings_per_shape = 16;
// The random generator's start for picking each batch's shapes and settings, so the same timings train the same way.
constexpr unsigned batch_seed = 3;
// The training's steps in all, over every round; the tuning stops when the model has trained them all.
constexpr int train_steps = 5000;
// The learning rate's schedule: a straight line up to adamw_learning_rate over the first warmup_steps steps, then half
// a cosine down to min_learning_rate at the last step.
constexpr int warmup_steps = 200;
constexpr float min_learning_rate = 0.0f;

// ---- Timing a setting ----

// The seed of a kernel's random inputs, so every run times the kernel on the same values.
constexpr std::uint64_t input_seed = 0;
// Runs before the timed ones and not counted, so the first launch's extra cost is left out.
constexpr int warmup_run_count = 3;
// Runs whose times are kept; the setting's time is their mean.
constexpr int timed_run_count = 10;

// ---- The tuning ----

// Settings timed first, before the model has learned anything: the data set's first rows, which are in a random order.
constexpr std::size_t first_round_settings = 576;
// Settings the model picks to time for each shape in each round after the first.
constexpr std::size_t picks_per_shape = 10;
// Settings each round after the first also reads from the data set: its next rows not timed yet.
constexpr std::size_t next_settings_per_round = 90;
// Training steps in each round, each on one batch.
constexpr int train_steps_per_round = 200;
// Training steps between two lines of the training log.
constexpr int print_loss_every = 10;

// ---- The GPU ----

// The fixed peak every timed setting is compared with: the H100 PCIe's bfloat16 tensor-core peak.
constexpr double peak_bf16_tflops = 819.5;
// The FP8 tensor cores run at twice the bfloat16 rate.
constexpr double peak_fp8_tflops = 2.0 * peak_bf16_tflops;

// ---- The JSON files' keys and words, and the knobs' names ----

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
// The other knobs' names, as kernels_config.json and the settings files write them.
constexpr const char* row_groups_knob_name = "row_groups";
constexpr const char* columns_knob_name = "columns";
constexpr const char* stages_knob_name = "stages";
constexpr const char* cluster_knob_name = "cluster";
constexpr const char* producer_registers_knob_name = "producer_registers";
constexpr const char* in_flight_knob_name = "in_flight";
constexpr const char* pingpong_knob_name = "pingpong";
constexpr const char* promotion_steps_knob_name = "promotion_steps";
constexpr const char* block_rows_per_group_knob_name = "block_rows_per_group";
constexpr const char* blocks_knob_name = "blocks";

}  // namespace tuner

#endif  // TUNER_CONFIG_CONFIG_H
