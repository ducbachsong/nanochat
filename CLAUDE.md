# How code is written here

These rules apply to new and rewritten code. The kernels in `cuda/kernels/` still use the earlier style and move over
when they are next rewritten.

## Rules we follow

- **C++ and CUDA host code:** the [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines).
  The rules below are the ones that come up most often here.
- **Comments:** the comments section of the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html#Comments).
- **CUDA kernels:** the [CUTLASS programming guidelines](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/programming_guidelines.html).
- **The tuner's layout:** the parts of [TVM MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html)
  (space, search strategy, cost model, measurer, database), and the file layout of
  [llm.c](https://github.com/karpathy/llm.c): a short program file that includes small, single-purpose headers.

## Layout

- The tuner's goal: given a shape (m, n, k), the model predicts the setting of the other knobs that runs fastest
  for it. Settings are compared only within one shape; the fastest setting over all shapes means nothing.
- `cuda/kernels/`: the kernels. `cuda/common/`: shared code. `cuda/tuner/`: the tuner.
- On this branch the kernels serve the tuner's model: when the model needs a kernel to work differently, change the
  kernel's own code, rather than adding a copy, a wrapper or a workaround beside it.
- A structure a kernel uses lives in `cuda/structures/`, one file each, named for it, not inside the kernel's file:
  the kernels in `cuda/kernels/` and in `cuda/kernels/prod/` alike.
- Kernel code is written once. Uses that differ only in their sizes or their default knobs share one kernel file,
  named for what it works out (`product_8bit`, `weight_grad_8bit`), and structures with the same fields are one
  structure (`Product8bitCopies`). Each use stays an entry of its own in `kernels_build_config.json`, with its own run
  file.
- A kernel file that only one other kernel file includes is folded into that file, in a section of its own, and
  deleted (`wgmma_matmul_8bit.cuh` lives inside `linear_8bit.cuh`).
- Inside `cuda/tuner/`: `structures/` holds the structures (`Error.h` too), `helpers/` the code that serves the rest
  (`generate_dataset.h`, `kernel_run_timing.cuh`), `lib/` third-party code (`json.hpp`, nlohmann/json), `data-set/` the
  data files they write (`qkv.csv`), `models/` the trained models' parameters (`qkv.bin`), and `kernel_runs/` each
  kernel's run file. Data files never sit beside code.
- Facts about the kernels live in data, not in code, and in two files. `cuda/tuner/config/kernels_build_config.json`
  holds only each kernel's knobs and each knob's `run_type` (`compiled` or `launched`).
  `cuda/tuner/config/data_set_config.json` holds each knob's `values`: the builder builds every combination of the
  compiled knobs' values from it, and `generate_dataset.h` writes the data set from it.
  Code reads them from there and never writes the same fact again.
- What is particular to one kernel (its inputs, how to make them, its steps) lives in its own run file,
  `cuda/tuner/kernel_runs/<kernel>_run.cuh`. Every run file gives the same names (`kernel_name`, `KernelInput`,
  `init_kernel_input`, `run_kernel_once`). There is one copy file for every kernel, `kernel_copy.cu`, which the builder
  writes into the build folder; it includes no run file itself. Each build puts the kernel's run file in front of it
  (`nvcc -include`) and builds it once for each combination of the compiled knobs, each into an object file
  (`nvcc -c`) that adds its copy to the run file's table. The tuning program, `cost_model_8bit.cu`, gets the run file
  put in front of it the same way, so it names no kernel itself.
- Kernels that run the same prod kernel the same way share its run code (`product_8bit_run.cuh`); each one's own run
  file only gives its `kernel_name` and includes that code.
- No warmup data set, no rounds and no training set: `generate_dataset.h` writes `data_set_settings` different
  combinations of the knobs' values, picked at random, and each training step times the data set's next rows until
  `batch_settings` of them have run, then trains the model one step on them, on a warmup and cosine learning-rate
  schedule. The steps' number follows Chinchilla's rule: the model's parameters x `tokens_per_parameter`, a setting
  `knob_count + 1` tokens. Every setting is used for one step only. The model picks no settings while it trains: the
  tuning trains the model and logs its losses, and on the validation batch it logs how close to the FP8 peak the setting
  the model ranks first comes, beside the batch's best and median.
- The validation batch is timed once, before the training, at a shape the model never trains on, and the model's loss on
  it is measured every `validation_every` steps and once more at the end. The data set holds only the sizes
  `data_set_config.json` lists, so the tuner picks each of m, n and k at random from outside its list: a multiple of
  `size_multiple` between the list's smallest and largest. A size with one listed value keeps it. No shape is written
  down for validation, and the data set leaves no listed shape out.
- m, n and k have one token id each in `dictionary.json`, whatever their size. The size goes in normalized,
  (log2(size) - `size_log2_mean`) / `size_log2_spread`, times the knob's learned row of `value_weight`, added to its
  table row (`token_embedding.cuh`). Every shape trains the same two rows, so a size never trained on still lands
  between the sizes beside it. A learned row for each size would leave it random.
- Every timing is taken with the GPU's SM clock left free, as the GPU runs in use: the clock moves with power and heat,
  and a setting's time moves a little with it; that noise is accepted. Scores compare with the FP8 peak at the GPU's top
  SM clock. A setting whose warmup run takes longer than `max_run_milliseconds` is skipped, timed no more and not
  trained on.
- A knob is never fixed in code: compiled knobs come from the build (`-DKNOB_...`); launched knobs the built program
  reads from the data set's rows, which `data_set_config.json`'s values made, with no command-line arguments.
- `data_set_config.json` holds each value exactly as the kernel takes it, so no code translates it: `blocks` 2 is two
  blocks, and "as many as the GPU runs at once" is the kernel's own `0`, not a stand-in or a multiplier.
- Building and running are separate jobs in separate files: the builder (`kernel_builder.h`) knows nothing about the
  program that runs a kernel, and that program's path belongs to the run side.
- A lookup that several programs need belongs in the header that owns the data (`read_kernel_build_config(name)` in
  `KernelBuildConfig.h`), not in each program.

## Code

- Put the tuner's code in `namespace tuner`.
- Every header includes everything it uses and compiles on its own (SF.11). No header relies on what was included
  before it.
- Headers that need nvcc (they launch kernels) end in `.cuh`; plain C++ headers end in `.h`.
- A program is cut into phases, each a function named for its phase (`init_kernel_input`, then `run_kernel_once`, which
  runs the kernel once and returns how long it took on the GPU). `run()` calls them in order and prints; each phase
  returns what it made as one struct (`KernelInput`), named for what it is to the next phase.
- The init phase makes only the kernel's plain inputs and the empty buffers it writes into (`output`, the 8-bit
  `copies`): anything that takes GPU memory is made once there, never inside a run the timing counts. Everything that
  is part of the kernel itself, such as rounding to 8 bits (`product_8bit_round`) as well as the product
  (`product_8bit_rounded_at`), runs together in the run phase.
- Order inside a file: the constants, then a list of the functions' declarations, then the main function, then the
  helpers it calls, in the order of the list. In a program, `main` comes before the functions it calls.
- No path, JSON key, JSON value or name written as a literal inside a function body: each is a `constexpr` constant at
  the top of the file (`size_key`, `compiled_text`, `kernel_name`). JSON keys end in `_key` and JSON values in
  `_text`. Format strings for printing stay where they are used.
- A value that could change (a version, a GPU architecture, a level) is a constant of its own, never buried in a
  longer string: `cpp_standard = "c++17"` and `gpu_architecture = "90a"`, and a function builds the flags from them.
  A tool's own spellings are constants too (`define_flag = "-D"`, `real_architecture_prefix = "code=sm_"`); only
  punctuation (a space, a comma, `=`, quotes) is written where the string is built.
- A file path is a parameter with a default (`path = default_kernels_build_config_path`): callers pass a path only to
  use another file.
- Constants are `constexpr`, not `#define` (ES.45, Enum.1). Keep `#define` for include guards and for values a
  kernel file must read as a macro.
- Use `enum class` (Enum.3) with lower-case enumerators (Enum.5).
- One structure per thing the code reads, and plain numbers sit in it directly rather than in a structure of their own.
  No nested classes or enums: a part of a structure is a structure of its own in its own file (`Knob` in `Knob.h`, used
  by `KernelBuildConfig`). Every enum class sits in one file, `structures/Enums.h`. A kind of a structure inherits from
  it (`CompiledKnob : public Knob`), and a structure's name is singular: it holds one thing (`CompiledKnob`, not
  `CompiledKnobs`).
- Every structure lives in `cuda/tuner/structures/`, one file each, named for it: the class and its file have the same
  name, letter for letter (`Product8bitKernelInput` in `Product8bitKernelInput.cuh`, `CompiledKnob` in
  `CompiledKnob.h`). It is a class with private fields ending in `_` and a `get_`/`set_` pair for each field
  (`get_name()`, `set_name(...)`); a table also gets one entry (`get_row(token_id)`, `set_row(...)`), and a list that
  grows one item at a time an `add_`, so it is not copied out and back to add one. Code uses only these, never a field.
  This is chosen over C.131 ("Avoid trivial getters and setters"). Getters and setters get no comment: what the field
  holds is said once, beside the private field. The private fields come first in the class, then the public getters and
  setters.
- Fill a structure field by field with its setters and named variables (`knob.set_values(...)`), not by position in
  braces. No structured bindings (`auto [a, b]`): read each part into a variable with its own name.
- Return several values as a named struct, never `std::tuple` or `std::pair` with unnamed meaning (F.21).
- No `bool` parameter that switches a function between two jobs: write two functions.
- Make variables and member functions `const` when they do not change (Con.1, Con.2).
- A short statement stays on one line: do not break it in two only to stay under a line length.
- A function's parameters are always on one line, however long, in its declaration and its definition alike.
- No call inside another call: not as an argument (`set_command(build_command(...))`), not in a range-for
  (`for (... : knob.get_values())`), not chained with an index. Read each result into a named variable first
  (`const std::string command = build_command(...);`, then `set_command(command);`).
- Keep deciding and printing apart: a function that works something out returns a struct, and a separate function
  prints it.
- Keep functions short; one function does one thing (F.2, F.3).
- Write the way that reads most simply, even when another is shorter or faster: a loop that builds the result one
  step at a time beats a clever counter with carries and flags.
- Each of a model's tensors has GPU memory of its own. No flat list of all the parameters or gradients with views into
  it: AdamW and the gradient norm go over the tensors one at a time (`AdamW8bitState`).
- When code is deleted, everything that only it used goes with it in the same change: helper functions, types,
  `#include`s, parameters that carried its values, and the comments that describe them. Nothing is left unused.

## Errors

- Report errors by throwing `tuner::Error` from `cuda/tuner/structures/Error.h` (E.2).
- Every message lives in `Error.h`'s `error_message` namespace and is general (`cannot_open`, `unknown_value`,
  `not_found`). What is specific to this case (a path, a key, a value) is passed as details after it:
  `Error(error_message::not_found, name, path)` prints `not found: mlp_side, cuda/tuner/kernels_build_config.json`.
- `main` has one `catch (const std::exception&)`, which catches `tuner::Error` and library errors alike, reads the
  message into a variable (`const char* message = error.what();`), makes `const Error tuner_error(message);`, calls
  `tuner_error.print()` and returns `EXIT_FAILURE`.

## Names

- Use the name the field already uses for the idea; search for it when unsure. A tunable parameter is a **knob**
  (AutoTVM); a matrix product's sizes are **m, n, k** (BLAS, CUTLASS); the
  model's token count is **vocab_size**, the numbers in each token's row **embedding_dim**, and the mean of its
  squared errors in training its **loss**.
- A file's name says what it works on as well as its role: `kernel_builder.h`, `kernels_build_config.json`, not a bare
  `builder.h`.
- A name says whether it holds one thing or many: `read_kernel_build_config` returns one kernel,
  `read_kernels_build_config` returns the list.
- Types are `PascalCase` (`KernelBuildConfig`, `CostModel`). Functions and variables are `snake_case`. Private members
  end in `_`.
- Name a value by what it holds, in whole English words: `settings`, `milliseconds`, `kernel_index`. No type labels
  such as `_val`, `_list`, `_map` or `_ptr` (NL.5). A variable that still holds raw JSON ends in `_json`
  (`knob_json`), to tell it from the struct it becomes.
- A name says whose it is and what kind it is, not only what: `knob_values` and `value_index`, not a bare `values` or
  `position`.
- A variable that holds a structure carries the structure's whole name, in snake_case, with what is particular to it
  around it: `train_kernel_settings` and `predicted_kernel_setting` for `KernelSetting`, `best_kernel_run_result` for
  `KernelRunResult`; not `predicted_setting` or `best_result`.
- A name says what the value is to the code that uses it, and stays short: the settings the program times and then
  trains on are `train_kernel_settings`, not `kernel_settings_to_time` or `new_training_kernel_settings`.
- Ask before renaming anything the user has not named.
- No prefix that names who uses the code (`tuner_`, `TUNER_`): a kernel, its file and its constants are named for
  what they do.
- GPU memory that calls share and use only while they run is a **workspace** (cuBLAS, CUTLASS, llm.c), not scratch:
  `CostModelWorkspace`.
- Put the unit in the name when there is one: `peak_milliseconds`, `peak_fp8_tflops`, `l2_megabytes`.
- Booleans read as a question: `is_too_slow`, `has_token`, `failed`.
- A function's name starts with a verb that says what it does: `make_object_file_name`, not `object_name`; a function
  that works out values and stores them is `set_speed`, not `read_speed`.

## Comments

- Write plain, complete English sentences. Say things the way you would explain them to a colleague, not in
  shorthand.
- Say only what stays true: the tuner's code works for any kernel, so its comments do not say "8-bit" or name today's
  kernels unless the code itself is tied to them.
- Each file starts with a short paragraph: what the file is for and what it holds. Files that move tensors add a table
  of each tensor's type and shape.
- Above a function, `///` says what it does in one or two sentences, then lists its parameters:

  ```cpp
  /// Returns the kernel with this name from kernels_build_config.json.
  ///
  ///   name   the kernel's name, such as "qkv"
  ///   path   the kernels_build_config.json to read; default_kernels_build_config_path when not given
  ```

- How a function works goes in `//` comments inside its body, next to the code it explains.
- Explain why, not what: do not repeat in words what the code already says.
- No examples in comments ("such as {1, 2}"); add one only where asked.
- Never write these rules, or anything said in review, into the code as a comment: a comment explains the code, not
  the instruction it follows ("The functions, the main one first; their code follows in the same order" only repeated
  the rule on the order inside a file).
