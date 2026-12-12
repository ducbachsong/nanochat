# ATFormer

ATFormer is a set of 8-bit CUDA kernels for training a transformer on the H100, together with a tuner. Each kernel
has knobs: its tile sizes, its pipeline stages, how many blocks it launches. For every matrix size (m, n, k) it runs
on, the tuner times settings of those knobs, and a small model learns from them to predict how fast any setting runs,
including at sizes it was never timed at.

## What is where

- `cuda/kernels/`: the kernels. `cuda/kernels/prod/` holds the four the tuner builds: `product_8bit` (a linear layer's
  forward and input_grad), `product_gelu_8bit`, `product_gelu_slope_8bit` and `weight_grad_8bit`. Each serves several
  of the model's layers, which `kernels_build_config.json` lists as kernels of their own.
- `cuda/structures/`: the structures the kernels use, one file each.
- `cuda/common/`: code the kernels share.
- `cuda/tuner/`: the tuner.
  - `build_kernel.cpp`: the program that builds one kernel's tuning program.
  - `cost_model_8bit.cu`: that tuning program: it times the settings, and holds the model that predicts how fast a
    setting runs, with its training.
  - `config/`: `config.h` (paths, build flags, training settings), `kernels_build_config.json` (each kernel's knobs
    and whether each is compiled or launched), `data_set_config.json` (each knob's values) and `dictionary.json` (the
    token id of each kernel, knob value and category).
  - `kernel_runs/`: one run file for each kernel (`qkv_run.cuh`). It names the kernel and includes the run code of the
    prod kernel it uses (`product_8bit_run.cuh`), which says how to make its inputs and run it once.
  - `structures/`: the tuner's structures, one file each.
  - `helpers/`: code that writes the data set of settings and their tokens, and times a kernel's runs.
  - `lib/`: third-party code (nlohmann/json).
  - `data-set/`: the settings files the helpers write (`qkv.csv`).

## How the tuner works

A knob is either **compiled** or **launched**, as `kernels_build_config.json` marks it.

- A compiled knob is a template parameter of the kernel, so every combination of compiled values needs its own
  build. `build_kernel` compiles one shared copy file once for each combination, each into its own object file. All
  the builds run in parallel, one per CPU core. A build that fails is kept as data, so the model learns which settings
  cannot be built. The copies that built are linked into one program.
- A launched knob is an argument of the kernel launch. The data set holds 2 million different combinations of all
  the knobs' values from `data_set_config.json`, picked at random, and the tuning program reads them from its rows.
  m, n and k are launched knobs too.

The data set lists the settings in a random order. The tuning program trains the model as many steps as Chinchilla's
rule gives for its size: 20 tokens for each parameter, each setting 13 tokens, 256 settings a step, which is 3,853
steps for today's model. The learning rate warms up and then falls along a cosine. Before each step it times the data
set's next settings until 256 of them have run, and the step trains on those 256, so every setting is used once.
Before the training, it picks a validation shape whose sizes are not in `data_set_config.json`'s lists, so the model
never trains on it, and times a batch of settings there; it prints the model's loss on them every 100 steps and at the
end. It saves the model to `cuda/tuner/models/<kernel>.bin` every 500 steps and at the end.

The model is a small transformer whose products run in 8 bits, like the kernels it tunes. A setting is turned into
tokens, one for each knob, with no order between them, and a summary token is added after them. m, n and k have one
token each, and the size goes in as a number, so a size the model never saw still lands between the ones beside it.
The blocks' attention lets every token see every other one, so the model can learn how the knobs work together, and a
score head turns the summary token's row into the setting's predicted score. Each training batch takes 256 timed
settings at random, whatever their shape, and the loss is the mean squared error of their scores. AdamW trains it,
with its moments in 8 bits.

## Building and running

You need Linux, an H100 (the kernels use WGMMA and TMA, which need `sm_90a`), the CUDA toolkit with `nvcc` on the
path, and a C++17 compiler. Run everything from the repository's root.

1. `built_kernel_name` in `cuda/tuner/config/config.h` names the kernel to build. It is `qkv`. Each of the eight
   trained kernels has a run file: `qkv`, `attention_output`, `mlp_up`, `mlp_down` and their `_input_grad`s.
2. Write the kernel's data set, `cuda/tuner/data-set/<kernel>.csv`, which the tuning program reads:

   ```sh
   g++ -std=c++17 -O2 cuda/tuner/write_data_set.cpp -o write_data_set
   ./write_data_set
   ```

3. Build the builder and run it:

   ```sh
   g++ -std=c++17 -O2 -pthread cuda/tuner/build_kernel.cpp -o build_kernel
   ./build_kernel
   ```

   It prints how many copies built and how many failed, and where the program is. Everything goes into
   `cuda/tuner/build/<kernel>/`. Each copy has its object file and a log of what nvcc printed, so you can see why a
   copy failed to build.
4. Run the tuning program. It times with the GPU's SM clock left free, and compares each setting with the FP8 peak
   at the GPU's top SM clock:

   ```sh
   ./cuda/tuner/build/qkv/qkv
   ```

## License

See `LICENSE`.
