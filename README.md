# ATFormer

ATFormer is a set of 8-bit CUDA kernels for training a transformer on the H100, together with a tuner. Each kernel
has knobs: its tile sizes, its pipeline stages, how many blocks it launches. For every matrix size (m, n, k) it runs
on, the tuner finds the setting of those knobs that runs fastest. It doesn't time every setting. A small model learns
from the settings timed so far and picks which ones are worth timing next.

## What is where

- `cuda/kernels/`: the kernels. `cuda/kernels/prod/` holds the four the tuner builds: `product_8bit` (a linear layer's
  forward and input_grad), `product_gelu_8bit`, `product_gelu_slope_8bit` and `weight_grad_8bit`. Each serves several
  of the model's layers, which `kernels_config.json` lists as kernels of their own.
- `cuda/structures/`: the structures the kernels use, one file each.
- `cuda/common/`: code the kernels share.
- `cuda/tuner/`: the tuner.
  - `build_kernel.cpp`: the program that builds one kernel's tuning program.
  - `tune_kernel.cu`: that tuning program's main file.
  - `cost_model_8bit.cuh`: the model that predicts how fast a setting runs, and its training.
  - `config/`: `config.h` (paths, build flags, training settings), `kernels_config.json` (each kernel's knobs and
    their values) and `dictionary.json` (the token id of each kernel, knob value and category).
  - `kernel_runs/`: one run file for each kernel (`qkv_run.cuh`). It names the kernel and includes the run code of the
    prod kernel it uses (`product_8bit_run.cuh`), which says how to make its inputs and run it once.
  - `structures/`: the tuner's structures, one file each.
  - `helpers/`: code that writes the data set of settings and their tokens, and times a kernel's runs.
  - `lib/`: third-party code (nlohmann/json).
  - `data-set/`: the settings files the helpers write (`qkv.csv`).

## How the tuner works

A knob is either **compiled** or **launched**, as `kernels_config.json` marks it.

- A compiled knob is a template parameter of the kernel, so every combination of compiled values needs its own
  build. `build_kernel` compiles one shared copy file once for each combination, each into its own object file. All
  the builds run in parallel, one per CPU core. A build that fails is kept as data, so the model learns which settings
  cannot be built. The copies that built are linked into one program.
- A launched knob is an argument of the kernel launch. The tuning program reads these values from
  `kernels_config.json` and tries every combination of them. m, n and k are launched knobs too.

The data set lists the settings in a random order. The tuning program first times its first 576 settings. Then it
repeats a round until the model has trained 5000 steps, on a learning rate that warms up and then falls along a
cosine: it trains the model on the settings timed so far, the model picks the settings it predicts will be fastest for
each shape that have not been timed yet, the data set's next 90 untimed settings are added, and those get timed. At
the end, for each shape, it prints the setting the model predicts is fastest beside the fastest setting it actually
timed.

The model is a small transformer whose products run in 8 bits, like the kernels it tunes. A setting is turned into
tokens, one for each knob's value, with no order between them, and a summary token is added after them. The blocks'
attention lets every token see every other one, so the model can learn how the knobs work together, and a score head
turns the summary token's row into the setting's predicted score. Settings are compared only within one shape, so each
training batch takes the same number of timed settings from each of a few shapes, and the loss ranks the scores
within each shape. AdamW trains it, with its moments in 8 bits.

## Building and running

You need Linux, an H100 (the kernels use WGMMA and TMA, which need `sm_90a`), the CUDA toolkit with `nvcc` on the
path, and a C++17 compiler. Run everything from the repository's root.

The data set file (`cuda/tuner/data-set/<kernel>.csv`) must exist before tuning.

1. `built_kernel_name` in `cuda/tuner/config/config.h` names the kernel to build. It is `qkv`. Each of the eight
   trained kernels has a run file: `qkv`, `attention_output`, `mlp_up`, `mlp_down` and their `_input_grad`s.
2. Build the builder and run it:

   ```sh
   g++ -std=c++17 -O2 -pthread cuda/tuner/build_kernel.cpp -o build_kernel
   ./build_kernel
   ```

   It prints how many copies built and how many failed, and where the program is. Everything goes into
   `cuda/tuner/build/<kernel>/`. Each copy has its object file and a log of what nvcc printed, so you can see why a
   copy failed to build.
3. Run the tuning program:

   ```sh
   ./cuda/tuner/build/qkv/qkv
   ```

## License

See `LICENSE`.
