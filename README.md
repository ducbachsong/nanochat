# ATFormer

ATFormer is a set of 8-bit CUDA kernels for training a transformer on the H100, together with a tuner. Each kernel has
knobs: its tile sizes, its pipeline stages, how many blocks it launches. For every matrix size (m, n, k) it runs on,
the tuner times settings of those knobs, and a small model learns from them to predict how fast any setting runs,
including at sizes it was never timed at, so the fastest setting for a size can be picked without timing them all.

## What is where

- `cuda/kernels/`: the kernels. `cuda/kernels/prod/` holds the four the tuner builds: `product_8bit` (a linear layer's
  forward and input_grad), `product_gelu_8bit`, `product_gelu_slope_8bit` and `weight_grad_8bit`. Each serves several
  of the model's layers, which `kernels_build_config.json` lists as kernels of their own.
- `cuda/structures/`: the structures the kernels use, one file each.
- `cuda/common/`: code the kernels share.
- `cuda/tuner/`: the tuner.
  - `write_data_set.cpp`: the program that writes one kernel's data set of settings.
  - `build_kernel.cpp`: the program that builds one kernel's tuning program.
  - `cost_model_8bit.cu`: that tuning program: it times the settings, and holds the model that predicts how fast a
    setting runs, with its training, its validation and its saves.
  - `config/`: `config.h` (paths, build flags, training settings), `kernels_build_config.json` (each kernel's knobs
    and whether each is compiled or launched), `data_set_config.json` (each knob's values) and `dictionary.json` (the
    token id of each kernel, knob value and category).
  - `kernel_runs/`: one run file for each kernel (`qkv_run.cuh`). It names the kernel and includes the run code of the
    prod kernel it uses (`product_8bit_run.cuh`), which says how to make its inputs and run it once.
  - `structures/`: the tuner's structures, one file each.
  - `helpers/`: the code that serves the rest: writing the data set (`generate_dataset.h`), timing a kernel's runs
    (`kernel_run_timing.cuh`) and viewing its inputs at a smaller shape (`shape_view.cuh`).
  - `lib/`: third-party code (nlohmann/json).
  - `data-set/`: the settings files `write_data_set` writes (`qkv.csv`).
  - `models/`: the trained models' parameters the tuning program saves (`qkv.bin`).

## How the tuner works

### Knobs and the data set

A knob is either **compiled** or **launched**, as `kernels_build_config.json` marks it.

- A compiled knob is a template parameter of the kernel, so every combination of compiled values needs its own build.
  `build_kernel` compiles one shared copy file once for each combination, each into its own object file. All the
  builds run in parallel, one per CPU core. The copies that built are linked into one program.
- A launched knob is an argument of the kernel launch: `blocks`, `block_rows_per_group`, and the sizes m, n and k. The
  tuning program reads them from the data set's rows.

The data set holds 2 million different combinations of all the knobs' values from `data_set_config.json`, picked at
random, so reading it row by row gives a fair sample of every knob. Each size knob lists 10 sizes, spread evenly in
log2 from its smallest to its largest.

### Timing

The kernel's inputs are made once, at the largest shape the data set holds, and each run reads only the part its own
shape needs, so a new shape costs nothing. A setting runs 3 times as warmup and 10 times timed, and its time is the
mean of the timed runs. A setting whose warmup run takes longer than 20 ms is skipped: such settings are never the
fastest, and timing them would take most of the training's time. The GPU's SM clock is left free, as it runs in use,
and the small noise that brings is accepted.

A setting's score is ln(TFLOP/s / peak), where the peak is the tensor cores' FP8 peak at the GPU's top SM clock: the
SM count, read from the GPU, x 8,192 operations a clock x the clock. On an H100 PCIe that is 1,639 TFLOP/s. A score of
0 is the peak, and each 1 below it is e times slower.

### The model and its training

The model is a small transformer whose products run in 8 bits, like the kernels it tunes. A setting is turned into
tokens, one for each knob, with no order between them, and a summary token is added after them. m, n and k have one
token each, and the size goes in as a number, so a size the model never saw still lands between the ones beside it.
The blocks' attention lets every token see every other one, so the model can learn how the knobs work together, and a
score head turns the summary token's row into the setting's predicted score. The loss is the mean squared error of the
scores. AdamW trains it, with its moments in 8 bits.

The training runs as many steps as Chinchilla's rule gives for the model's size: 20 tokens for each parameter, each
setting 13 tokens, 256 settings a step, which is 3,853 steps for today's model of 641,284 parameters. The learning
rate warms up over 200 steps and then falls along a cosine. Before each step the program times the data set's next
settings until 256 of them have run, and the step trains on those 256, so every setting is used once.

Before the training, the program picks a validation shape whose sizes are not in `data_set_config.json`'s lists, so
the model never trains on it, and times a batch of 256 settings there. Every 100 steps and at the end, it measures the
model on that batch: its loss, and how close to the peak the setting the model ranks first comes, beside the batch's
best and median settings. It saves the model every 500 steps and at the end.

## Building and running

You need Linux, an H100 (the kernels use WGMMA and TMA, which need `sm_90a`), the CUDA toolkit with `nvcc` on the path
(`export PATH=/usr/local/cuda/bin:$PATH`), and a C++17 compiler. Run everything from the repository's root.

1. `built_kernel_name` in `cuda/tuner/config/config.h` names the kernel to build. It is `qkv`. Each of the eight
   trained kernels has a run file: `qkv`, `attention_output`, `mlp_up`, `mlp_down` and their `_input_grad`s.
2. Write the kernel's data set, `cuda/tuner/data-set/<kernel>.csv`, which the tuning program reads. It takes seconds,
   and the same config always gives the same file:

   ```sh
   g++ -std=c++17 -O2 cuda/tuner/write_data_set.cpp -o write_data_set
   ./write_data_set
   ```

3. Build the builder and run it. For `qkv` it builds 2,560 copies, which takes about 7 minutes on 28 cores:

   ```sh
   g++ -std=c++17 -O2 -pthread cuda/tuner/build_kernel.cpp -o build_kernel
   ./build_kernel
   ```

   It prints how many copies built and how many failed, and where the program is. Everything goes into
   `cuda/tuner/build/<kernel>/`. Each copy has its object file and a log of what nvcc printed, so you can see why a
   copy failed to build.
4. Run the tuning program. For `qkv` on an H100 PCIe the training takes about 6½ hours, so run it where it can outlast
   your connection, such as a `tmux` session, and keep its log:

   ```sh
   ./cuda/tuner/build/qkv/qkv 2>&1 | tee train.log
   ```

## Reading the log

The program first prints its setup: the kernel and data set, the model's size, the training's steps, the learning
rate, AdamW, the timing and the GPU's peak. Then it prints three kinds of lines:

```text
step    500 | loss 0.0084 | norm 0.1665 | lr 9.83e-04 | 3.03 ms | 84427 settings/s
val      step    500 | val loss 0.0259 | peak: pick 28.9% best 28.9% median 13.9% | shape m 16384 n 4736 k 832
saved    cuda/tuner/models/qkv.bin after step 500
```

- `step`, every 10 steps: the batch's loss before the step, the gradients' norm before clipping, the learning rate,
  and how long the model's own step took. The time leaves out the timing of the batch's settings, which is most of
  each step.
- `val`, every 100 steps: the loss on the validation batch, at a shape the model never trained on, and the percent of
  the peak reached by the setting the model ranks first (`pick`), by the batch's fastest setting (`best`) and by its
  median setting. The closer `pick` comes to `best`, the better the model picks.
- `saved`: the model was saved. The file holds the tensor count, then for each tensor, in the order the model lists
  them, its number of dimensions, each dimension's size and its bytes for each value, all as 64-bit numbers, then its
  values.

## License

See `LICENSE`.
