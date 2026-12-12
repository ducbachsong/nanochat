# ATFormer

ATFormer is a set of 8-bit (FP8 E4M3) CUDA kernels for training a transformer on the NVIDIA H100, together with a
learned tuner for them. Every kernel has knobs (its tile sizes, its pipeline stages, its cluster size, how many blocks
it launches), and the fastest setting of those knobs changes with the size of the matrices it multiplies. Instead of
timing every setting at every size, the tuner times a sample of settings, trains a small transformer on the times, and
uses that model to predict how fast any setting runs, including at sizes it was never timed at.

The cost model is itself trained with the same kind of 8-bit kernels it tunes: its products run on the tensor cores in
FP8, and AdamW keeps its moments in 8 bits.

> **Status.** The kernels for the forward and input_grad products are written, and the tuner is complete for them.
> One kernel, `qkv`, has been built and trained so far: see [Results](#results). The other seven trained kernels have
> their run files and configs and need only a build and a run each.

## Contents

- [Results](#results)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [How the tuner works](#how-the-tuner-works)
  - [The pipeline](#the-pipeline)
  - [Kernels](#kernels)
  - [Knobs](#knobs)
  - [The data set](#the-data-set)
  - [Building every compiled setting](#building-every-compiled-setting)
  - [Timing a setting](#timing-a-setting)
  - [Scores and the FP8 peak](#scores-and-the-fp8-peak)
  - [The cost model](#the-cost-model)
  - [Training](#training)
  - [Validation](#validation)
  - [Saving the model](#saving-the-model)
- [Reading the log](#reading-the-log)
- [Configuration](#configuration)
- [Repository layout](#repository-layout)
- [Adding a kernel](#adding-a-kernel)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [References](#references)
- [License](#license)

## Results

The first run trained the cost model for `qkv`, a linear layer's forward (m = 16,384 rows), on an H100 PCIe (114 SMs,
top SM clock 1,755 MHz), with the SM clock left free. The run was stopped after step 520 of 3,853, when the machine was
turned off; the numbers below are from that part of it.

| Step | Train loss | Validation loss | Model's pick | Batch's best | Batch's median |
| ---: | ---------: | --------------: | -----------: | -----------: | -------------: |
|  100 |     0.0513 |          0.0366 |  27.3 % peak |  28.9 % peak |    13.9 % peak |
|  200 |     0.0250 |          0.0281 |  28.9 % peak |  28.9 % peak |    13.9 % peak |
|  300 |     0.0147 |          0.0247 |  28.9 % peak |  28.9 % peak |    13.9 % peak |
|  400 |          — |          0.0112 |  28.9 % peak |  28.9 % peak |    13.9 % peak |
|  500 |     0.0084 |          0.0259 |  28.9 % peak |  28.9 % peak |    13.9 % peak |

The validation shape is m 16,384, n 4,736, k 832, which the model never trained on. From step 200 on, the setting the
model ranks first among the 256 validation settings is the fastest one of them, about twice as fast as a typical
(median) setting. The best setting there reaches only 28.9 % of the peak because k is short (832): each output tile's
sum is short, so loading tiles and writing the output take a large share of the time.

The loss is the mean squared error of the score ln(TFLOP/s / peak); a loss of 0.01 is a typical error of about 10 % in
the predicted speed. The validation loss moves from check to check because the learning rate is at its peak (1e-3)
over these steps; the cosine brings it down over the rest of the run.

Timing dominates the run: each step times 256 settings, 13 runs each, in about 6 s, while the model's own step takes
about 3 ms. The whole 3,853-step run takes about 6½ hours on one H100 PCIe.

## Requirements

| What | Version used | Why |
| --- | --- | --- |
| NVIDIA H100 (SXM, PCIe or NVL) | H100 PCIe 80 GB | The kernels use WGMMA, TMA and clusters, which need `sm_90a`. |
| Linux | Ubuntu | The builder runs shell commands; the programs run from the repository's root. |
| CUDA toolkit | 12.8 | `nvcc` builds the kernels and the tuning program. |
| A C++17 compiler | g++ | Builds `write_data_set` and `build_kernel`. |
| CPU cores | 28 | The build runs one nvcc per core; fewer cores only make it slower. |
| Disk | about 3 GB free | The 2,560 object files of one kernel's build, and its data set (78 MB). |

There is nothing to install besides these: the one third-party library, nlohmann/json, is in `cuda/tuner/lib/`.

## Quick start

From the repository's root, on a machine with an H100:

```sh
export PATH=/usr/local/cuda/bin:$PATH

# 1. Write the data set: 2,000,000 settings of the kernel's knobs (a few seconds).
g++ -std=c++17 -O2 cuda/tuner/write_data_set.cpp -o write_data_set
./write_data_set

# 2. Build every compiled setting of the kernel and link the tuning program (about 7 minutes on 28 cores).
g++ -std=c++17 -O2 -pthread cuda/tuner/build_kernel.cpp -o build_kernel
./build_kernel

# 3. Time settings and train the cost model (about 6½ hours), in a session that outlasts the connection.
tmux new-session -s qkv "./cuda/tuner/build/qkv/qkv 2>&1 | tee train.log"
```

Reattach to the run with `tmux attach -t qkv`. The model is saved to `cuda/tuner/models/qkv.bin` every 500 steps and
at the end. To tune another kernel, change `built_kernel_name` in `cuda/tuner/config/config.h` and run the three steps
again.

What each step prints:

```text
$ ./write_data_set
data set: cuda/tuner/data-set/qkv.csv

$ ./build_kernel
2560 copies built, 0 failed
program: cuda/tuner/build/qkv/qkv
```

The tuning program's log is described in [Reading the log](#reading-the-log).

## How the tuner works

### The pipeline

```text
 kernels_build_config.json     data_set_config.json        dictionary.json
 (each knob: compiled           (each knob's values)       (a token id for each kernel,
  or launched)                         │                     knob value and status)
        │                              │                            │
        ├──────────────┬───────────────┤                            │
        ▼              ▼               ▼                            │
  build_kernel   (compiled knobs)  write_data_set                   │
  one object file per                2,000,000 random settings      │
  compiled combination               data-set/<kernel>.csv          │
        │                                   │                       │
        ▼                                   ▼                       ▼
  build/<kernel>/<kernel> ──── the tuning program (cost_model_8bit.cu) ─────────────┐
                                 for each step:                                     │
                                   read the next rows, time them until 256 have run │
                                   turn each setting into tokens                    │
                                   one training step of the cost model on them      │
                                 every 100 steps: measure the validation batch      │
                                 every 500 steps: save models/<kernel>.bin ◄────────┘
```

Three programs do the work, each a single source file:

| Program | Source | Runs on | Does |
| --- | --- | --- | --- |
| `write_data_set` | `cuda/tuner/write_data_set.cpp` | CPU | Writes the kernel's data set of settings. |
| `build_kernel` | `cuda/tuner/build_kernel.cpp` | CPU, every core | Builds one copy of the kernel for each combination of its compiled knobs, and links them with the tuning program. |
| `<kernel>` (the tuning program) | `cuda/tuner/cost_model_8bit.cu` | GPU | Times settings, trains the cost model on them, validates and saves it. |

### Kernels

The kernels live in `cuda/kernels/`. The four in `cuda/kernels/prod/` are the products the tuner tunes; the rest are
the cost model's own layers (attention, layer norm, GELU, the loss, AdamW).

| Prod kernel | Computes | Serves |
| --- | --- | --- |
| `product_8bit` | A linear layer's forward, output = input · weightᵀ + bias, and its input_grad, input_grad = output_grad · weight. | `qkv`, `attention_output`, `mlp_down` (forward); `qkv_input_grad`, `attention_output_input_grad`, `mlp_up_input_grad` (input_grad) |
| `product_gelu_8bit` | The forward product with GELU applied to its output. | `mlp_up` |
| `product_gelu_slope_8bit` | The input_grad product times GELU's slope, for a layer whose input came out of a GELU. | `mlp_down_input_grad` |
| `weight_grad_8bit` | A linear layer's weight gradient, a product along the batch's rows. | the `_weight_grad` kernels |

Each product rounds its bfloat16 inputs to FP8 E4M3 with one float scale per row, multiplies on the tensor cores
(WGMMA), with tiles loaded by TMA into shared memory, and adds the sums in float registers. A producer warpgroup only
loads tiles; one or two consumer warpgroups only multiply.

`kernels_build_config.json` lists 15 kernels, one for each layer of the model the kernels train and each direction:

| Kernel | m | n | k | Trained now |
| --- | --- | --- | --- | --- |
| `qkv` | 16,384 | 1,536 – 15,360 | 512 – 5,120 | yes (run above) |
| `attention_output` | 16,384 | 512 – 5,120 | 512 – 5,120 | ready |
| `mlp_up` | 16,384 | 2,048 – 20,480 | 512 – 5,120 | ready |
| `mlp_down` | 16,384 | 512 – 5,120 | 2,048 – 20,480 | ready |
| `qkv_input_grad` | 16,384 | 512 – 5,120 | 1,536 – 15,360 | ready |
| `attention_output_input_grad` | 16,384 | 512 – 5,120 | 512 – 5,120 | ready |
| `mlp_up_input_grad` | 16,384 | 512 – 5,120 | 2,048 – 20,480 | ready |
| `mlp_down_input_grad` | 16,384 | 2,048 – 20,480 | 512 – 5,120 | ready |
| `head`, `head_input_grad` | 16,384 | 512 – 5,120 | 512 – 5,120 | not yet |
| `qkv_weight_grad` and the other four `_weight_grad` kernels | the layer's sizes | | 16,384 | not yet |

m is the number of rows of a batch (16,384 tokens). n and k come from the model's width (512 to 5,120) and its MLP
(4 × the width). The kernels marked "not yet" keep a single value for each knob and are not built.

### Knobs

A knob is either **compiled** or **launched**, as `kernels_build_config.json` marks it:

- A **compiled** knob is a template parameter of the kernel. Every combination of compiled values needs its own build,
  so the builder compiles the kernel once for each.
- A **launched** knob is an argument of the kernel's launch, read from the data set's rows at run time. m, n and k are
  launched knobs too.

The knobs of `qkv` and the values `data_set_config.json` gives them:

| Knob | Type | Values | What it sets |
| --- | --- | --- | --- |
| `m` | launched | 16384 | Rows of the left matrix and the output. |
| `n` | launched | 10 sizes, 1,536 – 15,360 | Columns of the output. |
| `k` | launched | 10 sizes, 512 – 5,120 | Length of each sum. |
| `block_rows_per_group` | launched | 16, 32, 64, 128, 256 | The order the blocks walk the output tiles in: how many rows of tiles a group runs down before it moves to the next columns, which sets how much of the inputs stays in L2. |
| `blocks` | launched | 64, 128, 256, 512, 1024, 2048, 4096 | How many blocks are launched; each walks several output tiles. `0` means as many as the GPU runs at once. |
| `row_groups` | compiled | 1, 2 | Consumer warpgroups in a block, each multiplying its own rows of the output tile. |
| `columns` | compiled | 64, 128 | Columns of the output tile, which is also WGMMA's N. |
| `stages` | compiled | 1, 2, 3, 4 | Sets of tiles in shared memory, so loads run ahead of the products. |
| `cluster` | compiled | 1, 2 | Blocks in a cluster, which load shared tiles once for all of them through TMA multicast. |
| `producer_registers` | compiled | 24, 48, 96, 168 | Registers a thread the producer warpgroup keeps (`setmaxnreg`); the consumers take the rest. |
| `in_flight` | compiled | 0, 1, 2, 3 | Steps of WGMMAs left running while the threads go on to the next step (at most `stages` − 1). |
| `promotion_steps` | compiled | 0, 1, 2, 4, 8 | Steps the tensor cores add up in their own accumulator before the sum moves into float registers; 0 means never. More steps run faster and add less accurately. |

The compiled knobs give 2 × 2 × 4 × 2 × 4 × 4 × 5 = 2,560 builds. With the launched knobs, `qkv` has
2,560 × 5 × 7 × 10 × 10 = 8,960,000 settings in all.

`blocks` starts at 64: settings on 1 to 32 blocks run hundreds of times slower than the rest, are never the fastest,
and took most of the timing in an early run. For the same reason `block_rows_per_group` starts at 16.

### The data set

`write_data_set` writes `cuda/tuner/data-set/<kernel>.csv`: 2,000,000 different settings, each a combination of one
value of every knob, picked at random (seed 4, so the same config always writes the same file). A header row names
the knobs, and each row is one setting:

```text
m,n,k,block_rows_per_group,blocks,row_groups,columns,stages,cluster,producer_registers,in_flight,promotion_steps
16384,4224,1792,16,512,1,128,1,2,168,2,2
16384,3072,5120,128,256,1,128,3,2,48,3,2
```

The rows are in random order, so any run of rows is a fair sample of every knob and every shape. The tuning program
reads them in order, from the top, and each row is used once. The training reads about 1 million of them; the rest
leave room for settings that fail or are skipped.

Each size knob lists 10 sizes, spread evenly in log2 between its smallest and its largest, all multiples of 64, so
`qkv` has 100 shapes.

### Building every compiled setting

`build_kernel` reads the kernel's compiled knobs and their values, and:

1. writes `kernel_copy.cu` into `cuda/tuner/build/<kernel>/`. This one file is the same for every kernel.
2. runs one nvcc for each combination of compiled values, as many at once as the CPU has cores. Each passes the
   kernel's run file in front of the copy file (`-include cuda/tuner/kernel_runs/qkv_run.cuh`) and each compiled knob
   as a macro (`-DKNOB_ROW_GROUPS=2`), and compiles it into its own object file (`-c`), with nvcc's output in a log
   beside it. Each object file adds its copy of the kernel to a table the tuning program looks settings up in.
3. lists the object files that built in `objects.txt` and links them with `cost_model_8bit.cu` into
   `cuda/tuner/build/<kernel>/<kernel>`.

A combination that fails to build is reported and left out of the link. Its log says why.

If only `cost_model_8bit.cu` changes, relink without building the copies again:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a \
  -include cuda/tuner/kernel_runs/qkv_run.cuh cuda/tuner/cost_model_8bit.cu \
  --options-file cuda/tuner/build/qkv/objects.txt -o cuda/tuner/build/qkv/qkv
```

### Timing a setting

The kernel's inputs are made once, before the training, at the largest shape the data set holds (for `qkv`,
16,384 × 5,120 by 15,360 × 5,120). A setting at a smaller shape runs on views of the first values of those tensors,
so a new shape costs nothing. (Making new random inputs for each shape took about a second a setting, and left the GPU
idle.)

A setting then runs:

- **3 warmup runs**, not counted, so the first launch's extra cost is left out. If a warmup run after the first takes
  longer than **20 ms**, the setting is marked `too_slow`, skipped, and not trained on.
- **10 timed runs**, each timed on the GPU with CUDA events. The setting's time is their mean.

A setting whose compiled combination did not build, or whose launch fails, is skipped too. Each step keeps timing the
data set's next rows until 256 settings have run.

The GPU's SM clock is left free, as it is when the kernels run in training. The clock moves a little with power and
heat (1,725 – 1,755 MHz in the first run, at 265 – 305 W), and a setting's time moves with it; this noise is accepted
rather than locking the clock to a speed the kernels never run at.

### Scores and the FP8 peak

A setting's speed is its TFLOP/s, 2 × m × n × k / time. Its **score**, which the model learns to predict, is

```text
score = ln(TFLOP/s / peak)
peak  = SMs × 8,192 FP8 operations per SM per clock × the GPU's top SM clock
```

8,192 is 4 tensor cores × 1,024 FP8 multiply-adds × 2 operations, without sparsity. The SM count and the top clock
are read from the GPU, so the peak is right for any H100: on an H100 PCIe, 114 × 8,192 × 1,755 MHz = 1,639 TFLOP/s.

A score of 0 is the peak, and each 1 below it is e (2.7) times slower: a setting at 28.9 % of the peak scores −1.24.
The logarithm makes the loss treat a 10 % error the same on a fast setting and on a slow one, and comparing with the
peak makes the scores of different shapes comparable.

### The cost model

The model reads a setting as a set of tokens and predicts its score.

**Tokens.** Each knob's value is one token. `dictionary.json` gives each value of each knob its own token id
(`stages` 3 and `cluster` 2 are different tokens), so the model learns what each value does. The sizes m, n and k are
different: each has one token id whatever its size, and the size goes in as a number,

```text
normalized size = (log2(size) − 12) / 2
token row       = embedding_table[size knob's id] + normalized size × value_weight[size knob's id]
```

so a size the model never saw still lands between the sizes beside it. A **summary token**, a learned row, is added
after the knobs' tokens, and the score is read from it. A `qkv` setting is 12 knob tokens + 1 summary token = 13
tokens.

**Blocks.** The tokens go through 3 transformer blocks. Each block is a layer norm, **bidirectional** attention (a
setting's tokens are a set, with no order, so every token sees every other one and there are no positions), a
residual add, a layer norm, an MLP (128 → 512 → GELU → 128) and a residual add. Every product runs in 8 bits on the
tensor cores, and attention's query, key and value are rounded to E4M3 too.

**Score head.** After the last block, the summary token's row goes through a final layer norm, a linear layer and
GELU (128 → 128), and a weighted sum with a bias gives the score.

| Part | Tensors | Parameters |
| --- | --- | ---: |
| Token embedding | `embedding_table` {115, 128}, `value_weight` {115, 128}, `summary_token` {1, 128} | 29,568 |
| Each of 3 blocks | layer norms {128} × 4, `qkv` {384, 128} + bias, attention output {128, 128} + bias, MLP up {512, 128} + bias, MLP down {128, 512} + bias | 198,272 each |
| Score head | final layer norm {128} × 2, readout {128, 128} + bias, score weight {128}, score bias {4} | 16,900 |
| **Total** | 45 tensors | **641,284** |

vocab_size, 115, is counted from `dictionary.json`'s kernels, knob values and run statuses.
The score bias has 4 values, of which only the first is used, because AdamW steps a tensor 4 values at a time.

### Training

There is no fixed training set: each step times the data set's next settings until 256 have run, trains one step on
those 256, and moves on, so every timed setting is used for exactly one step.

The number of steps follows **Chinchilla's rule** (Hoffmann et al., 2022), about 20 training tokens for each of the
model's parameters:

```text
steps = parameters × 20 / (tokens a setting × settings a step)
      = 641,284 × 20 / (13 × 256) = 3,853 steps, 986,368 settings
```

| Setting | Value |
| --- | --- |
| Loss | Mean squared error of the predicted scores |
| Optimizer | AdamW, its first and second moments in FP8 E4M3 (one float scale per warp), float master weights |
| Peak learning rate | 1e-3 |
| Schedule | Linear warmup over 200 steps, then half a cosine down to 0 at the last step |
| β1, β2, ε | 0.9, 0.95, 1e-8 |
| Weight decay | 0.01 |
| Gradient clipping | Global norm 1.0 |
| Batch | 256 settings |
| Initialization | Normal, standard deviation 0.02, seed 2 |

AdamW's step counter starts at 1, as its bias correction needs.

### Validation

Before the training starts, the program picks a **validation shape** the model never trains on: each of m, n and k is
picked at random (seed 5) as a multiple of 64 between its list's smallest and largest value, but not in the list. A
size with one listed value (m for `qkv`) keeps it. It times 256 settings at that shape, from the data set's own rows
with the shape changed, once.

Every 100 steps and at the end, it runs the model on that batch, without training on it, and reports:

- the **validation loss**, the model's mean squared error there;
- **pick**: how close to the peak the setting with the highest predicted score really runs. This is the setting the
  tuner would choose;
- **best**: how close to the peak the batch's fastest setting runs. This is the most any choice could get;
- **median**: how close to the peak the batch's median setting runs: a choice at random.

The closer pick comes to best, the better the model chooses settings at sizes it has not seen.

### Saving the model

The model's parameters are saved to `cuda/tuner/models/<kernel>.bin` every 500 steps and once more at the end. A save
writes `<kernel>.bin.unfinished` first and renames it when it is whole, so a run stopped during a save leaves the last
whole save in place.

The file is a simple binary layout, every number a little-endian 64-bit unsigned integer:

```text
tensor count
for each tensor:
    number of dimensions
    each dimension's size
    bytes a value (2: bfloat16)
    its values, raw
```

The tensors come in this order: `embedding_table`, `value_weight`, `summary_token`; then for each block `ln1_weight`,
`ln1_bias`, `qkv_weight`, `qkv_bias`, `attention_out_weight`, `attention_out_bias`, `ln2_weight`, `ln2_bias`,
`mlp_up_weight`, `mlp_up_bias`, `mlp_down_weight`, `mlp_down_bias`; then `lnf_weight`, `lnf_bias`, `readout_weight`,
`readout_bias`, `score_weight`, `score_bias`. For `qkv` that is 45 tensors in 1,283,784 bytes.

Reading it in Python:

```python
import numpy as np

def read_cost_model(path):
    data = open(path, "rb").read()
    offset = 0
    def number():
        nonlocal offset
        value = int.from_bytes(data[offset:offset + 8], "little")
        offset += 8
        return value
    tensors = []
    for _ in range(number()):
        shape = [number() for _ in range(number())]
        value_bytes = number()
        count = int(np.prod(shape))
        raw = np.frombuffer(data, dtype=np.uint16, count=count, offset=offset)
        offset += count * value_bytes
        # bfloat16 is the top half of a float32
        tensors.append((raw.astype(np.uint32) << 16).view(np.float32).reshape(shape))
    return tensors
```

## Reading the log

The program first prints its setup:

```text
kernel   qkv | data set cuda/tuner/data-set/qkv.csv | 12 knobs
model    3 blocks | embedding_dim 128 | vocab_size 115 | 641284 parameters
training 3853 steps x 256 settings = 986368 settings | 20 tokens a parameter | 13 tokens a setting
lr       peak 1.00e-03 | min 0.00e+00 | 200 warmup steps, then a cosine to step 3853
adamw    beta1 0.900 | beta2 0.950 | eps 1e-08 | weight decay 0.010 | gradient norm clipped at 1.00
timing   3 warmup runs, then 10 timed runs a setting | a step's loss printed every 10 steps
gpu      SM clock free | FP8 peak 1639.0 TFLOP/s at the top SM clock
init     model seed 2 | validation seed 5 | init std 0.020 | sizes as (log2 - 12.0) / 2.0
```

Then three kinds of lines:

```text
step    500 | loss 0.0084 | norm 0.1665 | lr 9.83e-04 | 3.03 ms | 84427 settings/s
val      step    500 | val loss 0.0259 | peak: pick 28.9% best 28.9% median 13.9% | shape m 16384 n 4736 k 832
saved    cuda/tuner/models/qkv.bin after step 500
```

| Line | Printed | Field | Meaning |
| --- | --- | --- | --- |
| `step` | every 10 steps | `loss` | The batch's loss before the step. |
| | | `norm` | The norm of all the gradients together, before clipping. Above 1.0 it was clipped. |
| | | `lr` | The learning rate the step used. |
| | | `ms`, `settings/s` | How long the model's own step took, and the settings a second that makes. Timing the batch's settings, most of each step, is not counted. |
| `val` | every 100 steps and at the end | `val loss` | The loss on the validation batch. |
| | | `pick`, `best`, `median` | The percent of the FP8 peak reached by the model's pick, the batch's fastest and its median setting (see [Validation](#validation)). |
| | | `shape` | The validation shape. |
| `saved` | every 500 steps and at the end | | The model was saved to this file. |

What a healthy run looks like: the loss falls from about 3 to below 0.1 within the first 60 steps, as the model learns
the scores' overall level; the norm, often above 1 at first, settles below 1; and pick reaches best and stays there.

## Configuration

Every setting lives in one of four files in `cuda/tuner/config/`:

| File | Holds |
| --- | --- |
| `config.h` | Every constant the programs use: paths, the kernel to build, nvcc's flags, the data set's size, the model's size, the training's settings, the timing. |
| `kernels_build_config.json` | Each kernel's knobs, and whether each is `compiled` or `launched`. |
| `data_set_config.json` | Each knob's values, for each kernel. The builder builds every combination of the compiled ones, and the data set is drawn from all of them. |
| `dictionary.json` | The token id of each kernel, each knob value, each size knob and each run status. |

The constants of `config.h` most often changed:

| Constant | Value | What it sets |
| --- | --- | --- |
| `built_kernel_name` | `"qkv"` | The kernel `write_data_set` and `build_kernel` work on. |
| `data_set_settings` | 2,000,000 | Settings in the data set. |
| `data_set_seed` | 4 | The data set's random order. |
| `embedding_dim` | 128 | Numbers in each token's row; a whole number of 128-wide attention heads. |
| `block_count` | 3 | Transformer blocks. |
| `batch_settings` | 256 | Settings a training step; a multiple of 16. |
| `tokens_per_parameter` | 20 | Chinchilla's rule, which sets the number of steps. |
| `adamw_learning_rate` | 1e-3 | The peak learning rate. |
| `warmup_steps` | 200 | Steps of linear warmup. |
| `min_learning_rate` | 0 | The learning rate at the last step. |
| `warmup_run_count`, `timed_run_count` | 3, 10 | Runs of each setting. |
| `max_run_milliseconds` | 20 | A setting slower than this is skipped. |
| `validation_every` | 100 | Steps between validation measures. |
| `save_model_every` | 500 | Steps between saves. |
| `print_loss_every` | 10 | Steps between `step` lines. |
| `validation_seed`, `cost_model_seed` | 5, 2 | The validation shape and the model's first parameters. |

Changing a knob's values in `data_set_config.json` needs a new data set, and a new build if the knob is compiled. A
new value also needs a token id in `dictionary.json`, and vocab_size follows from that file.

## Repository layout

```text
cuda/
├── common/                        code the kernels share
│   ├── tensor.cuh                 a GPU tensor: shape, dtype, views, copies to and from the CPU
│   └── tensor_buffer.cuh
├── kernels/                       the cost model's layers, each in 8 bits where it multiplies
│   ├── prod/                      the products the tuner tunes
│   │   ├── product_8bit.cuh
│   │   ├── product_gelu_8bit.cuh
│   │   ├── product_gelu_slope_8bit.cuh
│   │   └── weight_grad_8bit.cuh
│   ├── token_embedding.cuh        tokens from token ids and sizes
│   ├── bidirectional_attention_8bit.cuh
│   ├── layer_norm.cuh, gelu_8bit.cuh, residual.cuh, round_8bit.cuh
│   ├── summary_token.cuh, score_head.cuh, mse_loss.cuh
│   └── adamw_8bit.cuh, grad_norm.cuh
├── structures/                    the structures the kernels use, one file each
└── tuner/
    ├── write_data_set.cpp         program: writes a kernel's data set
    ├── build_kernel.cpp           program: builds a kernel's tuning program
    ├── cost_model_8bit.cu         program: times settings, trains, validates and saves the cost model
    ├── config/                    config.h and the three JSON files
    ├── kernel_runs/               one run file for each kernel, and the run code they share
    ├── structures/                the tuner's structures, one file each
    ├── helpers/
    │   ├── generate_dataset.h     picks and writes the data set's settings
    │   ├── kernel_run_timing.cuh  times one launch, and a setting as the mean of its runs
    │   └── shape_view.cuh         views of the largest inputs at a smaller shape
    ├── lib/json.hpp               nlohmann/json
    ├── data-set/                  written: <kernel>.csv
    ├── build/                     written: <kernel>/ with its object files, logs and program
    └── models/                    written: <kernel>.bin
```

## Adding a kernel

1. **The kernel.** Write it in `cuda/kernels/prod/`, with each compiled knob as a template parameter and each launched
   knob as an argument. If an existing prod kernel already does the work at other sizes, reuse it.
2. **Its run code.** If it runs differently from every existing kernel, add `cuda/tuner/kernel_runs/<prod>_run.cuh`
   and its input structure in `cuda/tuner/structures/`. It gives `KernelInput`, `init_kernel_input` (makes the inputs
   once, at the largest shape), `run_kernel_once` (runs one setting once and returns its milliseconds) and the
   `KERNEL_COMPILED_KNOBS` list. See `product_8bit_run.cuh`.
3. **Its run file.** Add `cuda/tuner/kernel_runs/<kernel>_run.cuh`, which includes the run code and names the kernel:
   `constexpr const char* kernel_name = "<kernel>";`. See `qkv_run.cuh`.
4. **Its configs.** Add the kernel and its knobs to `kernels_build_config.json`, their values to
   `data_set_config.json`, and a token id for the kernel and for each new knob value to `dictionary.json`.
5. **Build and run.** Set `built_kernel_name` in `config.h` and follow [Quick start](#quick-start).

## Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `./build_kernel` reports every copy failed | `nvcc` is not on the path. Run `export PATH=/usr/local/cuda/bin:$PATH` and build again. A copy's log in `cuda/tuner/build/<kernel>/` says why it failed. |
| `key '16' not found` (or another value) | A knob value in `data_set_config.json` has no token id in `dictionary.json`. Add one. |
| `cannot open the file: cuda/tuner/data-set/<kernel>.csv` | The data set was not written, or the programs ran from another folder. Run `./write_data_set` from the repository's root. |
| Each step takes far longer than 6 s | Too many slow settings: check that `blocks` and `block_rows_per_group` start at 64 and 16, and that `max_run_milliseconds` is set. |
| The loss jumps from check to check | Expected while the learning rate is at its peak; watch the trend across several checks. |
| The run stops before the last step | The data set ran out of rows that ran; write it with a larger `data_set_settings`. |

## Limitations

- Only `qkv` has been trained, and only for 520 of its 3,853 steps. The other trained kernels are ready but not run.
- The validation batch is one shape. A model can pick the best setting there and still miss at other shapes; more
  validation shapes would give a fairer measure.
- m is fixed at 16,384 for every kernel but the weight gradients, so the model learns only n and k.
- Times are taken with the SM clock free. The noise is small but real, and the peak assumes the top clock, which the
  GPU does not always hold under load.
- The tuner trains the model and reports its picks on the validation batch; it does not yet write out the best
  setting for each shape for the kernels to use.
- The `head` and `_weight_grad` kernels keep one value for each knob and are not tuned.
- Settings over 20 ms are skipped, so the model has never seen them; it may predict them too fast.

## References

- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla),
  2022: the number of training tokens for a model's size.
- Chen et al., [Learning to Optimize Tensor Programs](https://arxiv.org/abs/1805.08166) (AutoTVM), 2018: a learned
  cost model of a kernel's knobs.
- Shao et al., [Tensor Program Optimization with Probabilistic Programs](https://arxiv.org/abs/2205.13603)
  (MetaSchedule), 2022: the tuner's parts, a search space, a cost model and a measurer.
- Bai et al., ATFormer: A Learned Performance Model with Transfer Learning Across Devices for Deep Learning Tensor
  Programs, EMNLP 2023: a transformer as a kernel's cost model.
- NVIDIA, [CUTLASS](https://github.com/NVIDIA/cutlass): Hopper GEMMs with WGMMA, TMA and warp-specialized pipelines.
- Karpathy, [llm.c](https://github.com/karpathy/llm.c): the file layout, a short program over small headers.
- NVIDIA, NVIDIA H100 Tensor Core GPU Architecture (white paper), 2022: the FP8 tensor cores, WGMMA and TMA.

## License

See `LICENSE`.
