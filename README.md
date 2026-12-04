# nanochat 8-bit products: a learned tuner

This branch (`at-former`, from `main` at bae42df) keeps only nanochat's 15 8-bit (FP8 E4M3) Hopper product
kernels, their tunes, and a small transformer that learns their fastest settings. The rest of the trainer
(the models, the bf16 and fp32 kernels, the kernels' tests, the data scripts, the results) is on `main`.
It is checked out in its own folder, `ATFormer` (a git worktree of the same repository); `main` and the other
branches stay in `nanochat`.

## The goal

Find each kernel's best setting with as few timed settings as possible. The model picks the next settings to time,
so the search does not have to loop through every compiled setting and time each one (1,464 a kernel at 16384x1536;
the H100 PCIe search of 2026-11-30 timed all of them).

| part | what it is |
|---|---|
| the GPU | the H100: the trained kernels run there, so the search, the loss and the test are for the H100 only |
| the kernels | 8 are trained now: qkv, attention_output, mlp_up, mlp_down and their input_grads (`run_search.sh`'s `PRODUCTS` by default); not head, head_input_grad or the 5 weight_grads |
| the loss | measured against the H100's 8-bit (FP8) peak: each setting's label is the log of its share of that peak (the product's time at the peak over its own; the peak twice the bfloat16 tensor-core peak: 1,639 TFLOP/s on the H100 PCIe, 114 SMs), so every line of every kernel and shape has the same fixed target and no default has to be timed around it; while training, the loss is what each round reports |
| the test | one test file, `cuda/tests/test_vs_cublas_8bit.cu`: each of the 8 kernels at the setting its `#define`s hold (the search's winner, pasted in) against cuBLAS in FP8 (`torch._scaled_mm`, the rounding to E4M3 included, with the bias, GELU or GELU's backward) at one shape (16384x1536 by default): its error against the exact product at most 1.5x cuBLAS's (passes or fails), its time and share of the FP8 peak beside cuBLAS's, rounding included and the products alone |

| path | what it holds |
|---|---|
| `target-training-kernels/` | the 15 products as the GPT model uses them (`main`'s `kernels/8bit/prod/`, tuned at its d24 shape): qkv, attention_output, mlp_up, mlp_down, head, each forward, input_grad and weight_grad; with their own `cuda_common.h` (the hardware numbers, `cudaCheck`), `tensor.cuh` and `round_8bit.cuh` (the rounding to E4M3); no tune or test of them here (both on `main`) |
| `cuda/kernels/prod/` | the learned tuner's copy of the 15, what it times at every size and tunes, with its own `cuda_common.h`, `tensor.cuh` and `round_8bit.cuh`: neither it nor `target-training-kernels/` includes anything outside itself |
| `cuda/tests/tune_machine/` | each kernel's collector: times the settings the tuner's search asks for at one shape, a CSV line each with the SM clock's lowest and highest while it was timed (and `--occupancy`: each compiled setting's blocks at once, nothing timed); `check_clock.cu`: whether the SM clock holds by itself under load, can be locked, or neither, and at which clock; `sm_clock.h`: the SM clock through NVML (opened at run time, no link flag), shared by both; `run_search.sh` builds them and the tuner, runs `check_clock`, then one search over the 8 trained kernels |
| `cuda/tests/test_vs_cublas_8bit.cu` | the one test: the 8 trained kernels against cuBLAS FP8 (libtorch), the check and the times |
| `cuda/tuner/` | one tuner for the 15 kernels: `dictionary.json` (shared: the kernel, then every field any kernel's settings vary, their values and ids; the fields each kernel has; the numbers it reads), `space.cuh` (each kernel's settings, sizes, roofline, heuristic numbers), `grid.cuh` (the compiled settings, the collectors' too), `model.cuh` (the cost model: a small 8-bit transformer as `main`'s `model_8bit.cuh`, Muon and 8-bit AdamW), `train_tuner.cu` (the program: `search` over the kernels and a ladder of shapes, the smallest first, `dictionary`), and once searched `model.bin` and a folder a kernel, `<product>/`, with `search_<T>_<W>.csv` a shape (every setting timed there) and `occupancy.csv` (kept in git); all of them only include the kernels in `cuda/kernels/` |
| `cuda/kernels/` | the 8-bit model's kernels, one folder, from `main`: `linear_8bit`, `gelu_8bit`, `attention_8bit` (the E4M3 rounding of query, key and value), `round_8bit`, `wgmma_matmul_8bit`, `muon_8bit`, `adamw_8bit`, with the bfloat16 code they are built on folded into them (`main`'s `linear_bf16` into `linear_8bit`, `gelu_bf16` into `gelu_8bit`) or kept under plain names: `wgmma_matmul` (Muon's Newton–Schulz products), `layer_norm`, `residual`, `grad_norm`; and `cuda_common.h` |
| `cuda/kernels/tuner_8bit.cuh` | the tuner model's own kernels: a setting as a set of tokens (no order, no padding), attention that masks the fields the target kernel does not have (every other token sees every token; query, key and value in E4M3), the summary token, the score, the ranking loss |

## How the tuner works

This covers the parts built for the tuner: its dictionary, its data, the label and the loss, and the order it trains
in. The transformer itself is `cuda/tuner/model.cuh` (3 layers of 128, one head, in 8 bits).

### The flow

```
cuda/kernels/prod/<p>_8bit.cuh        the kernel and its #defines (today's setting)
        │
        ├─► cuda/tuner/grid.cuh        the compiled settings (template parameters), shared by both sides
        │        │
        │        ├─► cuda/tuner/space.cuh                         every setting = compiled x launch choices
        │        │        │
        │        │        ▼
        │        │   train_tuner search ──── a shortlist ────► search_<T>_<W>_next.txt
        │        │        ▲                                          │
        │        ▼        │                                          ▼
        └─► collect_<p>_8bit (one binary a kernel) ── times each ──► search_<T>_<W>.csv  (a line a setting)
                          │                                          │
                          │      read_runs: a TimedRun a line, its label (the share of the FP8 peak)
                          │                                          │
                          │      encode_line: 33 tokens (dictionary.json + 16 numbers)
                          │                                          │
                          └──── model.cuh: a score a setting ◄───────┘  trained a round, then scores the untimed
```

Round after round: the model is trained on every line timed so far, scores every setting not yet timed, the collector
times the best predicted (and a few random ones), and those lines go back into the training data.

### The settings: where the data comes from

| step | what happens |
|---|---|
| the space | `space.cuh` lists every setting of a kernel: each compiled setting of `grid.cuh` (row_groups, tile_columns, stages, cluster, producer_registers, in_flight, pingpong, promotion_steps, staged_rows, staged_row_padding: template parameters, so each one is its own compiled kernel) times its launch choices (block_rows 1, 4, 16, 64; blocks as many as fit at once, twice that, or one a square; for the weight_grads also splits and sum_threads). At 16384x1536: 1,464 settings a kernel, 2,136 for mlp_up (ping-pong) |
| occupancy | at the start, each collector run with `--occupancy`: each compiled setting's blocks at once on this GPU (`occupancy.csv`), nothing timed. The model reads it, and `space.cuh` works out the blocks each launch runs |
| the shortlist | the search writes the settings to time, a line of 14 numbers each, to `search_<T>_<W>_next.txt` |
| the timing | `collect_<p>_8bit <tokens> <width> <csv> <shortlist>` makes the product's tensors at that shape (random values), then for each setting: one launch untimed, then 3 timings of 10 launches back to back; the median of the 3, divided by 10, is its time. The SM clock's lowest and highest during the timings go in the line too |
| the line | one CSV line a setting: the GPU (name, SMs, bfloat16 peak, memory GB/s, L2), the product and its shape (tokens, width, rows, columns, sum), the 14 fields, threads, blocks at once and launched, the milliseconds, the SM clock. Every line of a kernel at a shape is in `cuda/tuner/<p>/search_<T>_<W>.csv` |
| reading it | `read_runs` turns each line into a `TimedRun`: the setting, its time, its roofline, the time at the FP8 peak, its label, and its group (one kernel at one shape on one GPU). A line off the held clock (`--clock-mhz`) is dropped |

### The dictionary: a setting as tokens

`cuda/tuner/dictionary.json` maps each setting field to tokens. `train_tuner dictionary` writes it from `space.cuh`,
and the search stops if it no longer matches.

| part | what it holds |
|---|---|
| `categorical` | 16 fields, in token order: `kernel` (the 15 products, ids 1 to 15), then every field any kernel varies (row_groups, tile_columns, stages, cluster, producer_registers, in_flight, pingpong, promotion_steps, staged_rows, staged_row_padding, block_rows, blocks, splits, sum_threads, threads). Each value has an id from 1 up, e.g. tile_columns `{"64": 1, "128": 2, "256": 3}`; id 0 is a value never seen |
| `kernels` | the fields each kernel has. A field a kernel does not vary (pingpong outside mlp_up; staged_rows, staged_row_padding, splits and sum_threads outside the weight_grads) is masked for it: its id is -1, its token is 0, and no token attends to it |
| `numeric` | the 16 numbers the model reads, below |

Each field has its own rows in one embedding table (`value_table`), so a token says both which field it is and its
value: the tokens need no position and their order means nothing. A setting becomes 33 tokens:

| tokens | from |
|---|---|
| 16 categorical | the value's row of `value_table` (0 when masked) |
| 16 numeric | the number, scaled to mean 0 and spread 1, times that number's learned direction (`numeric_directions`) |
| 1 summary | a learned token; after the 3 layers, its LayerNorm, a linear with GELU, and a dot product give the score |

The 16 numbers (`raw_numbers`): log2 of rows, columns and the sum; SMs; log2 of the bfloat16 peak and the memory
GB/s; L2 MB; log2 of the blocks at once and launched; log2 of the squares (output tiles x splits); waves (squares
over blocks launched, at most 64); the last wave's fill; log2 of the sum's steps; the tiles' shared memory in KB;
log2 of the roofline's milliseconds; and the memory share (1 - the time at the FP8 peak / the roofline: 0 when the
tensor cores bound it). Their mean and spread are taken once, from every setting of every kernel at every shape of
the ladder, so one model reads them all alike.

### The label and the loss

The label is the log of the setting's share of the H100's FP8 peak:

```
time at the peak = 2 x rows x columns x sum / (2 x the bfloat16 peak)        the FP8 peak: twice bfloat16's
label            = ln(time at the peak / measured time)                      0 at the peak; 70% of it: ln 0.7 = -0.36
```

The model's score is trained to be that label, so 100 x e^score is its predicted % of the peak.

The loss is worked out a group at a time (one kernel at one shape), in `tuner_ranking_loss_kernel`:

```
p = softmax(labels / 0.05)       the target: a setting 5% slower weighs 1/e as much as the best
q = softmax(scores / 0.05)       the model's
loss = -Σ p log q  +  0.1 x mean (score - label)²
d loss / d score_i = (q_i - p_i) / 0.05 + 0.1 x 2 (score_i - label_i) / n,   divided by the groups in the step
```

The first part (ListNet) teaches the order within a group: it is what picks the next settings. The second ties every
group to the same scale, the share of the peak, so scores of different kernels and shapes mean the same thing. A
step's loss is the mean over its groups. `--temperature` and `--regression-weight` change 0.05 and 0.1.

### The training sequence

| level | what happens |
|---|---|
| a step | 256 lines from the timed data, split into 1, 2 or 4 groups (`--groups-per-step`, a power of 2, at most the groups timed so far). The first group is always the kernel and shape being searched, the others drawn at random from every group timed so far (every kernel, this shape and the smaller ones). Half of each group's lines come from its best tenth, half from all of it. Forward, the loss, backward, then Muon on the 13 matrices and 8-bit AdamW on the embeddings and 1-D tensors |
| a round | 300 steps (`--round-steps`): the learning rates warm up over the first 5%, then fall on a cosine to 0. It prints the loss over its first and last tenth of steps, the best timed % of the FP8 peak, and the next pick's predicted % |
| a kernel at a shape | round 0: the kernel file's setting and 15 random ones (before the model is first trained), or the file's setting, the model's 11 best and 4 random (8 and 8 for a kernel it has not met). Then rounds of: train, score every untimed setting, time the 12 best (at most 2 launches of one compiled setting) and 4 random. It stops after 3 rounds with nothing 0.1% faster (`--patience`), after 20 rounds (`--rounds`), or when every setting is timed. `model.bin` is saved |
| the ladder | the shapes run smallest first (by the kernels' multiply-adds), each kernel in turn at each shape. One model carries through all of it: from round to round, kernel to kernel and shape to shape, so the small shapes, cheap to time, teach it before the big ones |
| the result | for each kernel at each shape: the fastest timed setting wins if its share of the peak is 1% over the file's setting's (`--margin`), printed as the kernel file's `#define`s; else the file's setting stays. A table of every kernel and shape at the end. Then `cuda/tests/test_vs_cublas_8bit.cu` checks the kernels, with the winners pasted in, against cuBLAS |

A round's log:

```
round 3: 48 timed, the best 71.4% of the FP8 peak (0.2985 ms), new
  training: the loss 0.8123 over the round's first tenth, 0.4410 over its last; the best timed 71.4% of the FP8 peak, the model's next pick predicted 73.0%
    $ ./bin/collect_qkv_8bit 16384 1536 cuda/tuner/qkv/search_16384_1536.csv cuda/tuner/qkv/search_16384_1536_next.txt
```

## The design, and where each part comes from

| choice | ours | from |
|---|---|---|
| the label | log(the product's time at the H100's FP8 peak / the setting's time): the log of its share of the peak (0 at the peak, more is faster), the same fixed target for every kernel and shape; the roofline (the FP8 peak or the memory's, whichever is slower for the product's bytes) stays among the numbers the model reads | Ansor and TenSet scale throughput too |
| the timing | each setting once, alone (no default timed around it: a third of the earlier reference timing's three runs a setting). With the SM clock held (`--clock-mhz`: by the machine itself, or locked through NVML at the highest clock that holds under load, `check_clock`, as root), a line timed off the held clock is dropped; else the times move with the clock under the power limit (an H100 PCIe at 350 W: 1,155 to 1,620 MHz between settings) | the clock's spread, not the settings', was the noise in the raw times |
| the loss | ListNet within a group (one product, size and GPU): softmax(label / 0.05) the target, so a setting 5% slower weighs 1/e as much as the best; plus 0.1 x squared error against the label, so the score is the share of the FP8 peak across every group; each round prints the loss's mean over its first and last tenth of steps, the best timed setting's % of the FP8 peak, and the model's next pick's predicted % (100 x e^score) | Kaufman et al. (TPU tile sizes: ranking within a kernel), TLP, Ansor |
| the input | a setting as a set of tokens: the target kernel (one of 15 ids), one a field of the shared dictionary (the value's own embedding row, so the token says its field) including threads a block, one for each of the 16 numbers (the size, the GPU, the blocks at once and launched, the heuristic, the roofline: times its field's direction), and a summary token read out: 33 tokens; no order, no position, no padding | TLP (the settings as tokens for a transformer); Kaufman et al. and TenSet (hand features beside learned ones) |
| the kernels | one model and one dictionary for the 15: a field a kernel does not have (pingpong outside mlp_up; the staged store, the splits and the sum's threads outside the weight_grads) is masked for it: its token is 0 and no token attends to it, so it adds nothing and learns nothing from that kernel's lines; the kernel token tells the model which kernel it is ranking | TLP and TenSet (one cost model across operators) |
| the heuristic features | squares, waves of squares over the blocks launched, the last wave's fill, steps of the sum, shared memory | nvMatmulHeuristics (wave quantization) |
| every tunable `#define` | a token each: `ROW_GROUPS`, `COLUMNS`, `STAGES`, `CLUSTER`, `PRODUCER_REGISTERS`, `IN_FLIGHT`, `PINGPONG`, `PROMOTION_STEPS`, `STAGED_ROWS`, `STAGED_ROW_PADDING`, `BLOCK_ROWS_PER_GROUP`, `BLOCKS`, `SPLITS`, `SPLITS_SUM_THREADS_PER_BLOCK` (0 where a product has none); the promotion and the staged store timed around 2 x 128 x 4, 2 x 128 x 3 and 1 x 128 x 4 at the file's launch (the tunes' part 4), the sum's block size at every compiled setting; fixed: the guard, `ONE_A_SQUARE`, `STREAM_K`, `MAX_*`, `PRODUCER_WARPGROUPS`, the hardware's sizes, `GELU_*`, the split rule's `SPLIT_COST_STEPS` and `MAX_AUTO_SPLITS` | the kernels |
| the blocks | each launch asks for as many blocks as fit at once, twice that, or one a square (the tunes only the first and last); `pick` writes twice as a number for the GPU it was timed on | the kernels take any count |
| the sampling | each step 256 of the settings timed so far, in groups of one kernel at one shape each (the ranking is within a group): the first group the kernel and shape being searched, the others drawn from every group timed so far (every kernel, this shape and the smaller), 1, 2 or 4 groups (`--groups-per-step`); half of each group from its best tenth; 300 steps a round, the model carried over from round to round, kernel to kernel and shape to shape | the next settings come from the top; a curriculum, small to big |
| the optimizer | Muon (Nesterov 0.95, 5 Newton–Schulz steps, learning rate 0.02, Keller Jordan's step scale; `--muon-match-adamw` for Moonshot's) on the 13 matrices; 8-bit AdamW on the embeddings (decayed) and the 1-D tensors, as `main`'s Muon8bit | Keller Jordan's Muon |
| the use | a ladder of shapes, run the smallest first (by the kernels' multiply-adds, whatever order is given), each kernel in turn at each, one model for all: round 0 the kernel file's setting and 15 random until the model is first trained, after that the file's setting, the model's 11 best and 4 random (8 and 8 for a kernel not yet timed); the input scales from every kernel's settings at every shape; each round the model, trained on what is timed, scores every setting not yet timed, the 12 best (at most 2 launches of one compiled setting) and 4 random are timed; until 3 rounds find nothing 0.1% faster; the fastest timed wins if its share of the peak is 1% (`--margin`) over the file's setting's, printed as the `#define`s; no second timing of the best (the test against cuBLAS checks the winner) | Ansor and BaCO (the cost model trained again on each round's timings), Kaufman et al. (top K then measure) |

## Running it, from the repo's root on an H100

The best setting of each of the 8 kernels at each shape of a ladder, the smallest first (the default, `TUNER_DEFAULT_SHAPES`,
as `<tokens>x<width>`: 512x512, 1024x512, 1024x768, 2048x768, 4096x768, 4096x1024, 8192x1024, 8192x1536, 16384x1536,
16384x2048, 32768x2048, 32768x3072, 32768x4096; at most 32,768 tokens, so the head's {tokens, 32,768} stays under 2^31
values):

    bash cuda/tests/tune_machine/run_search.sh                # SHAPES="4096x1024 16384x1536" for another ladder,
                                                              # TOKENS=... WIDTH=... for one shape, PRODUCTS="qkv ..."
                                                              # for other kernels, CLOCK=off (or a clock in MHz)

Run it as root so `check_clock` can lock the SM clock; it lets the lock go at the end. On its own:

    nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a cuda/tests/tune_machine/check_clock.cu -o bin/check_clock
    ./bin/check_clock            # nothing locked: does the clock hold? can it be changed? the highest that holds; let go
    ./bin/check_clock --keep     # the same, the lock kept;  --lock 1395: that clock;  --reset: let it go

Its last line, `clock_mode=fixed|locked|varies clock_mhz=<MHz>`, gives the search its `--clock-mhz` (fixed or locked).

`./bin/train_tuner search --kernels qkv,mlp_up,... --shapes T1xW1,T2xW2,...` (every kernel by default; or `--tokens T
--width W`): the shapes run the smallest first, each kernel in turn at each, one model carried throughout. For each
kernel at a shape, round 0 times the kernel file's setting with 15 random ones until the model is first trained, after
that with the model's 11 best and 4 random (8 and 8 for a kernel the model has not met); each round after trains the
model on everything timed (every kernel, this shape and the smaller) and prints its loss, scores every setting of this
kernel not yet timed here, and times the 12 best predicted and 4 random with the kernel's collector, each once; it
stops when 3 rounds find nothing faster (or after 20), saves `cuda/tuner/model.bin`, and prints the winner (or the
file's setting) with its share of the FP8 peak as `#define`s for `cuda/kernels/prod/<product>_8bit.cuh`; at the end a
line a kernel and shape. Every timed setting is in `cuda/tuner/<product>/search_<T>_<W>.csv`, one file a shape.

`./bin/train_tuner dictionary` writes `cuda/tuner/dictionary.json` again from `space.cuh`; the search stops if the
dictionary's fields are not `space.cuh`'s.

## The test against cuBLAS

With the winners' `#define`s pasted into `cuda/kernels/prod/`, built with libtorch (as PyTorch installs it):

    TORCH=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")
    ABI=$(python -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
    nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a cuda/tests/test_vs_cublas_8bit.cu -o bin/test_vs_cublas_8bit \
        -D_GLIBCXX_USE_CXX11_ABI=$ABI -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
        -L$TORCH/lib -Xlinker --no-as-needed -ltorch -ltorch_cuda -ltorch_cpu -lc10_cuda -lc10 -Xlinker -rpath=$TORCH/lib
    ./bin/test_vs_cublas_8bit                 # 16384 tokens, width 1536; or ./bin/test_vs_cublas_8bit <tokens> <width>

Each kernel: its error against the exact product beside cuBLAS FP8's (it fails above 1.5x), then its time, TFLOP/s
and share of the FP8 peak beside cuBLAS's, rounding included and the products alone; a table of the 8 at the end,
the log in `cuda/tests/results/<GPU>/`.
