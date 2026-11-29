# nanochat 8-bit products: a learned tuner

This branch (`learned-tuning-8bit`, from `main` at bae42df) keeps only nanochat's 15 8-bit (FP8 E4M3) Hopper product
kernels, their tunes, and a small transformer that learns their fastest settings. The rest of the trainer
(the models, the bf16 and fp32 kernels, the kernels' tests, the data scripts, the results) is on `main`.

| path | what it holds |
|---|---|
| `machine/` | the 15 products as the GPT model uses them (`main`'s `kernels/8bit/prod/`, tuned at its d24 shape): qkv, attention_output, mlp_up, mlp_down, head, each forward, input_grad and weight_grad; with their own `cuda_common.h` (the hardware numbers, `cudaCheck`), `tensor.cuh` and `round_8bit.cuh` (the rounding to E4M3); no tune or test of them here (both on `main`) |
| `cuda/kernels/prod/` | the learned tuner's copy of the 15, what it times at every size and tunes, with its own `cuda_common.h`, `tensor.cuh` and `round_8bit.cuh`: neither it nor `machine/` includes anything outside itself |
| `cuda/tests/tune/` | each product's tune, on the tuner's kernels (`cuda/kernels/prod/`): the sweep that sets its `#define`s at one size, beside PyTorch's FP8 (built with libtorch) |
| `cuda/tests/tune_machine/` | each kernel's collector: times the settings its tuner's search asks for at one shape, a CSV line each (and `--occupancy`: each compiled setting's blocks at once, nothing timed); `run_search.sh` builds them and the 15 tuner programs and runs every search |
| `cuda/tuners/<product>/` | each kernel's own tuner, its own whole code, nothing shared with another's: `dictionary.json` (the fields its settings vary, their values and ids, the numbers it reads), `space_<product>.cuh` (its settings, sizes, roofline, heuristic numbers), `model_<product>.cuh` (its cost model: a small 8-bit transformer as `main`'s `model_8bit.cuh`, Muon and 8-bit AdamW), `train_<product>.cu` (its program: `search` for one shape, `dictionary`), and once searched `model.bin`, `search_<T>_<W>.csv` (every setting it timed) and `occupancy.csv` (kept in git); all of them only include the kernels in `cuda/kernels/` |
| `cuda/kernels/` | the 8-bit model's kernels, one folder, from `main`: `linear_8bit`, `gelu_8bit`, `attention_8bit` (the E4M3 rounding of query, key and value), `round_8bit`, `wgmma_matmul_8bit`, `muon_8bit`, `adamw_8bit`, with the bfloat16 code they are built on folded into them (`main`'s `linear_bf16` into `linear_8bit`, `gelu_bf16` into `gelu_8bit`) or kept under plain names: `wgmma_matmul` (Muon's Newton–Schulz products), `layer_norm`, `residual`, `grad_norm`; and `cuda_common.h` |
| `cuda/kernels/tuner_8bit.cuh` | the tuner model's own kernels: a setting as a set of tokens (no order, no padding), attention without a mask (every token sees every token; query, key and value in E4M3), the summary token, the score, the ranking loss |

## The design, and where each part comes from

| choice | ours | from |
|---|---|---|
| the label | log(roofline time / measured time): the share of the hardware's limit reached; the roofline is the FP8 peak (twice bfloat16's) or the memory's peak, whichever is slower for the product's bytes | the peak as the scale; Ansor and TenSet scale throughput too |
| the loss | ListNet within a group (one product, size and GPU): softmax(label / 0.05) the target, so a setting 5% slower weighs 1/e as much as the best; plus 0.1 x squared error, so the score stays a share of the roofline | Kaufman et al. (TPU tile sizes: ranking within a kernel), TLP, Ansor |
| the input | a setting as a set of tokens: one a field its kernel's dictionary lists (the value's own embedding row, so the token says its field) including threads a block, one for each of the 16 numbers (the size, the GPU, the blocks at once and launched, the heuristic, the roofline: times its field's direction), and a summary token read out; no order, no position, no padding, and attention without a mask: every token sees every token, as the whole setting is one input | TLP (the settings as tokens for a transformer); Kaufman et al. and TenSet (hand features beside learned ones) |
| the heuristic features | squares, waves of squares over the blocks launched, the last wave's fill, steps of the sum, shared memory | nvMatmulHeuristics (wave quantization) |
| every tunable `#define` | a token each: `ROW_GROUPS`, `COLUMNS`, `STAGES`, `CLUSTER`, `PRODUCER_REGISTERS`, `IN_FLIGHT`, `PINGPONG`, `PROMOTION_STEPS`, `STAGED_ROWS`, `STAGED_ROW_PADDING`, `BLOCK_ROWS_PER_GROUP`, `BLOCKS`, `SPLITS`, `SPLITS_SUM_THREADS_PER_BLOCK` (0 where a product has none); the promotion and the staged store timed around 2 x 128 x 4, 2 x 128 x 3 and 1 x 128 x 4 at the file's launch (the tunes' part 4), the sum's block size at every compiled setting; fixed: the guard, `ONE_A_SQUARE`, `STREAM_K`, `MAX_*`, `PRODUCER_WARPGROUPS`, the hardware's sizes, `GELU_*`, the split rule's `SPLIT_COST_STEPS` and `MAX_AUTO_SPLITS` | the kernels |
| the blocks | each launch asks for as many blocks as fit at once, twice that, or one a square (the tunes only the first and last); `pick` writes twice as a number for the GPU it was timed on | the kernels take any count |
| the sampling | each step 256 of the settings timed so far at the shape, half from their best tenth; 300 steps a round, the model carried over from round to round | the next settings come from the top |
| the optimizer | Muon (Nesterov 0.95, 5 Newton–Schulz steps, learning rate 0.02, Keller Jordan's step scale; `--muon-match-adamw` for Moonshot's) on the 13 matrices; 8-bit AdamW on the embeddings (decayed) and the 1-D tensors, as `main`'s Muon8bit | Keller Jordan's Muon |
| the use | one shape: round 0 the kernel file's setting and 15 random; each round the model, trained on what is timed, scores every setting not yet timed, the 12 best (at most 2 launches of one compiled setting) and 4 random are timed; until 3 rounds find nothing faster; the fastest timed written as the `#define`s | Ansor and BaCO (the cost model trained again on each round's timings), Kaufman et al. (top K then measure) |

## Running it, from the repo's root on an H100 or H200

The best setting of every kernel for one shape (the default: 16,384 tokens, width 1,536):

    bash cuda/tests/tune_machine/run_search.sh                # TOKENS=... WIDTH=... for another shape

For each kernel, `./bin/train_<product> search --tokens T --width W`: round 0 times the kernel file's setting and 15
random ones; each round after trains the kernel's model on everything timed at this shape, scores every setting not yet
timed, and times the 12 best predicted and 4 random with the kernel's collector; it stops when 3 rounds find nothing
faster (or after 20), saves `cuda/tuners/<product>/model.bin` and prints the fastest timed as `#define`s for
`cuda/kernels/prod/<product>_8bit.cuh`. Every timed setting is in `cuda/tuners/<product>/search_<T>_<W>.csv`.

`./bin/train_<product> dictionary` writes its `dictionary.json` again from `space_<product>.cuh`.
