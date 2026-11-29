// collect_mlp_down_weight_grad_8bit.cu — the settings of mlp_down_weight_grad_8bit (cuda/kernels/prod/) its tuner's search asks for, timed at one
// model size, a CSV line each: mlp_down_weight_grad's tuner's data (cuda/tuners/mlp_down_weight_grad/). Its settings are cuda/tuners/mlp_down_weight_grad/space_mlp_down_weight_grad.cuh's; change both together.
#include <string>
#include <algorithm>
#include <random>
#include <vector>
#include "../../kernels/prod/mlp_down_weight_grad_8bit.cuh"
#include "../common/test_helpers.h"          // print_test_name
#include "../tune_helpers.h"          // gpu_milliseconds, peak_bf16_flops, start_tune_log

#define LEARN_TIMED_CALLS 3            // a setting's timings, after one untimed launch: their median
#define LEARN_LAUNCHES_PER_TIMING 10   // launches back to back in a timing: each launch's host setup (TMA descriptors,
                                       // occupancy) overlaps the GPU's work, so the CPU's load does not change the time
#define LEARN_SHUFFLE_SEED 1234        // the launches' order
#define LEARN_BLOCKS_TWICE 2           // a launch's blocks: 0, as many as fit at once; this, twice that; -1, one a square
#define LEARN_SETTING_FIELDS 14        // a setting's fields: cuda/tuners/mlp_down_weight_grad/space_mlp_down_weight_grad.cuh's TUNER_SETTING_FIELDS
static int model_tokens_val = 16384;   // the model's tokens (rows of the forward products): the run's first argument
static int model_width_val = 1536;     // the model's width: the run's second argument
#define GPT2_ROWS model_tokens_val
#define GPT2_EMBED_DIM model_width_val
#define GPT2_QKV_DIM (3 * GPT2_EMBED_DIM)
#define GPT2_MLP_DIM (4 * GPT2_EMBED_DIM)
#define GPT2_PADDED_VOCAB_SIZE 32768  // nanochat's tokenizer: 2^15 ids, no padding
#define FLOPS_PER_MULTIPLY_ADD 2      // a product's flops: 2 x rows x columns x sum_length
#define ROWS GPT2_EMBED_DIM               // the product's output {ROWS, COLUMNS} and its sum
#define COLUMNS GPT2_MLP_DIM
#define SUM_LENGTH GPT2_ROWS

// ── helpers ───────────────────────────────────────────────────────────────────

/// Makes a bfloat16 tensor with random values, mean 0 and standard deviation 1.
///
///   shape_list   the tensor's shape
static Tensor random_bf16_tensor(const Shape &shape_list)
{
    return Tensor::randn(shape_list, DType::BFloat16);
}

/// The product's operands, outputs and copies at GPT-2's size.
struct Product
{
    Tensor output_grad_tensor = random_bf16_tensor({SUM_LENGTH, ROWS});
    Tensor input_tensor = random_bf16_tensor({SUM_LENGTH, COLUMNS});
    Tensor output_tensor = Tensor::zeros({ROWS, COLUMNS}, DType::BFloat16);
    MlpDownWeightGrad8bitCopies copies_val = MlpDownWeightGrad8bitCopies(ROWS, COLUMNS, SUM_LENGTH);
};

/// Runs mlp_down_weight_grad_8bit's product on the copies at a setting given (the template choices not given: this file's).
template <int ROW_GROUPS, int COLUMNS_ARG, int STAGES, int CLUSTER, int PRODUCER_REGISTERS = MLP_DOWN_WEIGHT_GRAD_8BIT_PRODUCER_REGISTERS,
          int IN_FLIGHT = MLP_DOWN_WEIGHT_GRAD_8BIT_IN_FLIGHT, int PROMOTION_STEPS = MLP_DOWN_WEIGHT_GRAD_8BIT_PROMOTION_STEPS
          , int STAGED_ROWS = MLP_DOWN_WEIGHT_GRAD_8BIT_STAGED_ROWS, int STAGED_ROW_PADDING = MLP_DOWN_WEIGHT_GRAD_8BIT_STAGED_ROW_PADDING
          >
static void mine_at(const Product &product_val,
                    int splits_val,
                    int block_rows_per_group_val, int blocks_val
                    , int sum_threads_per_block_val = MLP_DOWN_WEIGHT_GRAD_8BIT_SPLITS_SUM_THREADS_PER_BLOCK
                    )
{
    mlp_down_weight_grad_8bit_rounded_at<ROW_GROUPS, COLUMNS_ARG, STAGES, CLUSTER, PRODUCER_REGISTERS, IN_FLIGHT, PROMOTION_STEPS, STAGED_ROWS, STAGED_ROW_PADDING>(
        product_val.output_tensor, product_val.copies_val, splits_val, block_rows_per_group_val, blocks_val, sum_threads_per_block_val);
}

// ── the settings ──────────────────────────────────────────────────────────────

/// Runs the product at one compiled setting, launched as asked.
template <int ROW_GROUPS, int COLUMNS_ARG, int STAGES, int CLUSTER, int PRODUCER_REGISTERS, int IN_FLIGHT, int PINGPONG, int PROMOTION_STEPS,
          int STAGED_ROWS, int STAGED_ROW_PADDING>
static void setting_at(const Product &product_val, int splits_val, int block_rows_per_group_val, int blocks_val, int sum_threads_val)
{
    mine_at<ROW_GROUPS, COLUMNS_ARG, STAGES, CLUSTER, PRODUCER_REGISTERS, IN_FLIGHT, PROMOTION_STEPS, STAGED_ROWS, STAGED_ROW_PADDING>(
        product_val, splits_val, block_rows_per_group_val, blocks_val, sum_threads_val);
}

/// Gives how many blocks of a compiled setting the GPU runs at once: the kernel's own count, as its _at takes it.
template <int ROW_GROUPS, int COLUMNS_ARG, int STAGES, int CLUSTER, int PRODUCER_REGISTERS, int IN_FLIGHT, int PINGPONG, int PROMOTION_STEPS,
          int STAGED_ROWS, int STAGED_ROW_PADDING>
static int blocks_at_once_at(void)
{
    return mlp_down_weight_grad_8bit_blocks_at_once<ROW_GROUPS, COLUMNS_ARG, STAGES, CLUSTER, false, PRODUCER_REGISTERS, IN_FLIGHT, PROMOTION_STEPS, 0,
                                         0>();
}

/// A compiled setting and its run.
struct Compiled
{
    int row_groups_val;
    int tile_columns_val;
    int stages_val;
    int cluster_val;
    int producer_registers_val;
    int in_flight_val;
    int pingpong_val;
    int promotion_steps_val;
    int staged_rows_val;                // the weight_grads' split store; 0 for the others
    int staged_row_padding_val;
    void (*run_ptr)(const Product &, int, int, int, int);
    int (*blocks_at_once_ptr)(void);
};

/// Every compiled setting: cuda/tuners/mlp_down_weight_grad/space_mlp_down_weight_grad.cuh's tuner_compiled_settings (the grid at the file's promotion and staged
/// store, then those varied around a few squares).
static const Compiled COMPILED_LIST[] = {
    {1, 64, 1, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 1, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 1, 1, 32, 0, 0, 0, 32, 4>},
    {1, 64, 1, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 1, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 1, 2, 32, 0, 0, 0, 32, 4>},
    {1, 64, 2, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 2, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 2, 1, 32, 0, 0, 0, 32, 4>},
    {1, 64, 2, 1, 32, 1, 0, 0, 32, 4, setting_at<1, 64, 2, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 2, 1, 32, 1, 0, 0, 32, 4>},
    {1, 64, 2, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 2, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 2, 2, 32, 0, 0, 0, 32, 4>},
    {1, 64, 2, 2, 32, 1, 0, 0, 32, 4, setting_at<1, 64, 2, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 2, 2, 32, 1, 0, 0, 32, 4>},
    {1, 64, 3, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 3, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 3, 1, 32, 0, 0, 0, 32, 4>},
    {1, 64, 3, 1, 32, 1, 0, 0, 32, 4, setting_at<1, 64, 3, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 3, 1, 32, 1, 0, 0, 32, 4>},
    {1, 64, 3, 1, 32, 2, 0, 0, 32, 4, setting_at<1, 64, 3, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 3, 1, 32, 2, 0, 0, 32, 4>},
    {1, 64, 3, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 3, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 3, 2, 32, 0, 0, 0, 32, 4>},
    {1, 64, 3, 2, 32, 1, 0, 0, 32, 4, setting_at<1, 64, 3, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 3, 2, 32, 1, 0, 0, 32, 4>},
    {1, 64, 3, 2, 32, 2, 0, 0, 32, 4, setting_at<1, 64, 3, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 3, 2, 32, 2, 0, 0, 32, 4>},
    {1, 64, 4, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 4, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 1, 32, 0, 0, 0, 32, 4>},
    {1, 64, 4, 1, 32, 1, 0, 0, 32, 4, setting_at<1, 64, 4, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 1, 32, 1, 0, 0, 32, 4>},
    {1, 64, 4, 1, 32, 2, 0, 0, 32, 4, setting_at<1, 64, 4, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 1, 32, 2, 0, 0, 32, 4>},
    {1, 64, 4, 1, 32, 3, 0, 0, 32, 4, setting_at<1, 64, 4, 1, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 1, 32, 3, 0, 0, 32, 4>},
    {1, 64, 4, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 64, 4, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 2, 32, 0, 0, 0, 32, 4>},
    {1, 64, 4, 2, 32, 1, 0, 0, 32, 4, setting_at<1, 64, 4, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 2, 32, 1, 0, 0, 32, 4>},
    {1, 64, 4, 2, 32, 2, 0, 0, 32, 4, setting_at<1, 64, 4, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 2, 32, 2, 0, 0, 32, 4>},
    {1, 64, 4, 2, 32, 3, 0, 0, 32, 4, setting_at<1, 64, 4, 2, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<1, 64, 4, 2, 32, 3, 0, 0, 32, 4>},
    {1, 128, 1, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 1, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 1, 1, 32, 0, 0, 0, 32, 4>},
    {1, 128, 1, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 1, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 1, 2, 32, 0, 0, 0, 32, 4>},
    {1, 128, 2, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 2, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 2, 1, 32, 0, 0, 0, 32, 4>},
    {1, 128, 2, 1, 32, 1, 0, 0, 32, 4, setting_at<1, 128, 2, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 2, 1, 32, 1, 0, 0, 32, 4>},
    {1, 128, 2, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 2, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 2, 2, 32, 0, 0, 0, 32, 4>},
    {1, 128, 2, 2, 32, 1, 0, 0, 32, 4, setting_at<1, 128, 2, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 2, 2, 32, 1, 0, 0, 32, 4>},
    {1, 128, 3, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 3, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 3, 1, 32, 0, 0, 0, 32, 4>},
    {1, 128, 3, 1, 32, 1, 0, 0, 32, 4, setting_at<1, 128, 3, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 3, 1, 32, 1, 0, 0, 32, 4>},
    {1, 128, 3, 1, 32, 2, 0, 0, 32, 4, setting_at<1, 128, 3, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 3, 1, 32, 2, 0, 0, 32, 4>},
    {1, 128, 3, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 3, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 3, 2, 32, 0, 0, 0, 32, 4>},
    {1, 128, 3, 2, 32, 1, 0, 0, 32, 4, setting_at<1, 128, 3, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 3, 2, 32, 1, 0, 0, 32, 4>},
    {1, 128, 3, 2, 32, 2, 0, 0, 32, 4, setting_at<1, 128, 3, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 3, 2, 32, 2, 0, 0, 32, 4>},
    {1, 128, 4, 1, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 4>},
    {1, 128, 4, 1, 32, 1, 0, 0, 32, 4, setting_at<1, 128, 4, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 1, 0, 0, 32, 4>},
    {1, 128, 4, 1, 32, 2, 0, 0, 32, 4, setting_at<1, 128, 4, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 2, 0, 0, 32, 4>},
    {1, 128, 4, 1, 32, 3, 0, 0, 32, 4, setting_at<1, 128, 4, 1, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 3, 0, 0, 32, 4>},
    {1, 128, 4, 2, 32, 0, 0, 0, 32, 4, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 4>},
    {1, 128, 4, 2, 32, 1, 0, 0, 32, 4, setting_at<1, 128, 4, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 1, 0, 0, 32, 4>},
    {1, 128, 4, 2, 32, 2, 0, 0, 32, 4, setting_at<1, 128, 4, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 2, 0, 0, 32, 4>},
    {1, 128, 4, 2, 32, 3, 0, 0, 32, 4, setting_at<1, 128, 4, 2, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 3, 0, 0, 32, 4>},
    {2, 64, 1, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 1, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 1, 1, 24, 0, 0, 0, 32, 4>},
    {2, 64, 1, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 1, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 1, 1, 32, 0, 0, 0, 32, 4>},
    {2, 64, 1, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 1, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 1, 1, 48, 0, 0, 0, 32, 4>},
    {2, 64, 1, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 1, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 1, 2, 24, 0, 0, 0, 32, 4>},
    {2, 64, 1, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 1, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 1, 2, 32, 0, 0, 0, 32, 4>},
    {2, 64, 1, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 1, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 1, 2, 48, 0, 0, 0, 32, 4>},
    {2, 64, 2, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 2, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 1, 24, 0, 0, 0, 32, 4>},
    {2, 64, 2, 1, 24, 1, 0, 0, 32, 4, setting_at<2, 64, 2, 1, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 1, 24, 1, 0, 0, 32, 4>},
    {2, 64, 2, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 2, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 1, 32, 0, 0, 0, 32, 4>},
    {2, 64, 2, 1, 32, 1, 0, 0, 32, 4, setting_at<2, 64, 2, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 1, 32, 1, 0, 0, 32, 4>},
    {2, 64, 2, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 2, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 1, 48, 0, 0, 0, 32, 4>},
    {2, 64, 2, 1, 48, 1, 0, 0, 32, 4, setting_at<2, 64, 2, 1, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 1, 48, 1, 0, 0, 32, 4>},
    {2, 64, 2, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 2, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 2, 24, 0, 0, 0, 32, 4>},
    {2, 64, 2, 2, 24, 1, 0, 0, 32, 4, setting_at<2, 64, 2, 2, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 2, 24, 1, 0, 0, 32, 4>},
    {2, 64, 2, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 2, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 2, 32, 0, 0, 0, 32, 4>},
    {2, 64, 2, 2, 32, 1, 0, 0, 32, 4, setting_at<2, 64, 2, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 2, 32, 1, 0, 0, 32, 4>},
    {2, 64, 2, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 2, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 2, 48, 0, 0, 0, 32, 4>},
    {2, 64, 2, 2, 48, 1, 0, 0, 32, 4, setting_at<2, 64, 2, 2, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 2, 2, 48, 1, 0, 0, 32, 4>},
    {2, 64, 3, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 24, 0, 0, 0, 32, 4>},
    {2, 64, 3, 1, 24, 1, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 24, 1, 0, 0, 32, 4>},
    {2, 64, 3, 1, 24, 2, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 24, 2, 0, 0, 32, 4>},
    {2, 64, 3, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 32, 0, 0, 0, 32, 4>},
    {2, 64, 3, 1, 32, 1, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 32, 1, 0, 0, 32, 4>},
    {2, 64, 3, 1, 32, 2, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 32, 2, 0, 0, 32, 4>},
    {2, 64, 3, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 48, 0, 0, 0, 32, 4>},
    {2, 64, 3, 1, 48, 1, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 48, 1, 0, 0, 32, 4>},
    {2, 64, 3, 1, 48, 2, 0, 0, 32, 4, setting_at<2, 64, 3, 1, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 1, 48, 2, 0, 0, 32, 4>},
    {2, 64, 3, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 24, 0, 0, 0, 32, 4>},
    {2, 64, 3, 2, 24, 1, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 24, 1, 0, 0, 32, 4>},
    {2, 64, 3, 2, 24, 2, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 24, 2, 0, 0, 32, 4>},
    {2, 64, 3, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 32, 0, 0, 0, 32, 4>},
    {2, 64, 3, 2, 32, 1, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 32, 1, 0, 0, 32, 4>},
    {2, 64, 3, 2, 32, 2, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 32, 2, 0, 0, 32, 4>},
    {2, 64, 3, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 48, 0, 0, 0, 32, 4>},
    {2, 64, 3, 2, 48, 1, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 48, 1, 0, 0, 32, 4>},
    {2, 64, 3, 2, 48, 2, 0, 0, 32, 4, setting_at<2, 64, 3, 2, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 3, 2, 48, 2, 0, 0, 32, 4>},
    {2, 64, 4, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 24, 0, 0, 0, 32, 4>},
    {2, 64, 4, 1, 24, 1, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 24, 1, 0, 0, 32, 4>},
    {2, 64, 4, 1, 24, 2, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 24, 2, 0, 0, 32, 4>},
    {2, 64, 4, 1, 24, 3, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 24, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 24, 3, 0, 0, 32, 4>},
    {2, 64, 4, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 32, 0, 0, 0, 32, 4>},
    {2, 64, 4, 1, 32, 1, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 32, 1, 0, 0, 32, 4>},
    {2, 64, 4, 1, 32, 2, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 32, 2, 0, 0, 32, 4>},
    {2, 64, 4, 1, 32, 3, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 32, 3, 0, 0, 32, 4>},
    {2, 64, 4, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 48, 0, 0, 0, 32, 4>},
    {2, 64, 4, 1, 48, 1, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 48, 1, 0, 0, 32, 4>},
    {2, 64, 4, 1, 48, 2, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 48, 2, 0, 0, 32, 4>},
    {2, 64, 4, 1, 48, 3, 0, 0, 32, 4, setting_at<2, 64, 4, 1, 48, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 1, 48, 3, 0, 0, 32, 4>},
    {2, 64, 4, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 24, 0, 0, 0, 32, 4>},
    {2, 64, 4, 2, 24, 1, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 24, 1, 0, 0, 32, 4>},
    {2, 64, 4, 2, 24, 2, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 24, 2, 0, 0, 32, 4>},
    {2, 64, 4, 2, 24, 3, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 24, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 24, 3, 0, 0, 32, 4>},
    {2, 64, 4, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 32, 0, 0, 0, 32, 4>},
    {2, 64, 4, 2, 32, 1, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 32, 1, 0, 0, 32, 4>},
    {2, 64, 4, 2, 32, 2, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 32, 2, 0, 0, 32, 4>},
    {2, 64, 4, 2, 32, 3, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 32, 3, 0, 0, 32, 4>},
    {2, 64, 4, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 48, 0, 0, 0, 32, 4>},
    {2, 64, 4, 2, 48, 1, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 48, 1, 0, 0, 32, 4>},
    {2, 64, 4, 2, 48, 2, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 48, 2, 0, 0, 32, 4>},
    {2, 64, 4, 2, 48, 3, 0, 0, 32, 4, setting_at<2, 64, 4, 2, 48, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 64, 4, 2, 48, 3, 0, 0, 32, 4>},
    {2, 128, 1, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 1, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 1, 1, 24, 0, 0, 0, 32, 4>},
    {2, 128, 1, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 1, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 1, 1, 32, 0, 0, 0, 32, 4>},
    {2, 128, 1, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 1, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 1, 1, 48, 0, 0, 0, 32, 4>},
    {2, 128, 1, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 1, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 1, 2, 24, 0, 0, 0, 32, 4>},
    {2, 128, 1, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 1, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 1, 2, 32, 0, 0, 0, 32, 4>},
    {2, 128, 1, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 1, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 1, 2, 48, 0, 0, 0, 32, 4>},
    {2, 128, 2, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 2, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 1, 24, 0, 0, 0, 32, 4>},
    {2, 128, 2, 1, 24, 1, 0, 0, 32, 4, setting_at<2, 128, 2, 1, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 1, 24, 1, 0, 0, 32, 4>},
    {2, 128, 2, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 2, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 1, 32, 0, 0, 0, 32, 4>},
    {2, 128, 2, 1, 32, 1, 0, 0, 32, 4, setting_at<2, 128, 2, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 1, 32, 1, 0, 0, 32, 4>},
    {2, 128, 2, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 2, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 1, 48, 0, 0, 0, 32, 4>},
    {2, 128, 2, 1, 48, 1, 0, 0, 32, 4, setting_at<2, 128, 2, 1, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 1, 48, 1, 0, 0, 32, 4>},
    {2, 128, 2, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 2, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 2, 24, 0, 0, 0, 32, 4>},
    {2, 128, 2, 2, 24, 1, 0, 0, 32, 4, setting_at<2, 128, 2, 2, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 2, 24, 1, 0, 0, 32, 4>},
    {2, 128, 2, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 2, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 2, 32, 0, 0, 0, 32, 4>},
    {2, 128, 2, 2, 32, 1, 0, 0, 32, 4, setting_at<2, 128, 2, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 2, 32, 1, 0, 0, 32, 4>},
    {2, 128, 2, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 2, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 2, 48, 0, 0, 0, 32, 4>},
    {2, 128, 2, 2, 48, 1, 0, 0, 32, 4, setting_at<2, 128, 2, 2, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 2, 2, 48, 1, 0, 0, 32, 4>},
    {2, 128, 3, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 24, 0, 0, 0, 32, 4>},
    {2, 128, 3, 1, 24, 1, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 24, 1, 0, 0, 32, 4>},
    {2, 128, 3, 1, 24, 2, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 24, 2, 0, 0, 32, 4>},
    {2, 128, 3, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 4>},
    {2, 128, 3, 1, 32, 1, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 1, 0, 0, 32, 4>},
    {2, 128, 3, 1, 32, 2, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 2, 0, 0, 32, 4>},
    {2, 128, 3, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 48, 0, 0, 0, 32, 4>},
    {2, 128, 3, 1, 48, 1, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 48, 1, 0, 0, 32, 4>},
    {2, 128, 3, 1, 48, 2, 0, 0, 32, 4, setting_at<2, 128, 3, 1, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 48, 2, 0, 0, 32, 4>},
    {2, 128, 3, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 24, 0, 0, 0, 32, 4>},
    {2, 128, 3, 2, 24, 1, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 24, 1, 0, 0, 32, 4>},
    {2, 128, 3, 2, 24, 2, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 24, 2, 0, 0, 32, 4>},
    {2, 128, 3, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 4>},
    {2, 128, 3, 2, 32, 1, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 1, 0, 0, 32, 4>},
    {2, 128, 3, 2, 32, 2, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 2, 0, 0, 32, 4>},
    {2, 128, 3, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 48, 0, 0, 0, 32, 4>},
    {2, 128, 3, 2, 48, 1, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 48, 1, 0, 0, 32, 4>},
    {2, 128, 3, 2, 48, 2, 0, 0, 32, 4, setting_at<2, 128, 3, 2, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 48, 2, 0, 0, 32, 4>},
    {2, 128, 4, 1, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 24, 0, 0, 0, 32, 4>},
    {2, 128, 4, 1, 24, 1, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 24, 1, 0, 0, 32, 4>},
    {2, 128, 4, 1, 24, 2, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 24, 2, 0, 0, 32, 4>},
    {2, 128, 4, 1, 24, 3, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 24, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 24, 3, 0, 0, 32, 4>},
    {2, 128, 4, 1, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 4>},
    {2, 128, 4, 1, 32, 1, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 1, 0, 0, 32, 4>},
    {2, 128, 4, 1, 32, 2, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 2, 0, 0, 32, 4>},
    {2, 128, 4, 1, 32, 3, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 3, 0, 0, 32, 4>},
    {2, 128, 4, 1, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 48, 0, 0, 0, 32, 4>},
    {2, 128, 4, 1, 48, 1, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 48, 1, 0, 0, 32, 4>},
    {2, 128, 4, 1, 48, 2, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 48, 2, 0, 0, 32, 4>},
    {2, 128, 4, 1, 48, 3, 0, 0, 32, 4, setting_at<2, 128, 4, 1, 48, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 48, 3, 0, 0, 32, 4>},
    {2, 128, 4, 2, 24, 0, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 24, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 24, 0, 0, 0, 32, 4>},
    {2, 128, 4, 2, 24, 1, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 24, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 24, 1, 0, 0, 32, 4>},
    {2, 128, 4, 2, 24, 2, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 24, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 24, 2, 0, 0, 32, 4>},
    {2, 128, 4, 2, 24, 3, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 24, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 24, 3, 0, 0, 32, 4>},
    {2, 128, 4, 2, 32, 0, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 4>},
    {2, 128, 4, 2, 32, 1, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 32, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 1, 0, 0, 32, 4>},
    {2, 128, 4, 2, 32, 2, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 32, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 2, 0, 0, 32, 4>},
    {2, 128, 4, 2, 32, 3, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 32, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 3, 0, 0, 32, 4>},
    {2, 128, 4, 2, 48, 0, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 48, 0, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 48, 0, 0, 0, 32, 4>},
    {2, 128, 4, 2, 48, 1, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 48, 1, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 48, 1, 0, 0, 32, 4>},
    {2, 128, 4, 2, 48, 2, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 48, 2, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 48, 2, 0, 0, 32, 4>},
    {2, 128, 4, 2, 48, 3, 0, 0, 32, 4, setting_at<2, 128, 4, 2, 48, 3, 0, 0, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 48, 3, 0, 0, 32, 4>},
    {2, 128, 4, 1, 32, 0, 0, 1, 32, 4, setting_at<2, 128, 4, 1, 32, 0, 0, 1, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 1, 32, 4>},
    {2, 128, 4, 1, 32, 0, 0, 2, 32, 4, setting_at<2, 128, 4, 1, 32, 0, 0, 2, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 2, 32, 4>},
    {2, 128, 4, 1, 32, 0, 0, 4, 32, 4, setting_at<2, 128, 4, 1, 32, 0, 0, 4, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 4, 32, 4>},
    {2, 128, 4, 1, 32, 0, 0, 8, 32, 4, setting_at<2, 128, 4, 1, 32, 0, 0, 8, 32, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 8, 32, 4>},
    {2, 128, 4, 1, 32, 0, 0, 0, 16, 0, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 0>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 0>},
    {2, 128, 4, 1, 32, 0, 0, 0, 16, 4, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 4>},
    {2, 128, 4, 1, 32, 0, 0, 0, 16, 8, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 8>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 8>},
    {2, 128, 4, 1, 32, 0, 0, 0, 16, 16, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 16>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 16, 16>},
    {2, 128, 4, 1, 32, 0, 0, 0, 32, 0, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 0>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 0>},
    {2, 128, 4, 1, 32, 0, 0, 0, 32, 8, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 8>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 8>},
    {2, 128, 4, 1, 32, 0, 0, 0, 32, 16, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 16>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 32, 16>},
    {2, 128, 4, 1, 32, 0, 0, 0, 64, 0, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 0>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 0>},
    {2, 128, 4, 1, 32, 0, 0, 0, 64, 4, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 4>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 4>},
    {2, 128, 4, 1, 32, 0, 0, 0, 64, 8, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 8>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 8>},
    {2, 128, 4, 1, 32, 0, 0, 0, 64, 16, setting_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 16>, blocks_at_once_at<2, 128, 4, 1, 32, 0, 0, 0, 64, 16>},
    {2, 128, 4, 2, 32, 0, 0, 1, 32, 4, setting_at<2, 128, 4, 2, 32, 0, 0, 1, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 1, 32, 4>},
    {2, 128, 4, 2, 32, 0, 0, 2, 32, 4, setting_at<2, 128, 4, 2, 32, 0, 0, 2, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 2, 32, 4>},
    {2, 128, 4, 2, 32, 0, 0, 4, 32, 4, setting_at<2, 128, 4, 2, 32, 0, 0, 4, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 4, 32, 4>},
    {2, 128, 4, 2, 32, 0, 0, 8, 32, 4, setting_at<2, 128, 4, 2, 32, 0, 0, 8, 32, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 8, 32, 4>},
    {2, 128, 4, 2, 32, 0, 0, 0, 16, 0, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 0>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 0>},
    {2, 128, 4, 2, 32, 0, 0, 0, 16, 4, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 4>},
    {2, 128, 4, 2, 32, 0, 0, 0, 16, 8, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 8>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 8>},
    {2, 128, 4, 2, 32, 0, 0, 0, 16, 16, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 16>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 16, 16>},
    {2, 128, 4, 2, 32, 0, 0, 0, 32, 0, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 0>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 0>},
    {2, 128, 4, 2, 32, 0, 0, 0, 32, 8, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 8>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 8>},
    {2, 128, 4, 2, 32, 0, 0, 0, 32, 16, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 16>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 32, 16>},
    {2, 128, 4, 2, 32, 0, 0, 0, 64, 0, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 0>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 0>},
    {2, 128, 4, 2, 32, 0, 0, 0, 64, 4, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 4>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 4>},
    {2, 128, 4, 2, 32, 0, 0, 0, 64, 8, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 8>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 8>},
    {2, 128, 4, 2, 32, 0, 0, 0, 64, 16, setting_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 16>, blocks_at_once_at<2, 128, 4, 2, 32, 0, 0, 0, 64, 16>},
    {2, 128, 3, 1, 32, 0, 0, 1, 32, 4, setting_at<2, 128, 3, 1, 32, 0, 0, 1, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 1, 32, 4>},
    {2, 128, 3, 1, 32, 0, 0, 2, 32, 4, setting_at<2, 128, 3, 1, 32, 0, 0, 2, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 2, 32, 4>},
    {2, 128, 3, 1, 32, 0, 0, 4, 32, 4, setting_at<2, 128, 3, 1, 32, 0, 0, 4, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 4, 32, 4>},
    {2, 128, 3, 1, 32, 0, 0, 8, 32, 4, setting_at<2, 128, 3, 1, 32, 0, 0, 8, 32, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 8, 32, 4>},
    {2, 128, 3, 1, 32, 0, 0, 0, 16, 0, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 0>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 0>},
    {2, 128, 3, 1, 32, 0, 0, 0, 16, 4, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 4>},
    {2, 128, 3, 1, 32, 0, 0, 0, 16, 8, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 8>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 8>},
    {2, 128, 3, 1, 32, 0, 0, 0, 16, 16, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 16>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 16, 16>},
    {2, 128, 3, 1, 32, 0, 0, 0, 32, 0, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 0>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 0>},
    {2, 128, 3, 1, 32, 0, 0, 0, 32, 8, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 8>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 8>},
    {2, 128, 3, 1, 32, 0, 0, 0, 32, 16, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 16>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 32, 16>},
    {2, 128, 3, 1, 32, 0, 0, 0, 64, 0, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 0>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 0>},
    {2, 128, 3, 1, 32, 0, 0, 0, 64, 4, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 4>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 4>},
    {2, 128, 3, 1, 32, 0, 0, 0, 64, 8, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 8>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 8>},
    {2, 128, 3, 1, 32, 0, 0, 0, 64, 16, setting_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 16>, blocks_at_once_at<2, 128, 3, 1, 32, 0, 0, 0, 64, 16>},
    {2, 128, 3, 2, 32, 0, 0, 1, 32, 4, setting_at<2, 128, 3, 2, 32, 0, 0, 1, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 1, 32, 4>},
    {2, 128, 3, 2, 32, 0, 0, 2, 32, 4, setting_at<2, 128, 3, 2, 32, 0, 0, 2, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 2, 32, 4>},
    {2, 128, 3, 2, 32, 0, 0, 4, 32, 4, setting_at<2, 128, 3, 2, 32, 0, 0, 4, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 4, 32, 4>},
    {2, 128, 3, 2, 32, 0, 0, 8, 32, 4, setting_at<2, 128, 3, 2, 32, 0, 0, 8, 32, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 8, 32, 4>},
    {2, 128, 3, 2, 32, 0, 0, 0, 16, 0, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 0>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 0>},
    {2, 128, 3, 2, 32, 0, 0, 0, 16, 4, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 4>},
    {2, 128, 3, 2, 32, 0, 0, 0, 16, 8, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 8>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 8>},
    {2, 128, 3, 2, 32, 0, 0, 0, 16, 16, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 16>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 16, 16>},
    {2, 128, 3, 2, 32, 0, 0, 0, 32, 0, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 0>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 0>},
    {2, 128, 3, 2, 32, 0, 0, 0, 32, 8, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 8>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 8>},
    {2, 128, 3, 2, 32, 0, 0, 0, 32, 16, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 16>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 32, 16>},
    {2, 128, 3, 2, 32, 0, 0, 0, 64, 0, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 0>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 0>},
    {2, 128, 3, 2, 32, 0, 0, 0, 64, 4, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 4>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 4>},
    {2, 128, 3, 2, 32, 0, 0, 0, 64, 8, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 8>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 8>},
    {2, 128, 3, 2, 32, 0, 0, 0, 64, 16, setting_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 16>, blocks_at_once_at<2, 128, 3, 2, 32, 0, 0, 0, 64, 16>},
    {1, 128, 4, 1, 32, 0, 0, 1, 32, 4, setting_at<1, 128, 4, 1, 32, 0, 0, 1, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 1, 32, 4>},
    {1, 128, 4, 1, 32, 0, 0, 2, 32, 4, setting_at<1, 128, 4, 1, 32, 0, 0, 2, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 2, 32, 4>},
    {1, 128, 4, 1, 32, 0, 0, 4, 32, 4, setting_at<1, 128, 4, 1, 32, 0, 0, 4, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 4, 32, 4>},
    {1, 128, 4, 1, 32, 0, 0, 8, 32, 4, setting_at<1, 128, 4, 1, 32, 0, 0, 8, 32, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 8, 32, 4>},
    {1, 128, 4, 1, 32, 0, 0, 0, 16, 0, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 0>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 0>},
    {1, 128, 4, 1, 32, 0, 0, 0, 16, 4, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 4>},
    {1, 128, 4, 1, 32, 0, 0, 0, 16, 8, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 8>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 8>},
    {1, 128, 4, 1, 32, 0, 0, 0, 16, 16, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 16>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 16, 16>},
    {1, 128, 4, 1, 32, 0, 0, 0, 32, 0, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 0>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 0>},
    {1, 128, 4, 1, 32, 0, 0, 0, 32, 8, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 8>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 8>},
    {1, 128, 4, 1, 32, 0, 0, 0, 32, 16, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 16>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 32, 16>},
    {1, 128, 4, 1, 32, 0, 0, 0, 64, 0, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 0>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 0>},
    {1, 128, 4, 1, 32, 0, 0, 0, 64, 4, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 4>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 4>},
    {1, 128, 4, 1, 32, 0, 0, 0, 64, 8, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 8>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 8>},
    {1, 128, 4, 1, 32, 0, 0, 0, 64, 16, setting_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 16>, blocks_at_once_at<1, 128, 4, 1, 32, 0, 0, 0, 64, 16>},
    {1, 128, 4, 2, 32, 0, 0, 1, 32, 4, setting_at<1, 128, 4, 2, 32, 0, 0, 1, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 1, 32, 4>},
    {1, 128, 4, 2, 32, 0, 0, 2, 32, 4, setting_at<1, 128, 4, 2, 32, 0, 0, 2, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 2, 32, 4>},
    {1, 128, 4, 2, 32, 0, 0, 4, 32, 4, setting_at<1, 128, 4, 2, 32, 0, 0, 4, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 4, 32, 4>},
    {1, 128, 4, 2, 32, 0, 0, 8, 32, 4, setting_at<1, 128, 4, 2, 32, 0, 0, 8, 32, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 8, 32, 4>},
    {1, 128, 4, 2, 32, 0, 0, 0, 16, 0, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 0>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 0>},
    {1, 128, 4, 2, 32, 0, 0, 0, 16, 4, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 4>},
    {1, 128, 4, 2, 32, 0, 0, 0, 16, 8, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 8>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 8>},
    {1, 128, 4, 2, 32, 0, 0, 0, 16, 16, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 16>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 16, 16>},
    {1, 128, 4, 2, 32, 0, 0, 0, 32, 0, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 0>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 0>},
    {1, 128, 4, 2, 32, 0, 0, 0, 32, 8, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 8>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 8>},
    {1, 128, 4, 2, 32, 0, 0, 0, 32, 16, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 16>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 32, 16>},
    {1, 128, 4, 2, 32, 0, 0, 0, 64, 0, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 0>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 0>},
    {1, 128, 4, 2, 32, 0, 0, 0, 64, 4, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 4>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 4>},
    {1, 128, 4, 2, 32, 0, 0, 0, 64, 8, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 8>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 8>},
    {1, 128, 4, 2, 32, 0, 0, 0, 64, 16, setting_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 16>, blocks_at_once_at<1, 128, 4, 2, 32, 0, 0, 0, 64, 16>},
};
static const int COMPILED_COUNT = (int)(sizeof(COMPILED_LIST) / sizeof(COMPILED_LIST[0]));

/// A launch of a compiled setting: as cuda/tuners/mlp_down_weight_grad/space_mlp_down_weight_grad.cuh's tuner_all_settings.
struct Launch
{
    int compiled_index_val;
    int block_rows_val;
    int blocks_choice_val;              // 0: as many as fit at once; LEARN_BLOCKS_TWICE: twice that; -1: one a square
    int splits_val;
    int sum_threads_val;                // the weight_grads' splits' sum's block size; 0 for the others
};

/// Tells if a compiled setting is a side one (its promotion, or a weight_grad's staged store, not the file's): timed
/// at the file's launch only, as the tunes' part 4.
///
///   compiled_val   the compiled setting
static bool is_side(const Compiled &compiled_val)
{
    return compiled_val.promotion_steps_val != MLP_DOWN_WEIGHT_GRAD_8BIT_PROMOTION_STEPS ||
           compiled_val.staged_rows_val != MLP_DOWN_WEIGHT_GRAD_8BIT_STAGED_ROWS || compiled_val.staged_row_padding_val != MLP_DOWN_WEIGHT_GRAD_8BIT_STAGED_ROW_PADDING;
}

/// Gives the launches of every compiled setting, in a fixed shuffled order (neighbours in time are unrelated settings).
static std::vector<Launch> every_launch(void)
{
    std::vector<Launch> launches_list;
    for (int compiled_index_val = 0; compiled_index_val < COMPILED_COUNT; compiled_index_val++)
    {
        const Compiled &compiled_val = COMPILED_LIST[compiled_index_val];
        if (is_side(compiled_val))                                   // the file's launch: the split ones for a staged store
        {
            bool staged_side_val = compiled_val.promotion_steps_val == MLP_DOWN_WEIGHT_GRAD_8BIT_PROMOTION_STEPS;
            for (int splits_val : {0, 1, 2, 4, 8})
                if (!(staged_side_val && splits_val < 2))
                    launches_list.push_back({compiled_index_val, MLP_DOWN_WEIGHT_GRAD_8BIT_BLOCK_ROWS_PER_GROUP, 0, splits_val, MLP_DOWN_WEIGHT_GRAD_8BIT_SPLITS_SUM_THREADS_PER_BLOCK});
            continue;
        }
        for (int block_rows_val : {1, 4, 16, 64})
        {
            for (int blocks_choice_val : {0, LEARN_BLOCKS_TWICE, -1})
                for (int splits_val : {0, 1, 2, 4, 8})
                    launches_list.push_back({compiled_index_val, block_rows_val, blocks_choice_val, splits_val, MLP_DOWN_WEIGHT_GRAD_8BIT_SPLITS_SUM_THREADS_PER_BLOCK});
            if (compiled_val.cluster_val == 1)
                launches_list.push_back({compiled_index_val, block_rows_val, 0, MLP_DOWN_WEIGHT_GRAD_8BIT_STREAM_K, MLP_DOWN_WEIGHT_GRAD_8BIT_SPLITS_SUM_THREADS_PER_BLOCK});   // stream-K: clusters of 1
        }
        for (int splits_val : {0, 2, 4, 8})                          // the splits' sum's block size, at the file's order
            for (int sum_threads_val : {128, 256, 512})
                if (sum_threads_val != MLP_DOWN_WEIGHT_GRAD_8BIT_SPLITS_SUM_THREADS_PER_BLOCK)
                    launches_list.push_back({compiled_index_val, MLP_DOWN_WEIGHT_GRAD_8BIT_BLOCK_ROWS_PER_GROUP, 0, splits_val, sum_threads_val});
    }
    std::mt19937 generator_val(LEARN_SHUFFLE_SEED);
    std::shuffle(launches_list.begin(), launches_list.end(), generator_val);
    return launches_list;
}

/// Writes a launch's setting fields, in the CSV's and a shortlist's order (cuda/tuners/mlp_down_weight_grad/space_mlp_down_weight_grad.cuh's TUNER_SETTING_NAMES).
///
///   fields_list   written
///   launch_val    the launch
static void setting_fields(int (&fields_list)[LEARN_SETTING_FIELDS], const Launch &launch_val)
{
    const Compiled &c = COMPILED_LIST[launch_val.compiled_index_val];
    int values_list[LEARN_SETTING_FIELDS] = {c.row_groups_val, c.tile_columns_val, c.stages_val, c.cluster_val, c.producer_registers_val,
                                             c.in_flight_val, c.pingpong_val, c.promotion_steps_val, c.staged_rows_val,
                                             c.staged_row_padding_val, launch_val.block_rows_val, launch_val.blocks_choice_val,
                                             launch_val.splits_val, launch_val.sum_threads_val};
    std::copy(values_list, values_list + LEARN_SETTING_FIELDS, fields_list);
}

/// Gives the launches a shortlist file names (lines of LEARN_SETTING_FIELDS numbers): of every launch, those.
///
///   shortlist_path_ptr   the file
static std::vector<Launch> launches_to_time(const char *shortlist_path_ptr)
{
    std::vector<Launch> launches_list = every_launch();
    std::vector<Launch> chosen_list;
    FILE *shortlist_file_ptr = fopen(shortlist_path_ptr, "r");
    if (shortlist_file_ptr == nullptr)
    {
        fprintf(stderr, "error: cannot read the shortlist %s\n", shortlist_path_ptr);
        exit(EXIT_FAILURE);
    }
    int wanted_list[LEARN_SETTING_FIELDS];
    int fields_list[LEARN_SETTING_FIELDS];
    for (;;)
    {
        int read_val = 0;
        for (int field_index_val = 0; field_index_val < LEARN_SETTING_FIELDS; field_index_val++)
            read_val += fscanf(shortlist_file_ptr, "%d", &wanted_list[field_index_val]) == 1;
        if (read_val != LEARN_SETTING_FIELDS)
            break;
        for (const Launch &launch_val : launches_list)
        {
            setting_fields(fields_list, launch_val);
            if (std::equal(fields_list, fields_list + LEARN_SETTING_FIELDS, wanted_list))
                chosen_list.push_back(launch_val);
        }
    }
    fclose(shortlist_file_ptr);
    return chosen_list;
}

/// Gives the blocks a launch asks the kernel for: 0 (as many as fit at once), twice that, or one a square.
///
///   compiled_val   the compiled setting
///   launch_val     its launch
static int blocks_asked(const Compiled &compiled_val, const Launch &launch_val)
{
    if (launch_val.blocks_choice_val < 0)
        return MLP_DOWN_WEIGHT_GRAD_8BIT_ONE_A_SQUARE;
    return launch_val.blocks_choice_val == 0 ? 0 : launch_val.blocks_choice_val * compiled_val.blocks_at_once_ptr();
}

/// Gives the blocks the kernel launches, as its _at works them out: the asked (or at once) in whole clusters, at
/// least one, at most one a unit (the squares x the splits; the split rule's count is chosen inside: 1 here), every
/// block for stream-K.
///
///   compiled_val     the compiled setting
///   launch_val       its launch
///   at_once_val      the compiled setting's blocks at once
static int blocks_launched(const Compiled &compiled_val, const Launch &launch_val, int at_once_val)
{
    long long units_val = CEIL_DIV((long long)COLUMNS, (long long)compiled_val.tile_columns_val) *
                          CEIL_DIV((long long)ROWS, (long long)compiled_val.cluster_val * compiled_val.row_groups_val * HARDWARE_WGMMA_M) *
                          (launch_val.splits_val > 1 ? launch_val.splits_val : 1);
    long long asked_val = launch_val.blocks_choice_val < 0 ? units_val * compiled_val.cluster_val
                          : launch_val.blocks_choice_val == 0 ? at_once_val : (long long)launch_val.blocks_choice_val * at_once_val;
    long long clusters_val = std::max(1LL, asked_val / compiled_val.cluster_val);
    if (launch_val.splits_val != MLP_DOWN_WEIGHT_GRAD_8BIT_STREAM_K)
        clusters_val = std::min(clusters_val, units_val);
    return (int)(clusters_val * compiled_val.cluster_val);
}

/// Gives a launch's time: the median of LEARN_TIMED_CALLS timings of LEARN_LAUNCHES_PER_TIMING back-to-back launches, after one untimed.
///
///   product_val   the product's tensors
///   launch_val    the setting and its launch
static float launch_milliseconds(const Product &product_val, const Launch &launch_val)
{
    const Compiled &compiled_val = COMPILED_LIST[launch_val.compiled_index_val];
    int blocks_val = blocks_asked(compiled_val, launch_val);
    auto run_val = [&] {
        compiled_val.run_ptr(product_val, launch_val.splits_val, launch_val.block_rows_val, blocks_val, launch_val.sum_threads_val);
    };
    run_val();
    float times_list[LEARN_TIMED_CALLS];
    for (int call_index_val = 0; call_index_val < LEARN_TIMED_CALLS; call_index_val++)
        times_list[call_index_val] = gpu_milliseconds([&] {
                                         for (int launch_index_val = 0; launch_index_val < LEARN_LAUNCHES_PER_TIMING; launch_index_val++)
                                             run_val();
                                     }) / LEARN_LAUNCHES_PER_TIMING;
    std::sort(times_list, times_list + LEARN_TIMED_CALLS);
    return times_list[LEARN_TIMED_CALLS / 2];
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char **argv)
{
    // ./collect_mlp_down_weight_grad_8bit <tokens> <width> <csv> <shortlist>: times the shortlist's settings (its tuner's search writes it),
    // a line a setting appended to the csv (its header first when the file is new). With --occupancy in the shortlist's
    // place: writes each compiled setting's blocks at once on this GPU to the csv, nothing timed (the search's inputs)
    if (argc != 5)
    {
        fprintf(stderr, "usage: %s <tokens> <width> <csv> <shortlist | --occupancy>\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 5 && std::string(argv[4]) == "--occupancy")
    {
        FILE *occupancy_file_ptr = fopen(argv[3], "w");
        if (occupancy_file_ptr == nullptr)
        {
            fprintf(stderr, "error: cannot write %s\n", argv[3]);
            return EXIT_FAILURE;
        }
        fprintf(occupancy_file_ptr, "row_groups,tile_columns,stages,cluster,producer_registers,in_flight,pingpong,promotion_steps,"
                                    "staged_rows,staged_row_padding,blocks_at_once\n");
        for (const Compiled &compiled_val : COMPILED_LIST)
            fprintf(occupancy_file_ptr, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", compiled_val.row_groups_val, compiled_val.tile_columns_val,
                    compiled_val.stages_val, compiled_val.cluster_val, compiled_val.producer_registers_val, compiled_val.in_flight_val,
                    compiled_val.pingpong_val, compiled_val.promotion_steps_val, compiled_val.staged_rows_val,
                    compiled_val.staged_row_padding_val, compiled_val.blocks_at_once_ptr());
        fclose(occupancy_file_ptr);
        return 0;
    }
    // 1. the size and the GPU
    model_tokens_val = atoi(argv[1]);
    model_width_val = atoi(argv[2]);
    cudaDeviceProp properties_val;
    cudaCheck(cudaGetDeviceProperties(&properties_val, 0));
    double peak_bf16_tflops_val = peak_bf16_flops() / TERA, peak_gigabytes_val = peak_gigabytes_per_second();
    double l2_megabytes_val = properties_val.l2CacheSize / 1048576.0;

    // 2. the product's operands, rounded once (every setting reads the same copies)
    Tensor::manual_seed(1);
    Product product_val;
    mlp_down_weight_grad_8bit_round(product_val.copies_val, product_val.output_grad_tensor, product_val.input_tensor);
    std::vector<Launch> launches_list = launches_to_time(argv[4]);
    if (launches_list.empty())
    {
        fprintf(stderr, "error: the shortlist names none of this product's settings\n");
        return EXIT_FAILURE;
    }
    warm_up_gpu([&] { launch_milliseconds(product_val, launches_list[0]); });

    // 3. each launch, a line each
    FILE *csv_file_ptr = fopen(argv[3], "a");
    if (csv_file_ptr == nullptr)
    {
        fprintf(stderr, "error: cannot write %s\n", argv[3]);
        return EXIT_FAILURE;
    }
    if (ftell(csv_file_ptr) == 0)
        fprintf(csv_file_ptr, "gpu,sms,peak_bf16_tflops,peak_gigabytes_per_second,l2_megabytes,product,tokens,width,rows,columns,"
                              "sum_length,row_groups,tile_columns,stages,cluster,producer_registers,in_flight,pingpong,promotion_steps,"
                              "staged_rows,staged_row_padding,block_rows,blocks,splits,sum_threads,threads,blocks_at_once,"
                              "launched_blocks,milliseconds\n");
    for (size_t launch_index_val = 0; launch_index_val < launches_list.size(); launch_index_val++)
    {
        const Launch &launch_val = launches_list[launch_index_val];
        const Compiled &compiled_val = COMPILED_LIST[launch_val.compiled_index_val];
        float milliseconds_val = launch_milliseconds(product_val, launch_val);
        int threads_val = (1 + compiled_val.row_groups_val) * HARDWARE_WARPGROUP_THREADS;   // the producer's warpgroup and the consumers'
        int at_once_val = compiled_val.blocks_at_once_ptr();
        int fields_list[LEARN_SETTING_FIELDS];
        setting_fields(fields_list, launch_val);
        fprintf(csv_file_ptr, "%s,%d,%.1f,%.1f,%.1f,mlp_down_weight_grad,%d,%d,%d,%d,%d", properties_val.name, properties_val.multiProcessorCount,
                peak_bf16_tflops_val, peak_gigabytes_val, l2_megabytes_val, model_tokens_val, model_width_val, (int)ROWS, (int)COLUMNS,
                (int)SUM_LENGTH);
        for (int field_val : fields_list)
            fprintf(csv_file_ptr, ",%d", field_val);
        fprintf(csv_file_ptr, ",%d,%d,%d,%.5f\n", threads_val, at_once_val, blocks_launched(compiled_val, launch_val, at_once_val),
                milliseconds_val);
        if ((launch_index_val + 1) % 500 == 0)
            fprintf(stderr, "    %zu of %zu\n", launch_index_val + 1, launches_list.size());
    }
    fclose(csv_file_ptr);
    fprintf(stderr, "mlp_down_weight_grad at %d tokens, width %d: %zu settings\n", model_tokens_val, model_width_val, launches_list.size());
    return 0;
}
