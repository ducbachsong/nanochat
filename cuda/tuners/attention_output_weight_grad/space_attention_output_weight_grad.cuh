// space_attention_output_weight_grad.cuh — attention_output_weight_grad_8bit's settings its tuner searches (cuda/kernels/prod/attention_output_weight_grad_8bit.cuh), its sizes
// at a model's tokens and width, the roofline it is measured against, and the heuristic features; its collector
// (cuda/tests/tune_machine/collect_attention_output_weight_grad_8bit.cu) times the same settings.

#ifndef SPACE_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH
#define SPACE_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH

#include <algorithm>
#include <array>
#include <cctype>                  // toupper
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#define TUNER_KERNELS_FOLDER "cuda/kernels/prod/"        // the tuner's kernels, from the repo's root
#define TUNER_VOCAB_SIZE 32768                          // nanochat's tokenizer: the head's columns
#define TUNER_WGMMA_ROWS 64                             // a warpgroup's rows of a square
#define TUNER_BLOCK_K 128                               // values of the sum a step loads: one 128-byte row of E4M3
#define TUNER_FP8_BYTES 1
#define TUNER_BF16_BYTES 2
#define TUNER_STREAM_K (-1)                             // splits: stream-K
#define TUNER_PRODUCT_COUNT 1                          // this tuner's kernel: attention_output_weight_grad
#define TUNER_KIND_COUNT 5
#define TUNER_SETTING_FIELDS 14                         // the compiled 10, then the launched 4: every tunable #define
#define TUNER_COMPILED_FIELDS 10
#define TUNER_PER_COMPILED 2                            // a shortlist's launches of one compiled setting, at most
#define TUNER_BLOCKS_TWICE 2                            // blocks: 0, as many as fit at once; this, twice that; -1, one a square
#define TUNER_ONE_A_SQUARE (-1)
#define TUNER_WARPGROUP_THREADS 128                     // a block: the producer's warpgroup and row_groups consumers'

// a setting's fields, in the collectors' CSV order: each a kernel's tunable #define (ROW_GROUPS, COLUMNS, STAGES, CLUSTER,
// PRODUCER_REGISTERS, IN_FLIGHT, PINGPONG, PROMOTION_STEPS, STAGED_ROWS, STAGED_ROW_PADDING, BLOCK_ROWS_PER_GROUP, BLOCKS,
// SPLITS, SPLITS_SUM_THREADS_PER_BLOCK); not a product's (the staged store and sum threads: the weight_grads'): 0. The
// rest are fixed: the include guard, ONE_A_SQUARE and STREAM_K (markers), MAX_* and PRODUCER_WARPGROUPS (the kernel's
// limits), BLOCK_K, ROW_VALUES, LEFT_TILE_BYTES, VALUE_MULTIPLE, STORE_BOX_BYTES, STORE_VALUES (the hardware's), GELU_*
// (the formula), SPLIT_COST_STEPS and MAX_AUTO_SPLITS (the split rule's own: the split counts are tokens)
enum TunerSettingField { ROW_GROUPS_FIELD, TILE_COLUMNS_FIELD, STAGES_FIELD, CLUSTER_FIELD, PRODUCER_REGISTERS_FIELD,
                         IN_FLIGHT_FIELD, PINGPONG_FIELD, PROMOTION_STEPS_FIELD, STAGED_ROWS_FIELD, STAGED_ROW_PADDING_FIELD,
                         BLOCK_ROWS_FIELD, BLOCKS_FIELD, SPLITS_FIELD, SUM_THREADS_FIELD };
static const char* const TUNER_SETTING_NAMES[TUNER_SETTING_FIELDS] = {
    "row_groups", "tile_columns", "stages", "cluster", "producer_registers", "in_flight", "pingpong", "promotion_steps", "staged_rows",
    "staged_row_padding", "block_rows", "blocks", "splits", "sum_threads"};
static const int TUNER_SIDE_SQUARES[3][3] = {{2, 128, 4}, {2, 128, 3}, {1, 128, 4}};   // where the promotion and the staged store vary
static const int TUNER_PROMOTIONS[] = {0, 1, 2, 4, 8};
static const int TUNER_STAGED_ROWS[] = {16, 32, 64};
static const int TUNER_STAGED_PADDINGS[] = {0, 4, 8, 16};
static const int TUNER_SUM_THREADS[] = {128, 256, 512};
using TunerSetting = std::array<int, TUNER_SETTING_FIELDS>;

enum TunerKind { FORWARD_KIND, FORWARD_GELU_KIND, INPUT_GRAD_KIND, INPUT_GRAD_GELU_KIND, WEIGHT_GRAD_KIND };
static const char* const TUNER_KIND_NAMES[TUNER_KIND_COUNT] = {"forward", "forward_gelu", "input_grad", "input_grad_gelu",
                                                               "weight_grad"};

/// A size as tokens x a + width x b + c.
struct TunerSize {
    long long tokens_factor, width_factor, constant;
    long long at(long long tokens_val, long long width_val) const { return tokens_factor * tokens_val + width_factor * width_val + constant; }
};

/// A product: its name, its kind, and its output's rows and columns and its sum's length at a model's size.
struct TunerProduct {
    const char* name;
    TunerKind kind;
    TunerSize rows, columns, sum_length;
};

static const TunerProduct TUNER_PRODUCTS[TUNER_PRODUCT_COUNT] = {
    {"attention_output_weight_grad", WEIGHT_GRAD_KIND, {0, 1, 0}, {0, 1, 0}, {1, 0, 0}},
};


/// The heuristic numbers of a setting at a size: squares, waves, the last wave's fill, steps, shared memory.
struct TunerAnalytic {
    double log_squares, waves, last_wave_fill, log_steps, shared_kilobytes, log_rows, log_columns, log_sum;
};

// ── the products ──────────────────────────────────────────────────────────────
int tuner_product_index(const std::string& name);
std::map<std::string, std::string> tuner_file_defines(int product_index);
int tuner_define_int(const std::map<std::string, std::string>& defines, const char* name, int fallback_val);
std::vector<TunerSetting> tuner_compiled_settings(int product_index);
std::vector<TunerSetting> tuner_all_settings(int product_index);
TunerSetting tuner_file_setting(int product_index);

// ── the roofline and the heuristic ────────────────────────────────────────────
double tuner_roofline_milliseconds(int product_index, double rows_val, double columns_val, double sum_length_val,
                                   double peak_bf16_tflops_val, double peak_gigabytes_val);
int tuner_threads(const TunerSetting& setting);
int tuner_blocks_launched(double rows_val, double columns_val, const TunerSetting& setting, int at_once_val);
TunerAnalytic tuner_analytic(double rows_val, double columns_val, double sum_length_val, const TunerSetting& setting, int launched_val);

// ══ the code, in the order of the list above ══════════════════════════════════

/// Gives a product's index in TUNER_PRODUCTS, or -1.
///
///   name   "qkv", "mlp_up_weight_grad", ...
inline int tuner_product_index(const std::string& name) {
    for (int product_index_val = 0; product_index_val < TUNER_PRODUCT_COUNT; product_index_val++)
        if (name == TUNER_PRODUCTS[product_index_val].name) return product_index_val;
    return -1;
}

/// Gives the #define values at the top of a product's kernel file, {name without the prefix: its text}.
///
///   product_index   in TUNER_PRODUCTS
inline std::map<std::string, std::string> tuner_file_defines(int product_index) {
    // Lines "#define QKV_8BIT_NAME value ...": the first of each name kept. Run from the repo's root.
    std::string prefix_val = std::string(TUNER_PRODUCTS[product_index].name) + "_8BIT_";
    std::transform(prefix_val.begin(), prefix_val.end(), prefix_val.begin(), ::toupper);
    std::string path_val = std::string(TUNER_KERNELS_FOLDER) + TUNER_PRODUCTS[product_index].name + "_8bit.cuh";
    std::ifstream kernel_file(path_val);
    if (!kernel_file) {
        fprintf(stderr, "error: cannot read %s (run from the repo's root)\n", path_val.c_str());
        exit(EXIT_FAILURE);
    }
    std::map<std::string, std::string> defines_map;
    std::string line_val;
    std::string start_val = "#define " + prefix_val;
    while (std::getline(kernel_file, line_val)) {
        if (line_val.compare(0, start_val.size(), start_val) != 0) continue;
        size_t name_end_val = line_val.find(' ', start_val.size());
        if (name_end_val == std::string::npos) continue;
        std::string name_val = line_val.substr(start_val.size(), name_end_val - start_val.size());
        size_t value_start_val = line_val.find_first_not_of(' ', name_end_val);
        if (value_start_val == std::string::npos) continue;
        size_t value_end_val = line_val.find(' ', value_start_val);
        std::string value_val = line_val.substr(value_start_val, value_end_val - value_start_val);
        while (!value_val.empty() && (value_val.front() == '(')) value_val.erase(0, 1);
        while (!value_val.empty() && (value_val.back() == ')' || value_val.back() == '\r')) value_val.pop_back();
        if (!defines_map.count(name_val)) defines_map[name_val] = value_val;
    }
    return defines_map;
}

/// Gives a define as an int: its number, 1 for a name (ONE_A_SQUARE, STREAM_K's name), or fallback_val if missing.
///
///   defines        tuner_file_defines'
///   name           the define without the prefix: "STAGES"
///   fallback_val   what a missing one gives
inline int tuner_define_int(const std::map<std::string, std::string>& defines, const char* name, int fallback_val) {
    auto found_val = defines.find(name);
    if (found_val == defines.end()) return fallback_val;
    char* end_ptr = nullptr;
    long number_val = strtol(found_val->second.c_str(), &end_ptr, 10);
    return end_ptr != found_val->second.c_str() && *end_ptr == '\0' ? (int)number_val : 1;
}

/// Gives every compiled setting of a product (the launch fields 0), as its collector instantiates them.
///
///   product_index   in TUNER_PRODUCTS
inline std::vector<TunerSetting> tuner_compiled_settings(int product_index) {
    // The grid, at the file's promotion and staged store: the squares the tune sweeps (1 or 2 warpgroups x 64 or 128
    // columns x 1 to 4 sets; mlp_up with promotion 0: 256 columns, 1 x 1 to 4 and 2 x 1 to 3, and ping-pong 2 x 128
    // or 256 x 2 to 4), each in clusters of 1 and 2 (ping-pong: 1), the producer's registers 24, 48 and the file's with
    // 2 warpgroups (with 1: the file's), every steps in flight up to stages - 1 (at most 3). Then the side settings, as
    // the tunes' part 4: at TUNER_SIDE_SQUARES in clusters of 1 and 2 (the file's registers, nothing in flight), every
    // other promotion, and (the weight_grads) every other staged store.
    std::map<std::string, std::string> defines = tuner_file_defines(product_index);
    int file_registers_val = tuner_define_int(defines, "PRODUCER_REGISTERS", 24);
    int file_promotion_val = tuner_define_int(defines, "PROMOTION_STEPS", 0);
    bool weight_grad_val = TUNER_PRODUCTS[product_index].kind == WEIGHT_GRAD_KIND;
    int staged_rows_val = weight_grad_val ? tuner_define_int(defines, "STAGED_ROWS", 0) : 0;
    int staged_padding_val = weight_grad_val ? tuner_define_int(defines, "STAGED_ROW_PADDING", 0) : 0;
    bool mlp_up_val = std::string(TUNER_PRODUCTS[product_index].name) == "mlp_up";
    std::vector<std::array<int, 4>> squares_list;          // row_groups, tile_columns, stages, pingpong
    for (int row_groups_val : {1, 2})
        for (int tile_columns_val : {64, 128})
            for (int stages_val = 1; stages_val <= 4; stages_val++) squares_list.push_back({row_groups_val, tile_columns_val, stages_val, 0});
    if (mlp_up_val && file_promotion_val == 0) {
        for (int stages_val = 1; stages_val <= 4; stages_val++) squares_list.push_back({1, 256, stages_val, 0});
        for (int stages_val = 1; stages_val <= 3; stages_val++) squares_list.push_back({2, 256, stages_val, 0});
        for (int tile_columns_val : {128, 256})
            for (int stages_val = 2; stages_val <= 4; stages_val++) squares_list.push_back({2, tile_columns_val, stages_val, 1});
    } else if (mlp_up_val) {
        for (int stages_val = 2; stages_val <= 4; stages_val++) squares_list.push_back({2, 128, stages_val, 1});
    }
    std::vector<TunerSetting> settings_list;
    for (const std::array<int, 4>& square_val : squares_list) {
        std::vector<int> clusters_list = square_val[3] ? std::vector<int>{1} : std::vector<int>{1, 2};
        std::set<int> registers_set = square_val[0] == 2 ? std::set<int>{24, 48, file_registers_val} : std::set<int>{file_registers_val};
        for (int cluster_val : clusters_list)
            for (int registers_val : registers_set)
                for (int in_flight_val = 0; in_flight_val <= std::min(3, square_val[2] - 1); in_flight_val++)
                    settings_list.push_back({square_val[0], square_val[1], square_val[2], cluster_val, registers_val, in_flight_val,
                                             square_val[3], file_promotion_val, staged_rows_val, staged_padding_val, 0, 0, 0, 0});
    }
    for (const int (&side_val)[3] : TUNER_SIDE_SQUARES)
        for (int cluster_val : {1, 2}) {
            for (int promotion_val : TUNER_PROMOTIONS)
                if (promotion_val != file_promotion_val)
                    settings_list.push_back({side_val[0], side_val[1], side_val[2], cluster_val, file_registers_val, 0, 0, promotion_val,
                                             staged_rows_val, staged_padding_val, 0, 0, 0, 0});
            if (weight_grad_val)
                for (int rows_val : TUNER_STAGED_ROWS)
                    for (int padding_val : TUNER_STAGED_PADDINGS)
                        if (rows_val != staged_rows_val || padding_val != staged_padding_val)
                            settings_list.push_back({side_val[0], side_val[1], side_val[2], cluster_val, file_registers_val, 0, 0,
                                                     file_promotion_val, rows_val, padding_val, 0, 0, 0, 0});
        }
    return settings_list;
}

/// Gives every setting of a product: each compiled one with each of its launches, in the collector's order.
///
///   product_index   in TUNER_PRODUCTS
inline std::vector<TunerSetting> tuner_all_settings(int product_index) {
    // A side setting: the file's launch only (a weight_grad: the file's order, as many blocks as fit at once, splits
    // 0, 1, 2, 4, 8, or for a staged store 2, 4, 8; the others: the file's order, as many blocks as fit at once). The
    // grid: the weight_grads at block orders 1, 4, 16 and the file's x blocks (as many as fit at once, twice that, one
    // a square) x splits 0 (the rule), 1, 2, 4, 8, and stream-K with clusters of 1, the file's sum threads; then at the
    // file's order and as many blocks as fit at once, splits 0, 2, 4, 8 x every other sum's block size. The others:
    // block orders 1, 4, 16, 64 x the three block counts (ping-pong: as many as fit at once).
    std::map<std::string, std::string> defines = tuner_file_defines(product_index);
    bool weight_grad_val = TUNER_PRODUCTS[product_index].kind == WEIGHT_GRAD_KIND;
    int file_block_rows_val = tuner_define_int(defines, "BLOCK_ROWS_PER_GROUP", 1);
    int file_promotion_val = tuner_define_int(defines, "PROMOTION_STEPS", 0);
    int file_sum_threads_val = weight_grad_val ? tuner_define_int(defines, "SPLITS_SUM_THREADS_PER_BLOCK", 256) : 0;
    int file_staged_rows_val = weight_grad_val ? tuner_define_int(defines, "STAGED_ROWS", 0) : 0;
    int file_staged_padding_val = weight_grad_val ? tuner_define_int(defines, "STAGED_ROW_PADDING", 0) : 0;
    std::set<int> block_rows_set = {1, 4, 16};
    if (weight_grad_val) block_rows_set.insert(file_block_rows_val);
    std::vector<TunerSetting> settings_list;
    auto add_val = [&](const TunerSetting& compiled_val, int block_rows_val, int blocks_val, int splits_val, int sum_threads_val) {
        TunerSetting setting_val = compiled_val;
        setting_val[BLOCK_ROWS_FIELD] = block_rows_val, setting_val[BLOCKS_FIELD] = blocks_val;
        setting_val[SPLITS_FIELD] = splits_val, setting_val[SUM_THREADS_FIELD] = sum_threads_val;
        settings_list.push_back(setting_val);
    };
    for (const TunerSetting& compiled_val : tuner_compiled_settings(product_index)) {
        bool staged_side_val = weight_grad_val && (compiled_val[STAGED_ROWS_FIELD] != file_staged_rows_val ||
                                                   compiled_val[STAGED_ROW_PADDING_FIELD] != file_staged_padding_val);
        if (compiled_val[PROMOTION_STEPS_FIELD] != file_promotion_val || staged_side_val) {
            if (!weight_grad_val) add_val(compiled_val, file_block_rows_val, 0, 1, 0);
            else
                for (int splits_val : {0, 1, 2, 4, 8})
                    if (!(staged_side_val && splits_val < 2)) add_val(compiled_val, file_block_rows_val, 0, splits_val, file_sum_threads_val);
            continue;
        }
        if (weight_grad_val) {
            for (int block_rows_val : block_rows_set) {
                for (int blocks_val : {0, TUNER_BLOCKS_TWICE, TUNER_ONE_A_SQUARE})
                    for (int splits_val : {0, 1, 2, 4, 8}) add_val(compiled_val, block_rows_val, blocks_val, splits_val, file_sum_threads_val);
                if (compiled_val[CLUSTER_FIELD] == 1) add_val(compiled_val, block_rows_val, 0, TUNER_STREAM_K, file_sum_threads_val);
            }
            for (int splits_val : {0, 2, 4, 8})
                for (int sum_threads_val : TUNER_SUM_THREADS)
                    if (sum_threads_val != file_sum_threads_val) add_val(compiled_val, file_block_rows_val, 0, splits_val, sum_threads_val);
        } else {
            for (int block_rows_val : {1, 4, 16, 64})
                for (int blocks_val : {0, TUNER_BLOCKS_TWICE, TUNER_ONE_A_SQUARE})
                    if (!(compiled_val[PINGPONG_FIELD] && blocks_val)) add_val(compiled_val, block_rows_val, blocks_val, 1, 0);
        }
    }
    return settings_list;
}

/// Gives the setting the product's kernel file uses today.
///
///   product_index   in TUNER_PRODUCTS
inline TunerSetting tuner_file_setting(int product_index) {
    std::map<std::string, std::string> defines = tuner_file_defines(product_index);
    bool weight_grad_val = TUNER_PRODUCTS[product_index].kind == WEIGHT_GRAD_KIND;
    std::string splits_val = defines.count("SPLITS") ? defines["SPLITS"] : "1";
    int splits_number_val = splits_val.find("STREAM_K") != std::string::npos ? TUNER_STREAM_K : atoi(splits_val.c_str());
    std::string blocks_text_val = defines.count("BLOCKS") ? defines["BLOCKS"] : "0";
    int blocks_val = blocks_text_val == "0" ? 0 : blocks_text_val.find("ONE_A_SQUARE") != std::string::npos ? TUNER_ONE_A_SQUARE
                                                                                                          : atoi(blocks_text_val.c_str());
    return {tuner_define_int(defines, "ROW_GROUPS", 2), tuner_define_int(defines, "COLUMNS", 128), tuner_define_int(defines, "STAGES", 4),
            tuner_define_int(defines, "CLUSTER", 1), tuner_define_int(defines, "PRODUCER_REGISTERS", 24),
            tuner_define_int(defines, "IN_FLIGHT", 0), tuner_define_int(defines, "PINGPONG", 0), tuner_define_int(defines, "PROMOTION_STEPS", 0),
            weight_grad_val ? tuner_define_int(defines, "STAGED_ROWS", 0) : 0,
            weight_grad_val ? tuner_define_int(defines, "STAGED_ROW_PADDING", 0) : 0, tuner_define_int(defines, "BLOCK_ROWS_PER_GROUP", 1),
            blocks_val, splits_number_val, weight_grad_val ? tuner_define_int(defines, "SPLITS_SUM_THREADS_PER_BLOCK", 256) : 0};
}

// ── the roofline and the heuristic ────────────────────────────────────────────

/// Gives the least time a product can take on a GPU: its FP8 multiply-adds at the FP8 peak (twice bfloat16's) or its
/// bytes at the memory's peak, whichever is longer.
///
///   product_index                   in TUNER_PRODUCTS
///   rows_val, columns_val           its output's
///   sum_length_val                  its sum's
///   peak_bf16_tflops_val            the GPU's bfloat16 tensor-core peak
///   peak_gigabytes_val              the GPU's memory peak, GB/s
inline double tuner_roofline_milliseconds(int product_index, double rows_val, double columns_val, double sum_length_val,
                                          double peak_bf16_tflops_val, double peak_gigabytes_val) {
    // Bytes: both sides in E4M3 read once, the bfloat16 output written; GELU's input and output both written
    // (mlp_up), GELU's input read (mlp_down_input_grad), the old weight_grad read (the weight_grads).
    TunerKind kind_val = TUNER_PRODUCTS[product_index].kind;
    double flops_val = 2.0 * rows_val * columns_val * sum_length_val;
    double output_bytes_val = rows_val * columns_val * TUNER_BF16_BYTES;
    double moved_bytes_val = (rows_val + columns_val) * sum_length_val * TUNER_FP8_BYTES + output_bytes_val;
    if (kind_val == FORWARD_GELU_KIND || kind_val == INPUT_GRAD_GELU_KIND || kind_val == WEIGHT_GRAD_KIND) moved_bytes_val += output_bytes_val;
    double compute_seconds_val = flops_val / (2.0 * peak_bf16_tflops_val * 1e12);
    double memory_seconds_val = moved_bytes_val / (peak_gigabytes_val * 1e9);
    return 1e3 * std::max(compute_seconds_val, memory_seconds_val);
}

/// Gives a setting's threads a block: the producer's warpgroup and row_groups consumers', 128 threads each.
///
///   setting   the setting
inline int tuner_threads(const TunerSetting& setting) { return (1 + setting[ROW_GROUPS_FIELD]) * TUNER_WARPGROUP_THREADS; }

/// Gives the blocks a setting launches, as the kernel's _at works them out: the asked (or at once) in whole clusters,
/// at least one, at most one a unit (the squares x the splits; the rule's count: 1 here), every block for stream-K.
///
///   rows_val, columns_val   the product's output
///   setting                 the setting
///   at_once_val             its compiled setting's blocks at once on the GPU (the collector's blocks_at_once)
inline int tuner_blocks_launched(double rows_val, double columns_val, const TunerSetting& setting, int at_once_val) {
    double cluster_val = setting[CLUSTER_FIELD];
    double units_val = std::ceil(columns_val / setting[TILE_COLUMNS_FIELD]) *
                       std::ceil(rows_val / (cluster_val * setting[ROW_GROUPS_FIELD] * TUNER_WGMMA_ROWS)) *
                       (setting[SPLITS_FIELD] > 1 ? setting[SPLITS_FIELD] : 1);
    int blocks_val = setting[BLOCKS_FIELD];
    double asked_val = blocks_val == TUNER_ONE_A_SQUARE ? units_val * cluster_val : blocks_val == 0 ? at_once_val : (double)blocks_val * at_once_val;
    double clusters_val = std::max(1.0, std::floor(asked_val / cluster_val));
    if (setting[SPLITS_FIELD] != TUNER_STREAM_K) clusters_val = std::min(clusters_val, units_val);
    return (int)(clusters_val * cluster_val);
}

/// Gives what a GEMM heuristic reads off a setting at a size (nvMatmulHeuristics' kind).
///
///   rows_val, columns_val, sum_length_val   the product's
///   setting                                 the setting
///   launched_val                            the blocks it launches (tuner_blocks_launched)
inline TunerAnalytic tuner_analytic(double rows_val, double columns_val, double sum_length_val, const TunerSetting& setting,
                                    int launched_val) {
    // Squares: 64-row warpgroups x tile columns (ping-pong: two 64-row squares a block, the same rows), times the
    // splits (the rule's and stream-K's count is chosen at launch: 1 here); waves over the blocks launched; the last
    // wave's fill; steps of the sum a piece walks; the tiles' shared memory.
    int splits_val = setting[SPLITS_FIELD];
    double pieces_val = splits_val == 0 || splits_val == TUNER_STREAM_K ? 1.0 : splits_val;
    double square_rows_val = setting[ROW_GROUPS_FIELD] * TUNER_WGMMA_ROWS;
    double squares_val = std::ceil(rows_val / square_rows_val) * std::ceil(columns_val / setting[TILE_COLUMNS_FIELD]) * pieces_val;
    double slots_val = std::max(launched_val, 1);
    double waves_val = squares_val / slots_val;
    double steps_val = std::ceil(sum_length_val / TUNER_BLOCK_K) / pieces_val;
    double tile_bytes_val = setting[STAGES_FIELD] * (square_rows_val + setting[TILE_COLUMNS_FIELD]) * TUNER_BLOCK_K;
    return {std::log2(squares_val), std::min(waves_val, 64.0), squares_val / (std::ceil(waves_val) * slots_val),
            std::log2(std::max(steps_val, 1.0)), tile_bytes_val / 1024.0, std::log2(rows_val), std::log2(columns_val),
            std::log2(sum_length_val)};
}

#endif // SPACE_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH
