// model_attention_output_weight_grad.cuh — attention_output_weight_grad_8bit's own tuner (cuda/kernels/prod/attention_output_weight_grad_8bit.cuh): its learned cost model, a small
// transformer in 8 bits (FP8 E4M3) on an H100's tensor cores, as main's model_8bit.cuh: every product (linear_8bit,
// gelu_8bit) and attention (tuner_8bit.cuh's, query, key and value in E4M3) in 8 bits, params, grads and activations bfloat16; its settings' fields
// (dictionary.json beside it) and numbers as a set of tokens (no order, no padding, no mask), blocks of attention over
// every token, the last (summary) token read out as the predicted
// log share of the roofline; trained only on its timings to rank each group of its settings, Muon (muon_8bit.cuh) on
// the matrices and 8-bit AdamW on the rest, as Muon8bit; saved beside it (model.bin).
//
//     tensor                                 type in memory                 shape
//     categorical                            int                            {B, C}: C, the kernel's dictionary's fields
//     numeric                                float                          {B, N}
//     encoded, block outputs, ln, residual   bfloat16                       {B, T, D}
//     qkv                                    bfloat16                       {B, T, 3D}
//     query, key, value                      E4M3, a float scale a row      {B, NH, T, HS}, {B, NH, T}
//     attention probs                        float                          {B, NH, T, T}
//     mlp_up_output, gelu_output             bfloat16                       {B, T, 4D}
//     each product's two sides               E4M3, a float scale a row      Linear8bitScratch's
//     summary, lnf_output                    bfloat16                       {B, 1, D}
//     readout_input, readout_hidden          bfloat16                       {B, D}
//     scores, scores_grad, labels            float                          {B}
//     mean, rstd                             float                          {B, T}, {B, 1}

#ifndef MODEL_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH
#define MODEL_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH

#define TUNER_KERNEL "attention_output_weight_grad"                     // the kernel this model tunes
#define TUNER_KERNEL_FOLDER "cuda/tuners/attention_output_weight_grad/"   // its dictionary.json and model.bin, from the repo's root
#define TUNER_KERNEL_FIELDS 14                     // its dictionary's fields, the model's categorical tokens: dictionary.json's, checked

#include <cmath>
#include <vector>
#include "../../common/tensor.cuh"
#include "../../common/tensor_buffer.cuh"                 // TensorBuffer: the params and grads in one allocation each
#include "../../kernels/gelu_8bit.cuh"                // the MLP's and the readout's linear with GELU in one 8-bit product
#include "../../kernels/grad_norm.cuh"
#include "../../kernels/layer_norm.cuh"
#include "../../kernels/linear_8bit.cuh"              // the other linears: each product's two sides rounded to E4M3
#include "../../kernels/residual.cuh"
#include "../../kernels/muon_8bit.cuh"                // muon_update_8bit, and through it adamw_update_8bit
#include "../../kernels/tuner_8bit.cuh"               // the encoder, the summary, the score head, the ranking loss

#define TUNER_EMBED_DIM 128          // D: a token's values
#define TUNER_NUM_HEADS 1            // NH: one head of ATTENTION_8BIT_HEAD_SIZE (128), the head main's 8-bit rounding takes
#define TUNER_NUM_LAYERS 3
#define TUNER_NUMERIC_FIELDS 16      // N: the size, the GPU, blocks at once and launched, the heuristic, the roofline
#define TUNER_INIT_STD 0.02f         // the embeddings' and matrices' starting spread, as GPT-2's
#define TUNER_SCORE_BIAS_VALUES 8    // the score's bias: value 0 used, 8 so every tensor after it (the grads' buffer too) starts on 16 bytes

static_assert(TUNER_EMBED_DIM / TUNER_NUM_HEADS == ATTENTION_8BIT_HEAD_SIZE, "the attention: heads of ATTENTION_8BIT_HEAD_SIZE");

/// The model's shape: its kernel's dictionary, each categorical field's values (index 0: a value never seen).
struct TunerConfig {
    std::vector<int> vocabulary_sizes;       // C of them, the kernel's dictionary's fields: each field's values, not counting 0
    size_t value_rows() const;               // value_table's rows: every field's values + 1
    int categorical_count() const { return (int)vocabulary_sizes.size(); }                                   // C
    int seq_len() const { return categorical_count() + TUNER_NUMERIC_FIELDS + 1; }                        // T: the set and the summary
    void check() const;                      // stops unless C fits the attention and TunerFieldOffsets
};

/// One block's params (or their grads): the same as model_bf16's BlockParams, every linear with a bias.
struct TunerBlockParams {
    Tensor qkv_weight, attention_out_weight, mlp_up_weight, mlp_down_weight;              // Muon's
    Tensor ln1_weight, ln1_bias, qkv_bias, attention_out_bias, ln2_weight, ln2_bias, mlp_up_bias, mlp_down_bias;
};

/// Every param (or grad) of the model, as views of one buffer group.
struct TunerParams {
    // ── the embeddings: AdamW, decayed ──
    Tensor value_table;                      // {value_rows, D}
    Tensor numeric_directions;               // {N, D}: each number's direction
    Tensor summary_token;                    // {1, D}
    // ── the matrices: Muon ──
    std::vector<TunerBlockParams> blocks;
    Tensor readout_weight;                   // {D, D}: the readout's linear, before its GELU
    // ── the 1-D tensors: AdamW, not decayed ──
    Tensor lnf_weight, lnf_bias;             // {D}
    Tensor readout_bias;                     // {D}
    Tensor score_weight;                     // {D}
    Tensor score_bias;                       // {TUNER_SCORE_BIAS_VALUES}

    static std::vector<Shape> shapes(const TunerConfig& config);   // embeddings, then matrices, then 1-D tensors
    static TunerParams of(const TensorBuffer& buffer, int group, const TunerConfig& config);
    static int first_matrix_index();         // the first of Muon's matrices
    static int matrix_count();               // Muon's matrices: 4 a block and the readout's
};

/// What a forward keeps for the backward, and the scratch, for B settings.
struct TunerActivations {
    size_t batch_size;
    Tensor categorical, numeric;             // {B, C} int, {B, N} float: the inputs, copied in
    Tensor encoded;                          // {B, T, D}
    std::vector<Tensor> block_outputs, ln1_output, ln1_mean, ln1_rstd, attention_output, residual2, ln2_output, ln2_mean,
        ln2_rstd, mlp_up_output, gelu_output;                            // one per layer, as model_8bit's
    std::vector<Tensor> query_8bit, key_8bit, value_8bit;               // {B, NH, T, HS} E4M3: attention's, kept for its backward
    std::vector<Tensor> query_scales, key_scales, value_scales;         // {B, NH, T}: a scale a head row
    std::vector<Tensor> attention_probs;                                // {B, NH, T, T} float: the softmax, for the backward
    Tensor summary, lnf_output, lnf_mean, lnf_rstd;                      // {B, 1, D}, {B, 1}
    Tensor readout_input, readout_hidden;                                // {B, D}
    Tensor scores, scores_grad;                                          // {B} float
    // ── scratch, shared by the layers ──
    Tensor qkv_scratch;                      // {B, T, 3D}: the qkv linear's output, attention rounds it into the layer's 8-bit copies
    Tensor branch_output_scratch, residual2_grad_scratch, branch_output_grad_scratch, ln_output_grad_scratch,
        attention_output_grad_scratch, mlp_up_output_grad_scratch, qkv_grad_scratch;
    // each linear's 8-bit copies, one set a shape, shared by the layers (only used inside a call)
    Linear8bitScratch qkv_linear, attention_out_linear, mlp_up_linear, mlp_down_linear, readout_linear;
    Tensor residual_grads_scratch[2];        // {B, T, D}: a block's output_grad and input_grad, in turns
    Tensor summary_grad, lnf_output_grad, readout_input_grad;            // {B, 1, D}, {B, D}, {B, D}

    TunerActivations(size_t batch_size_val, const TunerConfig& config);
};

/// The optimizers' settings: AdamW for the embeddings and the 1-D tensors, Muon for the matrices.
struct TunerOptimizerConfig {
    float learning_rate = 1e-3f;             // AdamW's, at the schedule's peak
    float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f;
    float weight_decay = 0.01f;              // AdamW's, on the embeddings only
    float max_norm = 1.0f;                   // every gradient clipped to this norm together
    MuonConfig muon;                         // muon_8bit.cuh's: learning rate 0.02, momentum 0.95, Nesterov, 5 steps
};

/// The model's params and grads (bfloat16), a float master, 8-bit AdamW states and Muon's 8-bit momentum.
class TunerOptimizer {
public:
    TunerOptimizer(const TunerConfig& config, const TunerOptimizerConfig& optimizer_config);
    void initialize(uint64_t seed_val);                 // the starting values: normal(0, 0.02), LayerNorm weights 1, the rest 0
    void zero_grads() const;                            // every grad 0, before a step's backward
    float step(int t, float schedule_val);              // one update, the learning rates x schedule_val; gives the grad norm
    const TunerParams& params() const { return params_; }
    const TunerParams& grads() const { return grads_; }
    const Tensor& master() const { return master_; }    // every param, float, in shapes()' order
    void load_master(const std::vector<float>& values_list);   // a saved master, and the params rounded from it

private:
    TunerConfig config_;
    TunerOptimizerConfig optimizer_config_;
    TensorBuffer model_buffer_;                         // bfloat16: params, grads
    int params_group_index_, grads_group_index_;
    TunerParams params_, grads_;
    Tensor master_;                                     // float, every param
    size_t embeddings_count_, matrices_count_, vectors_count_;
    Tensor embeddings_m_bytes_, embeddings_m_scales_, embeddings_sqrt_v_bytes_, embeddings_sqrt_v_scales_;
    Tensor vectors_m_bytes_, vectors_m_scales_, vectors_sqrt_v_bytes_, vectors_sqrt_v_scales_;
    Tensor muon_m_bytes_, muon_m_scales_;
    Muon8bitScratch muon_scratch_;
    Tensor grad_norm_, grad_norm_block_sums_;
};

// ── the model ─────────────────────────────────────────────────────────────────
void tuner_block_forward(const Tensor& output, const Tensor& input, const TunerBlockParams& params,
                         const TunerActivations& activations, size_t layer);
void tuner_block_backward(const Tensor& input_grad, const TunerBlockParams& param_grads, const Tensor& output_grad,
                          const Tensor& input, const TunerBlockParams& params, const TunerActivations& activations, size_t layer);
void tuner_forward(const TunerActivations& activations, const TunerParams& params, const TunerConfig& config);
void tuner_backward(const TunerParams& param_grads, const TunerActivations& activations, const TunerParams& params,
                    const TunerConfig& config);
TunerFieldOffsets tuner_field_offsets(const TunerConfig& config);

// ══ the code, in the order of the lists above ══════════════════════════════════

/// Gives value_table's rows: each field's values and its unseen 0.
inline size_t TunerConfig::value_rows() const {
    size_t rows_val = 0;
    for (int size_val : vocabulary_sizes) rows_val += (size_t)size_val + 1;
    return rows_val;
}

/// Stops with a message unless the dictionary's fields fit: C + N tokens and the summary at most TUNER_ATTENTION_MAX_TOKENS,
/// C at most TUNER_MAX_CATEGORICAL_FIELDS.
inline void TunerConfig::check() const {
    if (seq_len() > TUNER_ATTENTION_MAX_TOKENS || categorical_count() > TUNER_MAX_CATEGORICAL_FIELDS || categorical_count() < 1) {
        fprintf(stderr, "error: a tuner's dictionary needs 1 to %d fields, and with the %d numbers and the summary at most %d tokens; got %d\n",
                TUNER_MAX_CATEGORICAL_FIELDS, TUNER_NUMERIC_FIELDS, TUNER_ATTENTION_MAX_TOKENS, categorical_count());
        exit(EXIT_FAILURE);
    }
}

// ── the params ────────────────────────────────────────────────────────────────

/// Gives every param's shape: the 3 embeddings, the 4 x layers + 1 matrices, then the 1-D tensors.
///
///   config   the vocabularies
inline std::vector<Shape> TunerParams::shapes(const TunerConfig& config) {
    size_t D = TUNER_EMBED_DIM;
    std::vector<Shape> shapes_list = {{config.value_rows(), D}, {(size_t)TUNER_NUMERIC_FIELDS, D}, {1, D}};
    for (int l = 0; l < TUNER_NUM_LAYERS; l++) {
        shapes_list.push_back({3 * D, D}), shapes_list.push_back({D, D});
        shapes_list.push_back({4 * D, D}), shapes_list.push_back({D, 4 * D});
    }
    shapes_list.push_back({D, D});
    for (int l = 0; l < TUNER_NUM_LAYERS; l++) {
        shapes_list.push_back({D}), shapes_list.push_back({D}), shapes_list.push_back({3 * D}), shapes_list.push_back({D});
        shapes_list.push_back({D}), shapes_list.push_back({D}), shapes_list.push_back({4 * D}), shapes_list.push_back({D});
    }
    shapes_list.push_back({D}), shapes_list.push_back({D}), shapes_list.push_back({D}), shapes_list.push_back({D});
    shapes_list.push_back({(size_t)TUNER_SCORE_BIAS_VALUES});
    return shapes_list;
}

/// Gives the first of Muon's matrices: after the 3 embeddings.
inline int TunerParams::first_matrix_index() { return 3; }

/// Gives Muon's matrices: qkv, attention_out, mlp_up, mlp_down a block, and the readout's.
inline int TunerParams::matrix_count() { return 4 * TUNER_NUM_LAYERS + 1; }

/// Gives the params (or grads) as views of a buffer's group, in shapes()' order.
///
///   buffer   the bfloat16 buffer
///   group    its params' or grads' group
///   config   the vocabularies
inline TunerParams TunerParams::of(const TensorBuffer& buffer, int group, const TunerConfig& config) {
    (void)config;
    TunerParams params;
    int k = 0;
    params.value_table = buffer.tensor(group, k++), params.numeric_directions = buffer.tensor(group, k++);
    params.summary_token = buffer.tensor(group, k++);
    params.blocks.resize(TUNER_NUM_LAYERS);
    for (TunerBlockParams& block : params.blocks) {
        block.qkv_weight = buffer.tensor(group, k++), block.attention_out_weight = buffer.tensor(group, k++);
        block.mlp_up_weight = buffer.tensor(group, k++), block.mlp_down_weight = buffer.tensor(group, k++);
    }
    params.readout_weight = buffer.tensor(group, k++);
    for (TunerBlockParams& block : params.blocks) {
        block.ln1_weight = buffer.tensor(group, k++), block.ln1_bias = buffer.tensor(group, k++);
        block.qkv_bias = buffer.tensor(group, k++), block.attention_out_bias = buffer.tensor(group, k++);
        block.ln2_weight = buffer.tensor(group, k++), block.ln2_bias = buffer.tensor(group, k++);
        block.mlp_up_bias = buffer.tensor(group, k++), block.mlp_down_bias = buffer.tensor(group, k++);
    }
    params.lnf_weight = buffer.tensor(group, k++), params.lnf_bias = buffer.tensor(group, k++);
    params.readout_bias = buffer.tensor(group, k++), params.score_weight = buffer.tensor(group, k++);
    params.score_bias = buffer.tensor(group, k++);
    return params;
}

// ── the activations ───────────────────────────────────────────────────────────

/// Makes the activations and scratch for batch_size_val settings, all 0.
///
///   batch_size_val   B: settings a forward takes
///   config           the kernel's dictionary: its C fields
inline TunerActivations::TunerActivations(size_t batch_size_val, const TunerConfig& config) : batch_size(batch_size_val) {
    size_t B = batch_size_val, T = (size_t)config.seq_len(), D = TUNER_EMBED_DIM, NH = TUNER_NUM_HEADS;
    DType bf16 = DType::BFloat16;
    config.check();
    categorical = Tensor::zeros({B, (size_t)config.categorical_count()}, DType::Int32);
    numeric = Tensor::zeros({B, (size_t)TUNER_NUMERIC_FIELDS});
    encoded = Tensor::zeros({B, T, D}, bf16);
    for (int l = 0; l < TUNER_NUM_LAYERS; l++) {
        block_outputs.push_back(Tensor::zeros({B, T, D}, bf16));
        ln1_output.push_back(Tensor::zeros({B, T, D}, bf16));
        ln1_mean.push_back(Tensor::zeros({B, T})), ln1_rstd.push_back(Tensor::zeros({B, T}));
        query_8bit.push_back(Tensor::zeros({B, NH, T, D / NH}, DType::E4M3));
        key_8bit.push_back(Tensor::zeros({B, NH, T, D / NH}, DType::E4M3));
        value_8bit.push_back(Tensor::zeros({B, NH, T, D / NH}, DType::E4M3));
        query_scales.push_back(Tensor::zeros({B, NH, T})), key_scales.push_back(Tensor::zeros({B, NH, T}));
        value_scales.push_back(Tensor::zeros({B, NH, T})), attention_probs.push_back(Tensor::zeros({B, NH, T, T}));
        attention_output.push_back(Tensor::zeros({B, T, D}, bf16));
        residual2.push_back(Tensor::zeros({B, T, D}, bf16));
        ln2_output.push_back(Tensor::zeros({B, T, D}, bf16));
        ln2_mean.push_back(Tensor::zeros({B, T})), ln2_rstd.push_back(Tensor::zeros({B, T}));
        mlp_up_output.push_back(Tensor::zeros({B, T, 4 * D}, bf16));
        gelu_output.push_back(Tensor::zeros({B, T, 4 * D}, bf16));
    }
    summary = Tensor::zeros({B, 1, D}, bf16), lnf_output = Tensor::zeros({B, 1, D}, bf16);
    lnf_mean = Tensor::zeros({B, 1}), lnf_rstd = Tensor::zeros({B, 1});
    readout_input = Tensor::zeros({B, D}, bf16), readout_hidden = Tensor::zeros({B, D}, bf16);
    scores = Tensor::zeros({B}), scores_grad = Tensor::zeros({B});
    branch_output_scratch = Tensor::zeros({B, T, D}, bf16);
    residual2_grad_scratch = Tensor::zeros({B, T, D}, bf16), branch_output_grad_scratch = Tensor::zeros({B, T, D}, bf16);
    ln_output_grad_scratch = Tensor::zeros({B, T, D}, bf16), attention_output_grad_scratch = Tensor::zeros({B, T, D}, bf16);
    mlp_up_output_grad_scratch = Tensor::zeros({B, T, 4 * D}, bf16), qkv_grad_scratch = Tensor::zeros({B, T, 3 * D}, bf16);
    qkv_scratch = Tensor::zeros({B, T, 3 * D}, bf16);
    qkv_linear = Linear8bitScratch(B * T, D, 3 * D), attention_out_linear = Linear8bitScratch(B * T, D, D);
    mlp_up_linear = Linear8bitScratch(B * T, D, 4 * D), mlp_down_linear = Linear8bitScratch(B * T, 4 * D, D);
    readout_linear = Linear8bitScratch(B, D, D);
    residual_grads_scratch[0] = Tensor::zeros({B, T, D}, bf16), residual_grads_scratch[1] = Tensor::zeros({B, T, D}, bf16);
    summary_grad = Tensor::zeros({B, 1, D}, bf16), lnf_output_grad = Tensor::zeros({B, D}, bf16);
    readout_input_grad = Tensor::zeros({B, D}, bf16);
}

// ── the optimizer ─────────────────────────────────────────────────────────────

/// Makes the params, grads, master and every optimizer state, all 0.
///
///   config             the vocabularies
///   optimizer_config   the learning rates and the rest
inline TunerOptimizer::TunerOptimizer(const TunerConfig& config, const TunerOptimizerConfig& optimizer_config)
    : config_(config), optimizer_config_(optimizer_config) {
    // The params lie embeddings | matrices | 1-D tensors (shapes()), so each AdamW part is one run of values and
    // Muon goes a matrix at a time, as Muon8bit; every part a whole number of float4s, every matrix of
    // ADAMW_VALUES_PER_SCALE values (Muon's momentum scale groups).
    std::vector<Shape> shapes_list = TunerParams::shapes(config);
    params_group_index_ = model_buffer_.add_many(shapes_list);
    grads_group_index_ = model_buffer_.add_many(shapes_list);
    model_buffer_.allocate(DType::BFloat16);
    params_ = TunerParams::of(model_buffer_, params_group_index_, config);
    grads_ = TunerParams::of(model_buffer_, grads_group_index_, config);
    embeddings_count_ = matrices_count_ = vectors_count_ = 0;
    size_t largest_count_val = 0, largest_short_val = 0;
    int first_matrix_val = TunerParams::first_matrix_index(), end_matrix_val = first_matrix_val + TunerParams::matrix_count();
    for (int k = 0; k < (int)shapes_list.size(); k++) {
        size_t count_val = 1;
        for (size_t size_val : shapes_list[k]) count_val *= size_val;
        if (k < first_matrix_val) embeddings_count_ += count_val;
        else if (k < end_matrix_val) {
            matrices_count_ += count_val;
            largest_count_val = std::max(largest_count_val, count_val);
            largest_short_val = std::max(largest_short_val, std::min(shapes_list[k][0], shapes_list[k][1]));
        } else vectors_count_ += count_val;
    }
    master_ = Tensor::zeros({embeddings_count_ + matrices_count_ + vectors_count_});
    auto bytes_val = [](size_t count_val) { return Tensor::zeros({count_val}, DType::E4M3); };
    auto scales_val = [](size_t count_val) { return Tensor::zeros({CEIL_DIV(count_val, (size_t)ADAMW_VALUES_PER_SCALE)}); };
    embeddings_m_bytes_ = bytes_val(embeddings_count_), embeddings_m_scales_ = scales_val(embeddings_count_);
    embeddings_sqrt_v_bytes_ = bytes_val(embeddings_count_), embeddings_sqrt_v_scales_ = scales_val(embeddings_count_);
    vectors_m_bytes_ = bytes_val(vectors_count_), vectors_m_scales_ = scales_val(vectors_count_);
    vectors_sqrt_v_bytes_ = bytes_val(vectors_count_), vectors_sqrt_v_scales_ = scales_val(vectors_count_);
    muon_m_bytes_ = bytes_val(matrices_count_), muon_m_scales_ = scales_val(matrices_count_);
    muon_scratch_ = Muon8bitScratch(largest_count_val, largest_short_val);
    grad_norm_ = Tensor::zeros({1});
    grad_norm_block_sums_ = Tensor::zeros({2, (size_t)GRAD_NORM_BF16_BLOCKS});
}

/// Sets the starting values and copies them into the master: embeddings and matrices normal(0, TUNER_INIT_STD),
/// LayerNorm weights 1, the biases 0, the score's weight normal(0, TUNER_INIT_STD).
///
///   seed_val   the random numbers' seed
inline void TunerOptimizer::initialize(uint64_t seed_val) {
    Tensor::manual_seed(seed_val);
    model_buffer_.group(params_group_index_).zero_();
    for (const Tensor* tensor_ptr : {&params_.value_table, &params_.numeric_directions, &params_.summary_token,
                                     &params_.readout_weight, &params_.score_weight})
        tensor_ptr->normal_(0.0f, TUNER_INIT_STD);
    for (const TunerBlockParams& block : params_.blocks) {
        for (const Tensor* tensor_ptr : {&block.qkv_weight, &block.attention_out_weight, &block.mlp_up_weight, &block.mlp_down_weight})
            tensor_ptr->normal_(0.0f, TUNER_INIT_STD);
        block.ln1_weight.fill_(1.0), block.ln2_weight.fill_(1.0);
    }
    params_.lnf_weight.fill_(1.0);
    master_.copy_(model_buffer_.group(params_group_index_));      // exact: every bfloat16 is a float
}

/// Sets every grad to 0: the backward adds onto the matrices' and biases' grads.
inline void TunerOptimizer::zero_grads() const { model_buffer_.group(grads_group_index_).zero_(); }

/// Does step t: the grads' norm, AdamW on the embeddings (decayed) and the 1-D tensors, Muon on each matrix.
///
///   t              the step number: 1, 2, 3, ...
///   schedule_val   the learning rates' share this step: the warmup and the decay
inline float TunerOptimizer::step(int t, float schedule_val) {
    // As Muon8bit::update: grad_norm is every gradient's, so the three parts clip alike.
    GradNormBf16(grad_norm_block_sums_).compute(model_buffer_.group(grads_group_index_), grad_norm_);
    nv_bfloat16* params_ptr = model_buffer_.group(params_group_index_).data_ptr<nv_bfloat16>();
    nv_bfloat16* grads_ptr = model_buffer_.group(grads_group_index_).data_ptr<nv_bfloat16>();
    float* master_ptr = master_.data();
    const TunerOptimizerConfig& c = optimizer_config_;
    float learning_rate_val = c.learning_rate * schedule_val;
    // 1. AdamW: the embeddings, decayed
    adamw_update_8bit(params_ptr, grads_ptr, embeddings_m_bytes_.data_ptr<__nv_fp8_e4m3>(), embeddings_m_scales_.data(),
                      embeddings_sqrt_v_bytes_.data_ptr<__nv_fp8_e4m3>(), embeddings_sqrt_v_scales_.data(), embeddings_count_,
                      embeddings_count_, grad_norm_.data(), c.max_norm, learning_rate_val, c.beta1, c.beta2, c.eps,
                      c.weight_decay, t, master_ptr);
    // 2. AdamW: the 1-D tensors, none decayed
    size_t vectors_start_val = embeddings_count_ + matrices_count_;
    adamw_update_8bit(params_ptr + vectors_start_val, grads_ptr + vectors_start_val, vectors_m_bytes_.data_ptr<__nv_fp8_e4m3>(),
                      vectors_m_scales_.data(), vectors_sqrt_v_bytes_.data_ptr<__nv_fp8_e4m3>(), vectors_sqrt_v_scales_.data(),
                      vectors_count_, 0, grad_norm_.data(), c.max_norm, learning_rate_val, c.beta1, c.beta2, c.eps,
                      c.weight_decay, t, master_ptr + vectors_start_val);
    // 3. Muon: each matrix, its own run of momentum
    float muon_learning_rate_val = c.muon.learning_rate * schedule_val;
    int first_matrix_val = TunerParams::first_matrix_index();
    size_t matrix_start_val = 0;
    for (int k = first_matrix_val; k < first_matrix_val + TunerParams::matrix_count(); k++) {
        const Tensor& param = model_buffer_.tensor(params_group_index_, k);
        const Tensor& grad = model_buffer_.tensor(grads_group_index_, k);
        muon_update_8bit(param, grad, master_ptr + embeddings_count_ + matrix_start_val,
                         muon_m_bytes_.data_ptr<__nv_fp8_e4m3>() + matrix_start_val,
                         muon_m_scales_.data() + matrix_start_val / ADAMW_VALUES_PER_SCALE, muon_scratch_, grad_norm_.data(),
                         c.max_norm, muon_learning_rate_val, c.muon);
        matrix_start_val += param.numel();
    }
    return grad_norm_.item();
}

/// Sets the master to saved values and the params to them, rounded to bfloat16.
///
///   values_list   every param, float, in shapes()' order
inline void TunerOptimizer::load_master(const std::vector<float>& values_list) {
    if (values_list.size() != master_.numel()) {
        fprintf(stderr, "error: the saved model has %zu values; this one %zu\n", values_list.size(), master_.numel());
        exit(EXIT_FAILURE);
    }
    master_.copy_from_cpu(values_list.data());
    model_buffer_.group(params_group_index_).copy_(master_);
}

// ── the model ─────────────────────────────────────────────────────────────────

/// Writes output = block `layer` applied to input, as block_8bit_forward: every product and attention in 8 bits.
///
///   output, input   {B, T, D}; not the same tensor
///   params          the block's
///   activations     the layer's lists written, the scratch used
///   layer           which block
inline void tuner_block_forward(const Tensor& output, const Tensor& input, const TunerBlockParams& params,
                                const TunerActivations& activations, size_t layer) {
    // the attention branch
    layer_norm_bf16_forward(activations.ln1_output[layer], activations.ln1_mean[layer], activations.ln1_rstd[layer], input,
                            params.ln1_weight, params.ln1_bias);
    linear_8bit_forward(activations.qkv_scratch, activations.ln1_output[layer], params.qkv_weight, params.qkv_bias,
                        activations.qkv_linear);
    tuner_attention_forward(activations.attention_output[layer], activations.attention_probs[layer], activations.query_8bit[layer],
                            activations.key_8bit[layer], activations.value_8bit[layer], activations.query_scales[layer],
                            activations.key_scales[layer], activations.value_scales[layer], activations.qkv_scratch);
    linear_8bit_forward(activations.branch_output_scratch, activations.attention_output[layer], params.attention_out_weight,
                        params.attention_out_bias, activations.attention_out_linear);
    residual_bf16_forward(activations.residual2[layer], input, activations.branch_output_scratch);
    // the MLP branch: mlp_up and GELU in one product
    layer_norm_bf16_forward(activations.ln2_output[layer], activations.ln2_mean[layer], activations.ln2_rstd[layer],
                            activations.residual2[layer], params.ln2_weight, params.ln2_bias);
    gelu_8bit_forward(activations.mlp_up_output[layer], activations.gelu_output[layer], activations.ln2_output[layer],
                      params.mlp_up_weight, params.mlp_up_bias, activations.mlp_up_linear);
    linear_8bit_forward(activations.branch_output_scratch, activations.gelu_output[layer], params.mlp_down_weight,
                        params.mlp_down_bias, activations.mlp_down_linear);
    residual_bf16_forward(output, activations.residual2[layer], activations.branch_output_scratch);
}

/// Writes input_grad and adds block `layer`'s parameter gradients onto param_grads, as block_8bit_backward.
///
///   input_grad                    written over
///   param_grads                   added onto: 0 before a step's backward
///   output_grad                   the gradient from the next block
///   input, params, activations    the forward's; activations' scratch used
///   layer                         which block
inline void tuner_block_backward(const Tensor& input_grad, const TunerBlockParams& param_grads, const Tensor& output_grad,
                                 const Tensor& input, const TunerBlockParams& params, const TunerActivations& activations,
                                 size_t layer) {
    // the MLP branch; LayerNorm 2 adds its part onto residual2_grad
    residual_bf16_backward(activations.residual2_grad_scratch, activations.branch_output_grad_scratch, output_grad);
    gelu_8bit_backward(activations.mlp_up_output_grad_scratch, param_grads.mlp_down_weight, param_grads.mlp_down_bias,
                       activations.branch_output_grad_scratch, activations.gelu_output[layer], params.mlp_down_weight,
                       activations.mlp_up_output[layer], activations.mlp_down_linear);
    linear_8bit_backward(activations.ln_output_grad_scratch, param_grads.mlp_up_weight, param_grads.mlp_up_bias,
                         activations.mlp_up_output_grad_scratch, activations.ln2_output[layer], params.mlp_up_weight,
                         activations.mlp_up_linear);
    layer_norm_bf16_backward(activations.residual2_grad_scratch, param_grads.ln2_weight, param_grads.ln2_bias,
                             activations.ln_output_grad_scratch, activations.residual2[layer], params.ln2_weight,
                             activations.ln2_mean[layer], activations.ln2_rstd[layer]);
    // the attention branch; LayerNorm 1 adds its part onto input_grad
    residual_bf16_backward(input_grad, activations.branch_output_grad_scratch, activations.residual2_grad_scratch);
    linear_8bit_backward(activations.attention_output_grad_scratch, param_grads.attention_out_weight,
                         param_grads.attention_out_bias, activations.branch_output_grad_scratch,
                         activations.attention_output[layer], params.attention_out_weight, activations.attention_out_linear);
    tuner_attention_backward(activations.qkv_grad_scratch, activations.attention_output_grad_scratch, activations.attention_probs[layer],
                             activations.query_8bit[layer], activations.key_8bit[layer], activations.value_8bit[layer],
                             activations.query_scales[layer], activations.key_scales[layer], activations.value_scales[layer]);
    linear_8bit_backward(activations.ln_output_grad_scratch, param_grads.qkv_weight, param_grads.qkv_bias,
                         activations.qkv_grad_scratch, activations.ln1_output[layer], params.qkv_weight, activations.qkv_linear);
    layer_norm_bf16_backward(input_grad, param_grads.ln1_weight, param_grads.ln1_bias, activations.ln_output_grad_scratch,
                             input, params.ln1_weight, activations.ln1_mean[layer], activations.ln1_rstd[layer]);
}

/// Gives each categorical field's first row of value_table.
///
///   config   the vocabularies
inline TunerFieldOffsets tuner_field_offsets(const TunerConfig& config) {
    TunerFieldOffsets offsets_val = {};
    for (int f = 0; f < config.categorical_count(); f++)
        offsets_val.offsets[f + 1] = offsets_val.offsets[f] + config.vocabulary_sizes[f] + 1;
    return offsets_val;
}

/// Works out every setting's score from activations.categorical and .numeric: the tokens, the blocks, the summary
/// token's LayerNorm, the readout's linear with GELU, the score.
///
///   activations   its inputs read; the rest written
///   params        the model's
///   config        the vocabularies
inline void tuner_forward(const TunerActivations& activations, const TunerParams& params, const TunerConfig& config) {
    size_t B = activations.batch_size, T = (size_t)config.seq_len(), D = TUNER_EMBED_DIM;
    // 1. the tokens
    tuner_encode_kernel<<<tuner_blocks(B * T * D), TUNER_THREADS_PER_BLOCK>>>(
        activations.encoded.data_ptr<nv_bfloat16>(), activations.categorical.data_ptr<int>(), activations.numeric.data(),
        params.value_table.data_ptr<nv_bfloat16>(), params.numeric_directions.data_ptr<nv_bfloat16>(),
        params.summary_token.data_ptr<nv_bfloat16>(), tuner_field_offsets(config), (int)B, (int)T, (int)D, config.categorical_count(),
        TUNER_NUMERIC_FIELDS);
    cudaCheck(cudaGetLastError());
    // 2. the blocks
    for (size_t l = 0; l < TUNER_NUM_LAYERS; l++)
        tuner_block_forward(activations.block_outputs[l], l == 0 ? activations.encoded : activations.block_outputs[l - 1],
                            params.blocks[l], activations, l);
    // 3. the summary token: LayerNorm f, the readout's linear with GELU, the score
    tuner_take_summary_kernel<<<tuner_blocks(B * D), TUNER_THREADS_PER_BLOCK>>>(
        activations.summary.data_ptr<nv_bfloat16>(), activations.block_outputs.back().data_ptr<nv_bfloat16>(), (int)B, (int)T, (int)D);
    cudaCheck(cudaGetLastError());
    layer_norm_bf16_forward(activations.lnf_output, activations.lnf_mean, activations.lnf_rstd, activations.summary, params.lnf_weight,
                            params.lnf_bias);
    gelu_8bit_forward(activations.readout_input, activations.readout_hidden, activations.lnf_output.view({B, D}), params.readout_weight,
                      params.readout_bias, activations.readout_linear);
    int warps_per_block_val = TUNER_THREADS_PER_BLOCK / HARDWARE_THREADS_PER_WARP;
    tuner_score_kernel<<<(int)CEIL_DIV(B, (size_t)warps_per_block_val), TUNER_THREADS_PER_BLOCK>>>(
        activations.scores.data(), activations.readout_hidden.data_ptr<nv_bfloat16>(), params.score_weight.data_ptr<nv_bfloat16>(),
        params.score_bias.data_ptr<nv_bfloat16>(), (int)B, (int)D);
    cudaCheck(cudaGetLastError());
}

/// Works out every param's gradient from activations.scores_grad (the loss's), the forward's steps the other way.
///
///   param_grads   written (the embeddings', the score's) or added onto (the rest): 0 before
///   activations   the forward's, its scores_grad set; the scratch used
///   params        the model's
///   config        the vocabularies
inline void tuner_backward(const TunerParams& param_grads, const TunerActivations& activations, const TunerParams& params,
                           const TunerConfig& config) {
    size_t B = activations.batch_size, T = (size_t)config.seq_len(), D = TUNER_EMBED_DIM;
    // 1. the score, then the readout's GELU and linear, then LayerNorm f (it adds onto summary_grad: 0 first)
    tuner_score_input_grad_kernel<<<tuner_blocks(B * D), TUNER_THREADS_PER_BLOCK>>>(
        activations.readout_input_grad.data_ptr<nv_bfloat16>(), activations.scores_grad.data(),
        activations.readout_input.data_ptr<nv_bfloat16>(), params.score_weight.data_ptr<nv_bfloat16>(), (int)B, (int)D);
    cudaCheck(cudaGetLastError());
    tuner_score_weight_grad_kernel<<<(int)D + 1, TUNER_SUM_THREADS_PER_BLOCK>>>(
        param_grads.score_weight.data_ptr<nv_bfloat16>(), param_grads.score_bias.data_ptr<nv_bfloat16>(),
        activations.scores_grad.data(), activations.readout_hidden.data_ptr<nv_bfloat16>(), (int)B, (int)D);
    cudaCheck(cudaGetLastError());
    linear_8bit_backward(activations.lnf_output_grad, param_grads.readout_weight, param_grads.readout_bias,
                         activations.readout_input_grad, activations.lnf_output.view({B, D}), params.readout_weight,
                         activations.readout_linear);
    activations.summary_grad.zero_();
    layer_norm_bf16_backward(activations.summary_grad, param_grads.lnf_weight, param_grads.lnf_bias,
                             activations.lnf_output_grad.view({B, 1, D}), activations.summary, params.lnf_weight,
                             activations.lnf_mean, activations.lnf_rstd);
    // 2. the blocks, from the summary token's gradient (0 at the other tokens)
    tuner_put_summary_grad_kernel<<<tuner_blocks(B * T * D), TUNER_THREADS_PER_BLOCK>>>(
        activations.residual_grads_scratch[0].data_ptr<nv_bfloat16>(), activations.summary_grad.data_ptr<nv_bfloat16>(), (int)B,
        (int)T, (int)D);
    cudaCheck(cudaGetLastError());
    int turn_val = 0;
    for (int l = TUNER_NUM_LAYERS - 1; l >= 0; l--) {
        const Tensor& output_grad = activations.residual_grads_scratch[turn_val];
        const Tensor& input_grad = activations.residual_grads_scratch[1 - turn_val];
        tuner_block_backward(input_grad, param_grads.blocks[l], output_grad, l == 0 ? activations.encoded : activations.block_outputs[l - 1],
                             params.blocks[l], activations, (size_t)l);
        turn_val = 1 - turn_val;
    }
    // 3. the embeddings, from the tokens' gradient
    int rows_val = (int)(config.value_rows() + TUNER_NUMERIC_FIELDS + 1);     // value_table's, numeric_directions', the summary's
    tuner_encode_backward_kernel<<<rows_val, TUNER_EMBED_DIM>>>(
        param_grads.value_table.data_ptr<nv_bfloat16>(), param_grads.numeric_directions.data_ptr<nv_bfloat16>(),
        param_grads.summary_token.data_ptr<nv_bfloat16>(), activations.residual_grads_scratch[turn_val].data_ptr<nv_bfloat16>(),
        activations.categorical.data_ptr<int>(), activations.numeric.data(), tuner_field_offsets(config), (int)B, (int)T, (int)D,
        config.categorical_count(), TUNER_NUMERIC_FIELDS);
    cudaCheck(cudaGetLastError());
}

#endif // MODEL_ATTENTION_OUTPUT_WEIGHT_GRAD_CUH
