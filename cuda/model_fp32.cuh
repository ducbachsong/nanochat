// model_fp32.cuh — the whole GPT-2 model in float on the CUDA cores (any GPU): the exact reference the bfloat16 and
// 8-bit models are checked against.
//
//     tensor                                   type in memory   shape
//     token_ids, targets                       int              {batch_size, seq_len}
//     encoded, each block's output             float            {batch_size, seq_len, embed_dim}
//     qkv                                      float            {batch_size, seq_len, 3 · embed_dim}
//     query_rstd, key_rstd                     float            {batch_size, num_heads, seq_len}
//     mlp_up_output, gelu_output               float            {batch_size, seq_len, 4 · embed_dim}
//     logits                                   float            {batch_size, seq_len, padded_vocab_size}
//     losses                                   float            {batch_size, seq_len}
//     buffer: params, grads, m, v, grad_norm   float            flat
#ifndef MODEL_FP32_CUH
#define MODEL_FP32_CUH

#include <utility>
#include <vector>
#include "common/tensor.cuh"
#include "common/model_params.cuh"          // GPT2Config, BlockParams, GPT2Params, the starting values, the mean loss
#include "kernels/fp32/attention.cuh"       // flash attention: head_size 64 or 128, a sliding window
#include "kernels/fp32/classifier.cuh"      // the softmax and the loss, with the logit softcap
#include "kernels/fp32/encoder.cuh"
#include "kernels/fp32/gelu.cuh"
#include "kernels/fp32/layer_norm.cuh"
#include "kernels/fp32/linear.cuh"
#include "kernels/fp32/qk_norm.cuh"         // QK-norm before attention (GPT2Config::qk_norm)
#include "kernels/fp32/residual.cuh"
#include "kernels/fp32/optimizer/adamw.cuh"   // AdamW's update

/// Everything the float model works in, kept for the backward or used as scratch.
struct GPT2Activations {
    // Everything the model works in, all float. Kept for the backward: the model's tensors, and a block's as lists,
    // one tensor per layer (ln1_output[l] is layer l's). With the _scratch suffix: used only inside one forward or
    // backward, one of each, shared by all the layers.
    std::vector<size_t> attention_windows;                  // each layer's sliding window (gpt2_attention_window); 0: none
    bool qk_norm = false;                                   // GPT2Config::qk_norm
    // ── kept for the backward: the model's ──
    Tensor encoded;                                         // {B, T, D}: the encoder's output, block 0's input
    std::vector<Tensor> block_outputs;                      // {B, T, D} each: block l's output, block l + 1's input
    Tensor lnf_output;                                      // {B, T, D}
    Tensor lnf_mean;                                        // {B, T}
    Tensor lnf_rstd;                                        // {B, T}
    Tensor logits;                                          // {B, T, padded_vocab_size}
    Tensor losses;                                          // {B, T}
    Tensor max_of_each_row;                                 // {B, T}
    Tensor sum_of_each_row;                                 // {B, T}
    // ── kept for the backward: one per layer ──
    std::vector<Tensor> ln1_output;                         // {B, T, D}
    std::vector<Tensor> ln1_mean;                           // {B, T}
    std::vector<Tensor> ln1_rstd;                           // {B, T}
    std::vector<Tensor> qkv;                                // {B, T, 3D}: attention reads query, key, value here (with
                                                            // QK-norm, query and key after the norm)
    std::vector<Tensor> query_rstd;                         // {B, NH, T}: QK-norm's 1 / RMS of each query head row
    std::vector<Tensor> key_rstd;                           // {B, NH, T}: ...of each key head row (none without QK-norm)
    std::vector<Tensor> attention_logsumexp;                // {B, NH, T}: flash attention's, in place of the weights
    std::vector<Tensor> attention_output;                   // {B, T, D}: the heads merged, before the projection
    std::vector<Tensor> residual2;                          // {B, T, D}: input + the attention branch
    std::vector<Tensor> ln2_output;                         // {B, T, D}
    std::vector<Tensor> ln2_mean;                           // {B, T}
    std::vector<Tensor> ln2_rstd;                           // {B, T}
    std::vector<Tensor> mlp_up_output;                      // {B, T, 4D}
    std::vector<Tensor> gelu_output;                        // {B, T, 4D}
    // ── only inside one forward or backward, shared by all the layers ──
    Tensor branch_output_scratch;                           // {B, T, D}: a branch's output, before its residual add
    Tensor residual2_grad_scratch;                          // {B, T, D}
    Tensor branch_output_grad_scratch;                      // {B, T, D}
    Tensor ln_output_grad_scratch;                          // {B, T, D}
    Tensor attention_output_grad_scratch;                   // {B, T, D}
    Tensor gelu_output_grad_scratch;                        // {B, T, 4D}
    Tensor mlp_up_output_grad_scratch;                      // {B, T, 4D}
    Tensor qkv_grad_scratch;                                // {B, T, 3D}
    Tensor attention_row_dot_scratch;                       // {B, NH, T}: flash attention's backward
    Tensor losses_grad_scratch;                             // {B, T}: 1 / (B x T) each
    Tensor logits_grad_scratch;                             // {B, T, padded_vocab_size}
    Tensor lnf_output_grad_scratch;                         // {B, T, D}
    Tensor residual_grads_scratch[2];                       // {B, T, D}: a block's output_grad and input_grad, in turns

    GPT2Activations(size_t batch_size, size_t seq_len, const GPT2Config& config);
};

// ── one block ─────────────────────────────────────────────────────────────────
void block_forward(const Tensor& output, const Tensor& input, const BlockParams& params,
                   const GPT2Activations& activations, size_t layer);
void block_backward(const Tensor& input_grad, const BlockParams& param_grads, const Tensor& output_grad,
                    const Tensor& input, const BlockParams& params, const GPT2Activations& activations, size_t layer);

// ── the whole model ───────────────────────────────────────────────────────────
void gpt2_forward(const GPT2Activations& activations, const Tensor& token_ids, const Tensor& targets,
                  const GPT2Params& params, const GPT2Config& config);
void gpt2_backward(const GPT2Params& param_grads, const Tensor& token_ids, const Tensor& targets,
                   const GPT2Params& params, const GPT2Activations& activations, const GPT2Config& config,
                   size_t micro_batches = 1);
float gpt2_train_step(const GPT2Params& param_grads, const Tensor& token_ids, const Tensor& targets,
                      const GPT2Params& params, const GPT2Activations& activations, const GPT2Config& config,
                      size_t micro_batches = 1);

// ── the params, grads and AdamW ──────────────────────────────────────────────
/// The float model's params and grads, and AdamW's m and v for this GPU's slice, in one float buffer.
class AdamW : public Optimizer {
    // The model's params and grads, all of them on every GPU, and AdamW's m and v for this GPU's slice, in one float
    // buffer; the update: one launch of adamw_update.
public:
    // ── making it ───────────────────────────────────────────────────────────────
    AdamW(const std::vector<Shape>& param_shapes, const AdamWConfig& config,  // the matrices first
          int rank = 0, int world_size = 1);

    // ── reading ─────────────────────────────────────────────────────────────────
    const Tensor& param(int k) const override;                          // parameter tensor k: float
    const Tensor& grad(int k) const override;                           // its gradient: float
    const Tensor& all_params() const override;                          // every param(k), one flat tensor
    const Tensor& all_grads() const override;                           // every grad(k), one flat tensor
    Tensor master_slice() const override;                               // this slice of all_params()
    const Tensor& m(int k) const;                                       // AdamW's m for parameter k
    const Tensor& v(int k) const;                                       // ...and v
    const Tensor& m_slice() const override;                             // m for this GPU's slice, flat
    const Tensor& v_slice() const override;                             // ...and v

protected:
    void update(int t) override;                                        // AdamW's step t: one launch

private:
    int params_group_index_;             // buffer_'s group of the params
    int grads_group_index_;              // ...of the grads
    int m_group_index_;                  // ...of m, this slice only
    int v_group_index_;                  // ...of v
};

// ══ the code, in the order of the lists above ══════════════════════════════════

// ── the activations ───────────────────────────────────────────────────────────

/// Makes everything the model works in, all 0.
///
///   batch_size, seq_len   B and T; T at most config.max_seq_len
///   config                the sizes
inline GPT2Activations::GPT2Activations(size_t batch_size, size_t seq_len, const GPT2Config& config) {
    // The model's kept tensors, a block's for each layer, and the scratch. Flash attention checks its sizes when it
    // runs (head_size 64 or 128, seq_len a multiple of its tile).
    size_t B = batch_size;
    size_t T = seq_len;
    size_t D = config.embed_dim;
    size_t NH = config.num_heads;
    for (size_t l = 0; l < config.num_layers; l++) attention_windows.push_back(gpt2_attention_window(config, l));
    qk_norm = config.qk_norm;
    // 1. kept: the model's
    encoded = Tensor::zeros({B, T, D});
    lnf_output = Tensor::zeros({B, T, D});
    lnf_mean = Tensor::zeros({B, T}), lnf_rstd = Tensor::zeros({B, T});
    logits = Tensor::zeros({B, T, config.padded_vocab_size});
    losses = Tensor::zeros({B, T}), max_of_each_row = Tensor::zeros({B, T}), sum_of_each_row = Tensor::zeros({B, T});
    // 2. kept: one per layer
    for (size_t l = 0; l < config.num_layers; l++) {
        block_outputs.push_back(Tensor::zeros({B, T, D}));
        ln1_output.push_back(Tensor::zeros({B, T, D}));
        ln1_mean.push_back(Tensor::zeros({B, T})), ln1_rstd.push_back(Tensor::zeros({B, T}));
        qkv.push_back(Tensor::zeros({B, T, 3 * D}));
        if (config.qk_norm) query_rstd.push_back(Tensor::zeros({B, NH, T})), key_rstd.push_back(Tensor::zeros({B, NH, T}));
        attention_logsumexp.push_back(Tensor::zeros({B, NH, T}));
        attention_output.push_back(Tensor::zeros({B, T, D}));
        residual2.push_back(Tensor::zeros({B, T, D}));
        ln2_output.push_back(Tensor::zeros({B, T, D}));
        ln2_mean.push_back(Tensor::zeros({B, T})), ln2_rstd.push_back(Tensor::zeros({B, T}));
        mlp_up_output.push_back(Tensor::zeros({B, T, 4 * D})), gelu_output.push_back(Tensor::zeros({B, T, 4 * D}));
    }
    // 3. scratch
    branch_output_scratch = Tensor::zeros({B, T, D});
    residual2_grad_scratch = Tensor::zeros({B, T, D}), branch_output_grad_scratch = Tensor::zeros({B, T, D});
    ln_output_grad_scratch = Tensor::zeros({B, T, D}), attention_output_grad_scratch = Tensor::zeros({B, T, D});
    gelu_output_grad_scratch = Tensor::zeros({B, T, 4 * D}), mlp_up_output_grad_scratch = Tensor::zeros({B, T, 4 * D});
    qkv_grad_scratch = Tensor::zeros({B, T, 3 * D});
    attention_row_dot_scratch = Tensor::zeros({B, NH, T});
    losses_grad_scratch = Tensor::zeros({B, T});
    logits_grad_scratch = Tensor::zeros({B, T, config.padded_vocab_size});
    lnf_output_grad_scratch = Tensor::zeros({B, T, D});
    residual_grads_scratch[0] = Tensor::zeros({B, T, D}), residual_grads_scratch[1] = Tensor::zeros({B, T, D});
}

// ── one block ─────────────────────────────────────────────────────────────────

/// Writes output = block `layer` applied to input, keeping what the backward needs in that layer's activations.
///
///   output, input   {batch_size, seq_len, embed_dim}; not the same tensor (the backward reads input)
///   params          the block's
///   activations     the layer's lists written, the scratch used
///   layer           which block: 0 .. num_layers - 1
inline void block_forward(const Tensor& output, const Tensor& input, const BlockParams& params,
                          const GPT2Activations& activations, size_t layer) {
    // the attention branch
    layer_norm_forward(activations.ln1_output[layer], activations.ln1_mean[layer], activations.ln1_rstd[layer], input,
                       params.ln1_weight, params.ln1_bias);
    linear_forward(activations.qkv[layer], activations.ln1_output[layer], params.qkv_weight, params.qkv_bias);
    // QK-norm: query's and key's head rows to RMS 1.2 in place; qkv then keeps them after the norm, for attention's
    // backward and the norm's
    if (activations.qk_norm) qk_norm_forward(activations.qkv[layer], activations.query_rstd[layer], activations.key_rstd[layer]);
    attention_flash_forward(activations.attention_output[layer], activations.attention_logsumexp[layer], activations.qkv[layer],
                            activations.attention_windows[layer]);
    linear_forward(activations.branch_output_scratch, activations.attention_output[layer], params.attention_out_weight,
                   params.attention_out_bias);
    residual_forward(activations.residual2[layer], input, activations.branch_output_scratch);
    // the MLP branch
    layer_norm_forward(activations.ln2_output[layer], activations.ln2_mean[layer], activations.ln2_rstd[layer],
                       activations.residual2[layer], params.ln2_weight, params.ln2_bias);
    linear_forward(activations.mlp_up_output[layer], activations.ln2_output[layer], params.mlp_up_weight, params.mlp_up_bias);
    gelu_forward(activations.gelu_output[layer], activations.mlp_up_output[layer]);
    linear_forward(activations.branch_output_scratch, activations.gelu_output[layer], params.mlp_down_weight,
                   params.mlp_down_bias);
    residual_forward(output, activations.residual2[layer], activations.branch_output_scratch);
}

/// Writes input_grad and adds block `layer`'s parameter gradients onto param_grads.
///
///   input_grad                     written over
///   param_grads                    added onto: 0 before a step's first backward
///   output_grad                    the gradient from the next block
///   input, params, activations     the forward's; activations' scratch used
///   layer                          which block: 0 .. num_layers - 1
inline void block_backward(const Tensor& input_grad, const BlockParams& param_grads, const Tensor& output_grad,
                           const Tensor& input, const BlockParams& params, const GPT2Activations& activations,
                           size_t layer) {
    // The forward's steps the other way. With no linear bias the bias grads are Tensor(): linear_backward skips them.
    // the MLP branch; LayerNorm 2 adds its part onto residual2_grad
    residual_backward(activations.residual2_grad_scratch, activations.branch_output_grad_scratch, output_grad);
    linear_backward(activations.gelu_output_grad_scratch, param_grads.mlp_down_weight, param_grads.mlp_down_bias,
                    activations.branch_output_grad_scratch, activations.gelu_output[layer], params.mlp_down_weight);
    gelu_backward(activations.mlp_up_output_grad_scratch, activations.gelu_output_grad_scratch, activations.mlp_up_output[layer]);
    linear_backward(activations.ln_output_grad_scratch, param_grads.mlp_up_weight, param_grads.mlp_up_bias,
                    activations.mlp_up_output_grad_scratch, activations.ln2_output[layer], params.mlp_up_weight);
    layer_norm_backward(activations.residual2_grad_scratch, param_grads.ln2_weight, param_grads.ln2_bias,
                        activations.ln_output_grad_scratch, activations.residual2[layer], params.ln2_weight,
                        activations.ln2_mean[layer], activations.ln2_rstd[layer]);
    // the attention branch; LayerNorm 1 adds its part onto input_grad
    residual_backward(input_grad, activations.branch_output_grad_scratch, activations.residual2_grad_scratch);
    linear_backward(activations.attention_output_grad_scratch, param_grads.attention_out_weight, param_grads.attention_out_bias,
                    activations.branch_output_grad_scratch, activations.attention_output[layer], params.attention_out_weight);
    attention_flash_backward(activations.qkv_grad_scratch, activations.attention_output_grad_scratch,
                             activations.attention_output[layer], activations.qkv[layer], activations.attention_logsumexp[layer],
                             activations.attention_row_dot_scratch, ATTENTION_FLASH_ROW_DOT_THREADS_PER_BLOCK,
                             activations.attention_windows[layer]);
    //    QK-norm's backward: query's and key's gradient after the norm turned into the one before it, in place, from
    //    query and key after the norm (qkv as the forward left it); before the qkv linear's backward reads qkv_grad
    if (activations.qk_norm)
        qk_norm_backward(activations.qkv_grad_scratch, activations.qkv[layer], activations.query_rstd[layer],
                         activations.key_rstd[layer]);
    linear_backward(activations.ln_output_grad_scratch, param_grads.qkv_weight, param_grads.qkv_bias,
                    activations.qkv_grad_scratch, activations.ln1_output[layer], params.qkv_weight);
    layer_norm_backward(input_grad, param_grads.ln1_weight, param_grads.ln1_bias, activations.ln_output_grad_scratch, input,
                        params.ln1_weight, activations.ln1_mean[layer], activations.ln1_rstd[layer]);
}

// ── the whole model ───────────────────────────────────────────────────────────

/// Works out each row's loss into activations.losses, keeping what the backward needs.
///
///   activations          written
///   token_ids, targets   {batch_size, seq_len} ints, every id < vocab_size
///   params               the model's
///   config               the sizes
inline void gpt2_forward(const GPT2Activations& activations, const Tensor& token_ids, const Tensor& targets,
                         const GPT2Params& params, const GPT2Config& config) {
    // With a softcap (GPT2Config::logit_softcap), each logit capped to c · tanh(logit / c) before the softmax; the
    // logits themselves are kept as the head wrote them.
    size_t num_layers = params.blocks.size();
    encoder_forward(activations.encoded, token_ids, params.wte, params.wpe);
    for (size_t l = 0; l < num_layers; l++) {
        const Tensor& input = l == 0 ? activations.encoded : activations.block_outputs[l - 1];
        block_forward(activations.block_outputs[l], input, params.blocks[l], activations, l);
    }
    layer_norm_forward(activations.lnf_output, activations.lnf_mean, activations.lnf_rstd,
                       activations.block_outputs[num_layers - 1], params.lnf_weight, params.lnf_bias);
    linear_forward(activations.logits, activations.lnf_output, params.wte, Tensor());          // the head: no bias
    classifier_forward(activations.losses, activations.max_of_each_row, activations.sum_of_each_row, activations.logits,
                       targets, config.vocab_size, CLASSIFIER_FORWARD_THREADS_PER_BLOCK, config.logit_softcap);
}

/// Adds every parameter's gradient onto param_grads for the mean loss: the forward's steps the other way.
///
///   param_grads                   added onto: 0 before a step's first backward
///   token_ids, targets            the forward's
///   params, activations           the forward's; activations' scratch used
///   config                        the sizes
///   micro_batches                 per step: each row's losses_grad is 1 / (micro_batches x B x T)
inline void gpt2_backward(const GPT2Params& param_grads, const Tensor& token_ids, const Tensor& targets,
                          const GPT2Params& params, const GPT2Activations& activations, const GPT2Config& config,
                          size_t micro_batches) {
    size_t num_layers = params.blocks.size();
    // loss = sum of the row losses / (micro_batches x B x T); the logits' gradient back through the softcap, if any
    activations.losses_grad_scratch.fill_(1.0 / ((double)micro_batches * activations.losses.numel()));
    classifier_backward(activations.logits_grad_scratch, activations.losses_grad_scratch, activations.logits, targets,
                        activations.max_of_each_row, activations.sum_of_each_row, config.vocab_size,
                        CLASSIFIER_BACKWARD_THREADS_PER_BLOCK, config.logit_softcap);
    linear_backward(activations.lnf_output_grad_scratch, param_grads.wte, Tensor(), activations.logits_grad_scratch,
                    activations.lnf_output, params.wte);
    Tensor output_grad = activations.residual_grads_scratch[0];
    Tensor input_grad = activations.residual_grads_scratch[1];
    output_grad.zero_();                                    // LayerNorm's backward adds onto it
    layer_norm_backward(output_grad, param_grads.lnf_weight, param_grads.lnf_bias, activations.lnf_output_grad_scratch,
                        activations.block_outputs[num_layers - 1], params.lnf_weight, activations.lnf_mean, activations.lnf_rstd);
    for (size_t l = num_layers; l-- > 0;) {                 // l = num_layers - 1, ..., 0
        const Tensor& input = l == 0 ? activations.encoded : activations.block_outputs[l - 1];
        block_backward(input_grad, param_grads.blocks[l], output_grad, input, params.blocks[l], activations, l);
        std::swap(output_grad, input_grad);                 // block l - 1's output_grad
    }
    encoder_backward(param_grads.wte, param_grads.wpe, output_grad, token_ids);
}

/// Runs one micro-batch of a training step and gives its mean loss.
///
///   param_grads, token_ids, targets, params, activations, config, micro_batches   as in gpt2_backward
inline float gpt2_train_step(const GPT2Params& param_grads, const Tensor& token_ids, const Tensor& targets,
                             const GPT2Params& params, const GPT2Activations& activations, const GPT2Config& config,
                             size_t micro_batches) {
    // Runs one micro-batch of a training step: the forward, then the backward adding every parameter's
    // gradient onto param_grads. Gives the micro-batch's mean loss, so waits for the GPU.
    gpt2_forward(activations, token_ids, targets, params, config);
    gpt2_backward(param_grads, token_ids, targets, params, activations, config, micro_batches);
    return gpt2_mean_loss(activations);
}

// ── AdamW: making it ─────────────────────────────────────────────────────────

/// Makes a float AdamW: params, grads, then m and v for this slice, then grad_norm; all 0.
///
///   param_shapes        the matrices first
///   config              the settings
///   rank, world_size    this GPU of how many; the values must split into slices of a multiple of 4
inline AdamW::AdamW(const std::vector<Shape>& param_shapes, const AdamWConfig& config, int rank, int world_size)
    : Optimizer(param_shapes, config, DType::Float32, rank, world_size) {
    params_group_index_ = buffer_.add_many(param_shapes);
    grads_group_index_ = buffer_.add_many(param_shapes);
    m_group_index_ = buffer_.add_many(slice_shapes());
    v_group_index_ = buffer_.add_many(slice_shapes());
    allocate();
}

// ── AdamW: reading ───────────────────────────────────────────────────────────

/// Gives parameter tensor k.
///
///   k   0 .. num_params() - 1
inline const Tensor& AdamW::param(int k) const { return buffer_.tensor(params_group_index_, k); }

/// Gives the gradient of parameter k.
///
///   k   0 .. num_params() - 1
inline const Tensor& AdamW::grad(int k) const { return buffer_.tensor(grads_group_index_, k); }

/// Gives every param(k) as one flat tensor.
inline const Tensor& AdamW::all_params() const { return buffer_.group(params_group_index_); }

/// Gives every grad(k) as one flat tensor: one launch zeroes them all.
inline const Tensor& AdamW::all_grads() const { return buffer_.group(grads_group_index_); }

/// Gives this slice's params as one flat tensor: in float they are their own master. A checkpoint saves it.
inline Tensor AdamW::master_slice() const { return all_params().narrow(0, slice_start(), slice_size()); }

/// Gives m for parameter k: the running average of its gradients. One GPU only.
///
///   k   0 .. num_params() - 1
inline const Tensor& AdamW::m(int k) const {
    stop_unless_one_gpu("m(k)");
    return buffer_.tensor(m_group_index_, k);
}

/// Gives v for parameter k: the running average of its squared gradients. One GPU only.
///
///   k   0 .. num_params() - 1
inline const Tensor& AdamW::v(int k) const {
    stop_unless_one_gpu("v(k)");
    return buffer_.tensor(v_group_index_, k);
}

/// Gives m for this slice as one flat tensor: a checkpoint saves it.
inline const Tensor& AdamW::m_slice() const { return buffer_.group(m_group_index_); }

/// Gives v for this slice as one flat tensor: a checkpoint saves it.
inline const Tensor& AdamW::v_slice() const { return buffer_.group(v_group_index_); }

// ── AdamW: the update ────────────────────────────────────────────────────────

/// Does AdamW's step t on this slice with one launch of adamw_update.
///
///   t   the step number: 1, 2, 3, ...
inline void AdamW::update(int t) {
    // Grad_norm is the norm of all the gradients, so every GPU clips alike.
    size_t start = slice_start();
    adamw_update(all_params().data() + start, all_grads().data() + start, m_slice().data(), v_slice().data(),
                 slice_size(), decayed_in_slice(), grad_norm().data(), config_.max_norm, config_.learning_rate,
                 config_.beta1, config_.beta2, config_.eps, config_.weight_decay, t);
}

#endif // MODEL_FP32_CUH
