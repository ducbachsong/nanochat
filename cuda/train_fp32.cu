// train_fp32.cu — trains nanochat's d24 model (24 layers x 1,536, about 0.73B parameters) from scratch on the ClimbMix
// token files in float (model_fp32.cuh), on the CUDA cores of any GPU, one or several of one machine, with QK-norm, the
// logit softcap and the sliding window as train_bf16.cu and train_8bit.cu: params, grads, activations, and AdamW's m
// and v all float, the exact reference the other two are checked against.
// The defaults are llm.c's GPT-2 (124M) run: 524,288 tokens a step, one pass over the train files (10B tokens:
// 19,073 steps), warmup 700 steps, learning rate 6e-4 down to 0.
//
//     nvcc -O3 -std=c++17 -arch=native train_fp32.cu -o train_fp32 -lnccl   # any GPU: no tensor cores
//     torchrun --standalone --nproc_per_node=8 --no-python ./train_fp32   # 8 GPUs (distributed.cuh)
//     ./train_fp32                                                        # one GPU: the same steps, 8x the time
//     ./train_fp32 --steps 20 --tokens-per-step 32768 --val-every 10      # a quick try
//     ./train_fp32 --checkpoint-dir ckpt                                  # a checkpoint every 1000 steps
//     ./train_fp32 --checkpoint-dir ckpt --resume ckpt                    # on from the newest (checkpoint.cuh)
//
// One step trains on tokens_per_step tokens, all GPUs together: each GPU runs micro_batches batches of
// {4, 2048}, 524,288 / (GPUs x 8,192) of them: 8 on 8 GPUs, 64 on one. In float the activations take twice the
// memory they take in train_bf16.cu, about 9 GB a row at 2,048 tokens, and the params, grads, m and v 12 GB: on a
// GPU of 24 GB, --batch-size 1.
//
//     zero the grads
//     micro_batches times:   next batch → gpt2_train_step: forward, backward (each row's loss
//                            1 / (micro_batches x 8,192), the grads adding up)
//     average the grads over the GPUs, each GPU its own slice (on one GPU: nothing to do)
//     the norm of all the grads → AdamW on this GPU's slice, at this step's learning rate, clipped to norm 1
//     every GPU's slice of the new params to every GPU (on one GPU: nothing to do)
//
// The learning rate, the val loss, the progress lines and the flags are train_bf16.cu's; the settings, flags
// and printing all three programs share: common/training.cuh.
#include <chrono>
#include <cstring>                                  // strlen: the model's name for print_run
#include "common/training.cuh"                 // TrainConfig, parse_args, learning_rate_at, print0, ...
#include "model_fp32.cuh"                      // GPT2Activations, gpt2_train_step, AdamW
#include "helper/checkpoint.cuh"
#include "kernels/fp32/grad_norm.cuh"          // GradNorm: the float grads' norm

// The model it trains (in place of GPT-2 small's 12 layers x 768, 12 heads, 1,024 tokens): nanochat's d24 size, about
// 0.73B parameters (24 x 12 x 1,536² in the blocks, 32,768 x 1,536 in wte), head size 1,536 / 12 = 128
#define TRAIN_FP32_NUM_LAYERS 24
#define TRAIN_FP32_EMBED_DIM 1536
#define TRAIN_FP32_NUM_HEADS 12
#define TRAIN_FP32_VOCAB_SIZE 32768                        // nanochat's tokenizer (python/climbmix.py trains it): 2^15 ids, wte's rows with no padding
#define TRAIN_FP32_ATTENTION_WINDOW 512                    // the short layers' sliding window, a quarter of the row (nanochat's SSSL: 3 short layers, 1 long, the last long); 0: none
#define TRAIN_FP32_TRAIN_FILES "python/tokenizer/data/climbmix/climbmix_train_%06d.bin"   // NVIDIA ClimbMix (nanochat's data), tokenized by python/climbmix.py
#define TRAIN_FP32_VAL_FILES "python/tokenizer/data/climbmix/climbmix_val_%06d.bin"
#define TRAIN_FP32_MAX_SEQ_LEN 2048                     // wpe's rows, and the default tokens a row
#define TRAIN_FP32_BATCH_SIZE 4                         // the default rows a micro-batch: about 9 GB of activations a row at 2,048 tokens, twice train_bf16's
#define TRAIN_FP32_LINEAR_BIAS 0                      // the 4 linears' biases: 0, none (as nanochat; no bias grads); 1, GPT-2's. --linear-bias
                                                       // changes it. The LayerNorms keep theirs
#define TRAIN_FP32_QK_NORM 1                           // 1: QK-norm before attention (nanochat's: query's and key's head rows to RMS 1.2);
                                                       // 0: none. Without it (and the softcap) the 8-bit d24 run got worse from step ~1700
#define TRAIN_FP32_LOGIT_SOFTCAP 15.0f                 // each logit capped to c · tanh(logit / c) before the softmax (nanochat's 15); 0: none

/// Gives the model this program trains.
///
///   c   the run's settings: linear_bias
static GPT2Config model_config_of(const TrainConfig& c) {
    // GPT2Config with the sizes above, QK-norm and the logit softcap as the defines say, and the linears' biases
    // or not as the run says.
    GPT2Config config;
    config.linear_bias = c.linear_bias;
    config.num_layers = TRAIN_FP32_NUM_LAYERS;
    config.embed_dim = TRAIN_FP32_EMBED_DIM;
    config.num_heads = TRAIN_FP32_NUM_HEADS;
    config.max_seq_len = TRAIN_FP32_MAX_SEQ_LEN;
    config.vocab_size = TRAIN_FP32_VOCAB_SIZE;
    config.padded_vocab_size = TRAIN_FP32_VOCAB_SIZE;
    config.attention_window = TRAIN_FP32_ATTENTION_WINDOW;
    config.qk_norm = TRAIN_FP32_QK_NORM != 0;
    config.logit_softcap = TRAIN_FP32_LOGIT_SOFTCAP;
    return config;
}

/// Gives this program's run defaults.
static TrainConfig train_defaults_of(void) {
    // TrainConfig's, with the model's context as seq_len, TRAIN_FP32_BATCH_SIZE rows and TRAIN_FP32_LINEAR_BIAS.
    TrainConfig defaults;
    defaults.linear_bias = TRAIN_FP32_LINEAR_BIAS != 0;
    defaults.seq_len = TRAIN_FP32_MAX_SEQ_LEN;
    defaults.batch_size = TRAIN_FP32_BATCH_SIZE;
    defaults.train_files = TRAIN_FP32_TRAIN_FILES;
    defaults.val_files = TRAIN_FP32_VAL_FILES;
    return defaults;
}

/// Gives the val loss: the mean loss of the first val_batches batches, averaged over the GPUs.
///
///   val_loader                       read from its start
///   token_ids, targets               filled with each batch
///   params, activations, config      the model's
///   val_batches                      on each GPU
///   distributed                      for the mean over the GPUs
static float val_loss(DataLoader& val_loader, const Tensor& token_ids, const Tensor& targets, const GPT2Params& params,
                      const GPT2Activations& activations, const GPT2Config& config, int val_batches,
                      const Distributed& distributed) {
    // Gives the val loss: the mean loss of the first val_batches batches of each GPU's turn of the val files,
    // averaged over the GPUs; from the start every time, so every val loss of a run is on the same tokens.
    val_loader.reset();
    double sum = 0.0;
    for (int batch = 0; batch < val_batches; batch++) {
        val_loader.next_batch(token_ids, targets);
        gpt2_forward(activations, token_ids, targets, params, config);
        sum += gpt2_mean_loss(activations);
    }
    return distributed.mean_of_cpu_value((float)(sum / val_batches));
}

int main(int argc, char** argv) {
    // 1. the settings, the GPUs and the data: every file's header checked before anything else
    TrainConfig c = parse_args(argc, argv, train_defaults_of());
    stop_unless_adamw(c, "train_fp32");
    Distributed distributed(c.nccl_id_file);                            // first: it picks this process's GPU
    int micro_batches = micro_batches_of(c, distributed);
    DataLoader train_loader(c.train_files, c.batch_size, c.seq_len, distributed.rank(), distributed.world_size());
    DataLoader val_loader(c.val_files, c.batch_size, c.seq_len, distributed.rank(), distributed.world_size());
    set_steps(c, train_loader, distributed);
    wait_for_data(c, train_loader, distributed);                        // all there (--data-ready 1), or a lead over the writer

    // 2. the model: its params and grads live in AdamW, the model reads and writes views of them. Every rank
    // makes the same starting values from the same seed; it updates its own slice.
    GPT2Config model_config = model_config_of(c);                        // 24 layers x 1,536, 12 heads, 2,048 tokens
    AdamW optimizer(GPT2Params::shapes(model_config), adamw_config_of(c), distributed.rank(),
                    distributed.world_size());
    GPT2Params params = params_of(optimizer, model_config);
    GPT2Params grads = grads_of(optimizer, model_config);
    Tensor::manual_seed(c.seed);
    gpt2_init_params(params, model_config);
    GPT2Activations activations(c.batch_size, c.seq_len, model_config);
    Tensor token_ids = Tensor::zeros({c.batch_size, c.seq_len}, DType::Int32);
    Tensor targets = Tensor::zeros({c.batch_size, c.seq_len}, DType::Int32);
    Tensor grads_slice = optimizer.all_grads().narrow(0, optimizer.slice_start(), optimizer.slice_size());
    Tensor grad_norm_block_sums = Tensor::zeros({2, GRAD_NORM_BLOCKS});
    GradNorm grad_norm(grad_norm_block_sums);
    char model_name_list[128];                                          // "float", then QK-norm and the softcap if on
    snprintf(model_name_list, sizeof(model_name_list), "float%s%s", model_config.qk_norm ? ", QK-norm" : "",
             model_config.logit_softcap > 0.0f ? ", logit softcap " : "");
    if (model_config.logit_softcap > 0.0f)
        snprintf(model_name_list + strlen(model_name_list), sizeof(model_name_list) - strlen(model_name_list), "%g",
                 model_config.logit_softcap);
    print_run(model_name_list, c, optimizer, micro_batches, train_loader, val_loader, distributed);

    // 3. from a checkpoint: its params (their own master), m, v, step count and the train loader's place
    int first_step = 0;
    if (!c.resume.empty()) {
        first_step = checkpoint_load(c.resume, c.steps, optimizer, train_loader, distributed);
        print0(distributed, "resumed from %s: %d steps done\n", c.resume.c_str(), first_step);
    }
    print0(distributed, "\n");

    // 4. the steps; the val loss before the first, then after every val_every steps and after the last
    float loss_before = val_loss(val_loader, token_ids, targets, params, activations, model_config, c.val_batches,
                                 distributed);
    print0(distributed, "step %5d | val loss %.4f\n", first_step, loss_before);
    auto run_started = std::chrono::steady_clock::now();
    for (int step = first_step; step < c.steps; step++) {
        auto started = std::chrono::steady_clock::now();
        double data_seconds_before = train_loader.seconds_reading();
        optimizer.all_grads().zero_();
        double loss_sum = 0.0;
        for (int micro_batch = 0; micro_batch < micro_batches; micro_batch++) {
            train_loader.next_batch(token_ids, targets);
            loss_sum += gpt2_train_step(grads, token_ids, targets, params, activations, model_config, micro_batches);
        }
        distributed.reduce_scatter_mean(optimizer.all_grads());        // this rank's slice: averaged over all
        grad_norm.compute(grads_slice, optimizer.grad_norm());         // the norm of this rank's slice...
        distributed.slice_norms_to_norm(optimizer.grad_norm());        // ...then of all of them
        float learning_rate = learning_rate_at(step, c);
        optimizer.set_learning_rate(learning_rate);
        optimizer.step();                                              // this rank's slice
        distributed.all_gather(optimizer.all_params());                // every slice to every rank
        float norm = optimizer.grad_norm().item<float>();              // waits for the GPU: the step is done
        float loss = distributed.mean_of_cpu_value((float)(loss_sum / micro_batches));
        double seconds = seconds_since(started);
        // data: this rank's batches of the step, file to GPU (a wait for the writer is the loader's own line)
        print0(distributed, "step %5d/%d | loss %.4f | norm %7.4f | lr %.2e | %6.0f ms | data %4.1f ms | %7.0f tokens/s\n",
               step + 1, c.steps, loss, norm, learning_rate, seconds * 1000.0,
               (train_loader.seconds_reading() - data_seconds_before) * 1000.0, c.tokens_per_step / seconds);

        int steps_done = step + 1;
        if (steps_done % c.val_every == 0 || steps_done == c.steps) {
            float loss_now = val_loss(val_loader, token_ids, targets, params, activations, model_config, c.val_batches,
                                      distributed);
            print0(distributed, "step %5d | val loss %.4f\n", steps_done, loss_now);
        }
        if (!c.checkpoint_dir.empty() && (steps_done % c.checkpoint_every == 0 || steps_done == c.steps)) {
            auto saving_started = std::chrono::steady_clock::now();
            checkpoint_save(c.checkpoint_dir, steps_done, c.steps, optimizer, train_loader, distributed,
                            c.keep_checkpoints);
            print0(distributed, "step %5d | checkpoint %s/%s (%s)\n", steps_done, c.checkpoint_dir.c_str(),
                   checkpoint_folder_name(steps_done).c_str(), duration_text(seconds_since(saving_started)).c_str());
        }
        print_progress(steps_done, first_step, c, seconds_since(run_started), distributed);
    }
    print0(distributed, "done: steps %d .. %d in %s\n", first_step + 1, c.steps,
           duration_text(seconds_since(run_started)).c_str());
    return 0;
}
