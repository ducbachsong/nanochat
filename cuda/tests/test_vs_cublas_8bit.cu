// test_vs_cublas_8bit.cu — the one test of the trained kernels: each of the 8 8-bit products the tuner trains
// (cuda/kernels/prod/<product>_8bit.cuh, at the setting its #defines hold: the search's winner once pasted in) against
// cuBLAS in FP8 on the same values at a model's shape (16,384 tokens, width 1,536 by default). PyTorch's FP8 product:
// each side rounded to E4M3 with one scale a tensor (torchao's tensorwise float8), then torch::_scaled_mm (cuBLASLt)
// with fast accumulation, with what the product does besides (the bias, GELU, GELU's backward). For each product:
//     the check   its error against the exact product (float, from the same bfloat16 values) at most 1.5x cuBLAS FP8's:
//                 passes or fails
//     the times   rounding included, and the products alone (mine on its copies, cuBLASLt on inputs rounded once),
//                 TIMED_STEPS of each taking turns, steps WARM_UP_STEPS + 1 on averaged; TFLOP/s and the share of the
//                 H100's FP8 peak (twice its bfloat16 tensor-core peak)
// then a table of the 8. Built with libtorch (as PyTorch installs it) on an H100, run from the repo's root:
//
//     TORCH=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")
//     ABI=$(python -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
//     nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a cuda/tests/test_vs_cublas_8bit.cu -o bin/test_vs_cublas_8bit \
//         -D_GLIBCXX_USE_CXX11_ABI=$ABI -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
//         -L$TORCH/lib -Xlinker --no-as-needed -ltorch -ltorch_cuda -ltorch_cpu -lc10_cuda -lc10 -Xlinker -rpath=$TORCH/lib
//     ./bin/test_vs_cublas_8bit                 # 16,384 tokens, width 1,536
//     ./bin/test_vs_cublas_8bit 8192 1024       # another shape: <tokens> <width>
//
//     tensor                        type in memory     shape
//     input, output_grad            bfloat16           {rows, sum}
//     weight                        bfloat16           forwards {columns, sum}; input_grads {sum, columns}
//     bias                          bfloat16           {columns}
//     output, gelu_input            bfloat16           {rows, columns}
//     PyTorch's FP8 sides           E4M3, a scale      as their bfloat16 ones; the scale a float of one value

#include <torch/torch.h>              // torch::_scaled_mm, torch::gelu, torch::gelu_backward; before CUDA headers
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "../kernels/prod/qkv_8bit.cuh"
#include "../kernels/prod/attention_output_8bit.cuh"
#include "../kernels/prod/mlp_up_8bit.cuh"
#include "../kernels/prod/mlp_down_8bit.cuh"
#include "../kernels/prod/qkv_input_grad_8bit.cuh"
#include "../kernels/prod/attention_output_input_grad_8bit.cuh"
#include "../kernels/prod/mlp_up_input_grad_8bit.cuh"
#include "../kernels/prod/mlp_down_input_grad_8bit.cuh"
#include "common/test_helpers.h"      // print_test_name
#include "tune_helpers.h"             // gpu_milliseconds, warm_up_gpu, peak_bf16_flops, start_tune_log

#define DEFAULT_TOKENS 16384          // a training micro-batch: 8 rows of 2,048 tokens
#define DEFAULT_WIDTH 1536            // nanochat's d24
#define ERROR_ALLOWANCE 1.5           // mine's error against the exact product: at most this times cuBLAS FP8's
#define SIDES 4                       // mine and PyTorch's, rounding included; mine and cuBLASLt's, the products alone

// ── PyTorch ───────────────────────────────────────────────────────────────────

/// Makes a bfloat16 tensor with random values, mean 0 and standard deviation 1, made by PyTorch on the GPU.
///
///   shape_list   the tensor's shape
static Tensor random_bf16_tensor(const Shape& shape_list) {
    Tensor floats_tensor = Tensor::empty(shape_list);
    torch::Tensor values_tensor = torch::randn({(int64_t)floats_tensor.numel()}, torch::TensorOptions().device(torch::kCUDA));
    cudaCheck(cudaMemcpy(floats_tensor.data(), values_tensor.data_ptr<float>(), floats_tensor.numel() * sizeof(float), cudaMemcpyDeviceToDevice));
    return floats_tensor.to(DType::BFloat16);
}

/// Gives a PyTorch float tensor on the GPU with a copy of my bfloat16 tensor's values.
///
///   source_tensor   bfloat16
static torch::Tensor pytorch_float_copy_of(const Tensor& source_tensor) {
    Tensor floats_tensor = source_tensor.to(DType::Float32);
    std::vector<int64_t> sizes_list(source_tensor.shape().begin(), source_tensor.shape().end());
    return torch::from_blob(floats_tensor.data(), sizes_list, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA)).clone();
}

/// Gives a tensor rounded to FP8 E4M3 with one scale for the whole tensor, and that scale, as torchao's tensorwise float8.
///
///   tensor   bfloat16, on the GPU
static std::pair<torch::Tensor, torch::Tensor> pytorch_fp8_of(const torch::Tensor& tensor) {
    // The scale: its largest |value| / HARDWARE_E4M3_LARGEST, a float of one value, what torch::_scaled_mm multiplies
    // the sums back by; each value / scale, clamped to the E4M3 range, rounded.
    torch::Tensor scale_tensor = tensor.abs().max().to(torch::kFloat).clamp_min(1e-12) / HARDWARE_E4M3_LARGEST;   // 1e-12: a tensor of 0s
    torch::Tensor fp8_tensor = (tensor.to(torch::kFloat) / scale_tensor).clamp(-HARDWARE_E4M3_LARGEST, HARDWARE_E4M3_LARGEST).to(torch::kFloat8_e4m3fn);
    return {fp8_tensor, scale_tensor};
}

/// Gives cuBLASLt's FP8 product left · right_rowsᵀ in bfloat16 (torch::_scaled_mm, fast accumulation).
///
///   left_pair, right_rows_pair   E4M3 and their scales: {rows, sum} and {columns, sum}
///   bias_tensor                  bfloat16 {columns}, or undefined: none
static torch::Tensor cublas_fp8_product(const std::pair<torch::Tensor, torch::Tensor>& left_pair, const std::pair<torch::Tensor, torch::Tensor>& right_rows_pair,
                                        const torch::Tensor& bias_tensor) {
    // right_rows' turned view is column-major, as _scaled_mm takes its right side
    c10::optional<torch::Tensor> bias_val = bias_tensor.defined() ? c10::optional<torch::Tensor>(bias_tensor) : c10::nullopt;
    return torch::_scaled_mm(left_pair.first, right_rows_pair.first.t(), left_pair.second, right_rows_pair.second, bias_val, c10::nullopt,
                             torch::kBFloat16, true);
}

/// Gives ‖actual − exact‖ / ‖exact‖.
///
///   actual_tensor, exact_tensor   the same shape, any float type
static double error_of(const torch::Tensor& actual_tensor, const torch::Tensor& exact_tensor) {
    torch::Tensor exact_float_tensor = exact_tensor.to(torch::kFloat);
    return ((actual_tensor.to(torch::kFloat) - exact_float_tensor).norm() / exact_float_tensor.norm()).item<double>();
}

// ── the comparison ────────────────────────────────────────────────────────────

/// One product's run of the comparison: what is timed and checked.
struct Sides {
    std::function<void()> mine_whole, pytorch_whole;     // rounding included
    std::function<void()> mine_alone, cublas_alone;      // the products alone: mine on its copies, cuBLASLt on inputs rounded once
    std::function<torch::Tensor()> mine_output;          // mine's output after mine_whole
    torch::Tensor cublas_output, exact_output;           // PyTorch's FP8 output, and the exact one (float)
};

/// One product's line of the table at the end.
struct Line {
    std::string name;
    double milliseconds_list[SIDES];
    double peak_shares_list[SIDES];    // % of the FP8 peak
    double mine_error, cublas_error;
};

static std::vector<Line> lines_list;   // a product a line, in the order run
static double fp8_peak_flops_val;      // the H100's FP8 peak: twice its bfloat16 tensor-core peak

/// Checks and times one product against cuBLAS FP8, adds its line to the table.
///
///   name_ptr                            the product
///   rows_val, columns_val, sum_val      its output's rows and columns and its sum's length
///   extras_ptr                          what PyTorch's side does besides the product: "", " + GELU", " + GELU'"
///   sides                               its runs and outputs
static void compare_product(const char* name_ptr, size_t rows_val, size_t columns_val, size_t sum_val, const char* extras_ptr, const Sides& sides) {
    // 1. the check: both errors against the exact product
    sides.mine_whole();
    cudaCheck(cudaDeviceSynchronize());
    double mine_error_val = error_of(sides.mine_output(), sides.exact_output);
    double cublas_error_val = error_of(sides.cublas_output, sides.exact_output);
    print_test_name(name_ptr);
    printf("    output {%zu, %zu}, a sum of %zu: %.1f GFLOP\n", rows_val, columns_val, sum_val, 2.0 * rows_val * columns_val * sum_val / GIGA);
    bool close_val = mine_error_val <= ERROR_ALLOWANCE * cublas_error_val;
    printf("    the error against the exact product: mine %.5f, cuBLAS FP8 %.5f (at most %.1fx it)   %s\n", mine_error_val, cublas_error_val,
           ERROR_ALLOWANCE, close_val ? "ok" : "FAIL");
    fflush(stdout);
    // 2. the times: the four taking turns, the GPU's clock up first
    warm_up_gpu(sides.mine_whole);
    const std::function<void()>* runs_list[SIDES] = {&sides.mine_whole, &sides.pytorch_whole, &sides.mine_alone, &sides.cublas_alone};
    double totals_list[SIDES] = {};
    for (int step_index_val = 1; step_index_val <= TIMED_STEPS; step_index_val++)
        for (int side_index_val = 0; side_index_val < SIDES; side_index_val++) {
            float milliseconds_val = gpu_milliseconds(*runs_list[side_index_val]);
            if (step_index_val > WARM_UP_STEPS) totals_list[side_index_val] += milliseconds_val;
        }
    Line line_val = {name_ptr, {}, {}, mine_error_val, cublas_error_val};
    std::string pytorch_name_val = std::string("PyTorch FP8 (its rounding + cuBLASLt") + extras_ptr + ")";
    const char* names_list[SIDES] = {"mine, rounding included", pytorch_name_val.c_str(), "mine, the product alone", "cuBLASLt FP8, the product alone"};
    printf("    average of steps %d..%d:                         ms     TFLOP/s   of the FP8 peak\n", WARM_UP_STEPS + 1, TIMED_STEPS);
    for (int side_index_val = 0; side_index_val < SIDES; side_index_val++) {
        double milliseconds_val = totals_list[side_index_val] / (TIMED_STEPS - WARM_UP_STEPS);
        double flops_val = 2.0 * rows_val * columns_val * sum_val / (milliseconds_val / MILLISECONDS_PER_SECOND);
        line_val.milliseconds_list[side_index_val] = milliseconds_val;
        line_val.peak_shares_list[side_index_val] = 100.0 * flops_val / fp8_peak_flops_val;
        printf("        %-45s %9.4f   %8.1f   %6.1f%%\n", names_list[side_index_val], milliseconds_val, flops_val / TERA, 100.0 * flops_val / fp8_peak_flops_val);
    }
    printf("    cuBLAS FP8 takes %.2fx as long as mine, rounding included; %.2fx, the products alone\n", totals_list[1] / totals_list[0],
           totals_list[3] / totals_list[2]);
    lines_list.push_back(line_val);
    fflush(stdout);
    assert(close_val && "mine's error is printed above");
}

// ── the products ──────────────────────────────────────────────────────────────

/// A forward without GELU (qkv, attention_output, mlp_down): output = input · weightᵀ + bias.
///
///   name_ptr                         the product
///   rows_val, columns_val, sum_val   its sizes
///   whole_ptr, round_ptr, rounded_ptr   its kernel file's: rounding and product, the rounding, the product on the copies
template <typename Copies>
static void forward_product(const char* name_ptr, size_t rows_val, size_t columns_val, size_t sum_val,
                            void (*whole_ptr)(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Copies&),
                            void (*round_ptr)(const Copies&, const Tensor&, const Tensor&),
                            void (*rounded_ptr)(const Tensor&, const Tensor&, const Copies&)) {
    Tensor input_tensor = random_bf16_tensor({rows_val, sum_val}), weight_tensor = random_bf16_tensor({columns_val, sum_val});
    Tensor bias_tensor = random_bf16_tensor({columns_val}), output_tensor = Tensor::zeros({rows_val, columns_val}, DType::BFloat16);
    Copies copies_val(rows_val, columns_val, sum_val);
    round_ptr(copies_val, input_tensor, weight_tensor);
    torch::Tensor input_float = pytorch_float_copy_of(input_tensor), weight_float = pytorch_float_copy_of(weight_tensor);
    torch::Tensor bias_float = pytorch_float_copy_of(bias_tensor);
    torch::Tensor input_bf16 = input_float.to(torch::kBFloat16), weight_bf16 = weight_float.to(torch::kBFloat16), bias_bf16 = bias_float.to(torch::kBFloat16);
    auto input_ready_pair = pytorch_fp8_of(input_bf16), weight_ready_pair = pytorch_fp8_of(weight_bf16);
    Sides sides;
    sides.mine_whole = [&] { whole_ptr(output_tensor, input_tensor, weight_tensor, bias_tensor, copies_val); };
    sides.pytorch_whole = [&] { cublas_fp8_product(pytorch_fp8_of(input_bf16), pytorch_fp8_of(weight_bf16), bias_bf16); };
    sides.mine_alone = [&] { rounded_ptr(output_tensor, bias_tensor, copies_val); };
    sides.cublas_alone = [&] { cublas_fp8_product(input_ready_pair, weight_ready_pair, bias_bf16); };
    sides.mine_output = [&] { return pytorch_float_copy_of(output_tensor); };
    sides.cublas_output = cublas_fp8_product(input_ready_pair, weight_ready_pair, bias_bf16);
    sides.exact_output = torch::matmul(input_float, weight_float.t()) + bias_float;
    compare_product(name_ptr, rows_val, columns_val, sum_val, "", sides);
}

/// mlp_up: gelu_input = input · weightᵀ + bias, gelu_output = GELU(gelu_input) (tanh's); gelu_output checked.
///
///   rows_val, columns_val, sum_val   its sizes
static void mlp_up_product(size_t rows_val, size_t columns_val, size_t sum_val) {
    Tensor input_tensor = random_bf16_tensor({rows_val, sum_val}), weight_tensor = random_bf16_tensor({columns_val, sum_val});
    Tensor bias_tensor = random_bf16_tensor({columns_val});
    Tensor gelu_input_tensor = Tensor::zeros({rows_val, columns_val}, DType::BFloat16), gelu_output_tensor = Tensor::zeros({rows_val, columns_val}, DType::BFloat16);
    MlpUp8bitCopies copies_val(rows_val, columns_val, sum_val);
    mlp_up_8bit_round(copies_val, input_tensor, weight_tensor);
    torch::Tensor input_float = pytorch_float_copy_of(input_tensor), weight_float = pytorch_float_copy_of(weight_tensor);
    torch::Tensor bias_float = pytorch_float_copy_of(bias_tensor);
    torch::Tensor input_bf16 = input_float.to(torch::kBFloat16), weight_bf16 = weight_float.to(torch::kBFloat16), bias_bf16 = bias_float.to(torch::kBFloat16);
    auto input_ready_pair = pytorch_fp8_of(input_bf16), weight_ready_pair = pytorch_fp8_of(weight_bf16);
    Sides sides;
    sides.mine_whole = [&] { mlp_up_8bit(gelu_input_tensor, gelu_output_tensor, input_tensor, weight_tensor, bias_tensor, copies_val); };
    sides.pytorch_whole = [&] { torch::gelu(cublas_fp8_product(pytorch_fp8_of(input_bf16), pytorch_fp8_of(weight_bf16), bias_bf16), "tanh"); };
    sides.mine_alone = [&] { mlp_up_8bit_rounded(gelu_input_tensor, gelu_output_tensor, bias_tensor, copies_val); };
    sides.cublas_alone = [&] { torch::gelu(cublas_fp8_product(input_ready_pair, weight_ready_pair, bias_bf16), "tanh"); };
    sides.mine_output = [&] { return pytorch_float_copy_of(gelu_output_tensor); };
    sides.cublas_output = torch::gelu(cublas_fp8_product(input_ready_pair, weight_ready_pair, bias_bf16), "tanh");
    sides.exact_output = torch::gelu(torch::matmul(input_float, weight_float.t()) + bias_float, "tanh");
    compare_product("mlp_up", rows_val, columns_val, sum_val, " + GELU", sides);
}

/// An input_grad without GELU (qkv_input_grad, attention_output_input_grad, mlp_up_input_grad): input_grad =
/// output_grad · weight.
///
///   name_ptr                         the product
///   rows_val, columns_val, sum_val   its sizes
///   whole_ptr, round_ptr, rounded_ptr   its kernel file's: rounding and product, the rounding, the product on the copies
template <typename Copies>
static void input_grad_product(const char* name_ptr, size_t rows_val, size_t columns_val, size_t sum_val,
                               void (*whole_ptr)(const Tensor&, const Tensor&, const Tensor&, const Copies&),
                               void (*round_ptr)(const Copies&, const Tensor&, const Tensor&),
                               void (*rounded_ptr)(const Tensor&, const Copies&)) {
    Tensor output_grad_tensor = random_bf16_tensor({rows_val, sum_val}), weight_tensor = random_bf16_tensor({sum_val, columns_val});
    Tensor input_grad_tensor = Tensor::zeros({rows_val, columns_val}, DType::BFloat16);
    Copies copies_val(rows_val, columns_val, sum_val);
    round_ptr(copies_val, output_grad_tensor, weight_tensor);
    torch::Tensor grad_float = pytorch_float_copy_of(output_grad_tensor), weight_float = pytorch_float_copy_of(weight_tensor);
    torch::Tensor grad_bf16 = grad_float.to(torch::kBFloat16), weight_rows_bf16 = weight_float.t().contiguous().to(torch::kBFloat16);   // {columns, sum}
    auto grad_ready_pair = pytorch_fp8_of(grad_bf16), weight_ready_pair = pytorch_fp8_of(weight_rows_bf16);
    Sides sides;
    sides.mine_whole = [&] { whole_ptr(input_grad_tensor, output_grad_tensor, weight_tensor, copies_val); };
    sides.pytorch_whole = [&] {     // the weight turned in its rounding, as torchao's backward
        cublas_fp8_product(pytorch_fp8_of(grad_bf16), pytorch_fp8_of(weight_float.t().contiguous().to(torch::kBFloat16)), torch::Tensor());
    };
    sides.mine_alone = [&] { rounded_ptr(input_grad_tensor, copies_val); };
    sides.cublas_alone = [&] { cublas_fp8_product(grad_ready_pair, weight_ready_pair, torch::Tensor()); };
    sides.mine_output = [&] { return pytorch_float_copy_of(input_grad_tensor); };
    sides.cublas_output = cublas_fp8_product(grad_ready_pair, weight_ready_pair, torch::Tensor());
    sides.exact_output = torch::matmul(grad_float, weight_float);
    compare_product(name_ptr, rows_val, columns_val, sum_val, "", sides);
}

/// mlp_down_input_grad: gelu_input_grad = (output_grad · weight) x GELU'(gelu_input) (tanh's).
///
///   rows_val, columns_val, sum_val   its sizes
static void mlp_down_input_grad_product(size_t rows_val, size_t columns_val, size_t sum_val) {
    Tensor output_grad_tensor = random_bf16_tensor({rows_val, sum_val}), weight_tensor = random_bf16_tensor({sum_val, columns_val});
    Tensor gelu_input_tensor = random_bf16_tensor({rows_val, columns_val});
    Tensor gelu_input_grad_tensor = Tensor::zeros({rows_val, columns_val}, DType::BFloat16);
    MlpDownInputGrad8bitCopies copies_val(rows_val, columns_val, sum_val);
    mlp_down_input_grad_8bit_round(copies_val, output_grad_tensor, weight_tensor);
    torch::Tensor grad_float = pytorch_float_copy_of(output_grad_tensor), weight_float = pytorch_float_copy_of(weight_tensor);
    torch::Tensor gelu_input_float = pytorch_float_copy_of(gelu_input_tensor), gelu_input_bf16 = gelu_input_float.to(torch::kBFloat16);
    torch::Tensor grad_bf16 = grad_float.to(torch::kBFloat16), weight_rows_bf16 = weight_float.t().contiguous().to(torch::kBFloat16);
    auto grad_ready_pair = pytorch_fp8_of(grad_bf16), weight_ready_pair = pytorch_fp8_of(weight_rows_bf16);
    Sides sides;
    sides.mine_whole = [&] { mlp_down_input_grad_8bit(gelu_input_grad_tensor, output_grad_tensor, weight_tensor, gelu_input_tensor, copies_val); };
    sides.pytorch_whole = [&] {
        torch::Tensor product_tensor = cublas_fp8_product(pytorch_fp8_of(grad_bf16), pytorch_fp8_of(weight_float.t().contiguous().to(torch::kBFloat16)),
                                                          torch::Tensor());
        torch::gelu_backward(product_tensor, gelu_input_bf16, "tanh");
    };
    sides.mine_alone = [&] { mlp_down_input_grad_8bit_rounded(gelu_input_grad_tensor, gelu_input_tensor, copies_val); };
    sides.cublas_alone = [&] { torch::gelu_backward(cublas_fp8_product(grad_ready_pair, weight_ready_pair, torch::Tensor()), gelu_input_bf16, "tanh"); };
    sides.mine_output = [&] { return pytorch_float_copy_of(gelu_input_grad_tensor); };
    sides.cublas_output = torch::gelu_backward(cublas_fp8_product(grad_ready_pair, weight_ready_pair, torch::Tensor()), gelu_input_bf16, "tanh");
    sides.exact_output = torch::gelu_backward(torch::matmul(grad_float, weight_float), gelu_input_float, "tanh");
    compare_product("mlp_down_input_grad", rows_val, columns_val, sum_val, " + GELU'", sides);
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    // ./test_vs_cublas_8bit [<tokens> <width>]: the 8 products at that shape, as space.cuh sizes them
    if (argc != 1 && argc != 3) {
        fprintf(stderr, "usage: %s [<tokens> <width>]\n", argv[0]);
        return EXIT_FAILURE;
    }
    size_t T = argc == 3 ? (size_t)atol(argv[1]) : DEFAULT_TOKENS, W = argc == 3 ? (size_t)atol(argv[2]) : DEFAULT_WIDTH;
    start_tune_log(__FILE__);                   // the console, and cuda/tests/results/<GPU>/test_vs_cublas_8bit_<date>_<time>.txt
    cudaDeviceProp properties_val;
    cudaCheck(cudaGetDeviceProperties(&properties_val, 0));
    if (properties_val.major != 9 || properties_val.minor != 0) {
        fprintf(stderr, "error: the products need an H100 (compute 9.0); this is %s (%d.%d)\n", properties_val.name, properties_val.major, properties_val.minor);
        return EXIT_FAILURE;
    }
    if (std::string(properties_val.name).find("H100") == std::string::npos)
        printf("note: %s, not an H100: the kernels are trained for an H100\n", properties_val.name);
    fp8_peak_flops_val = 2.0 * peak_bf16_flops();
    printf("%zu tokens, width %zu; the FP8 peak %.0f TFLOP/s\n", T, W, fp8_peak_flops_val / TERA);
    torch::manual_seed(0);

    // the forwards {T, columns}, the input_grads {T, W} with the forward's columns as the sum (space.cuh's sizes)
    forward_product<Qkv8bitCopies>("qkv", T, 3 * W, W, qkv_8bit, qkv_8bit_round, qkv_8bit_rounded);
    forward_product<AttentionOutput8bitCopies>("attention_output", T, W, W, attention_output_8bit, attention_output_8bit_round,
                                               attention_output_8bit_rounded);
    mlp_up_product(T, 4 * W, W);
    forward_product<MlpDown8bitCopies>("mlp_down", T, W, 4 * W, mlp_down_8bit, mlp_down_8bit_round, mlp_down_8bit_rounded);
    input_grad_product<QkvInputGrad8bitCopies>("qkv_input_grad", T, W, 3 * W, qkv_input_grad_8bit, qkv_input_grad_8bit_round,
                                               qkv_input_grad_8bit_rounded);
    input_grad_product<AttentionOutputInputGrad8bitCopies>("attention_output_input_grad", T, W, W, attention_output_input_grad_8bit,
                                                           attention_output_input_grad_8bit_round, attention_output_input_grad_8bit_rounded);
    input_grad_product<MlpUpInputGrad8bitCopies>("mlp_up_input_grad", T, W, 4 * W, mlp_up_input_grad_8bit, mlp_up_input_grad_8bit_round,
                                                 mlp_up_input_grad_8bit_rounded);
    mlp_down_input_grad_product(T, 4 * W, W);

    // the table: rounding included, then the products alone
    printf("\nrounding included, then the products alone; %% of the FP8 peak; x: cuBLAS's time over mine (more than 1: mine is faster)\n");
    printf("%-28s %9s %7s %9s %7s %7s   %9s %7s %9s %7s %7s   %9s %10s\n", "product", "mine ms", "%", "cuBLAS", "%", "x", "alone ms", "%",
           "cuBLAS", "%", "x", "mine err", "cuBLAS err");
    for (const Line& line_val : lines_list) {
        printf("%-28s", line_val.name.c_str());
        for (int pair_index_val = 0; pair_index_val < SIDES; pair_index_val += 2)
            printf(" %9.4f %6.1f%% %9.4f %6.1f%% %6.2fx  ", line_val.milliseconds_list[pair_index_val], line_val.peak_shares_list[pair_index_val],
                   line_val.milliseconds_list[pair_index_val + 1], line_val.peak_shares_list[pair_index_val + 1],
                   line_val.milliseconds_list[pair_index_val + 1] / line_val.milliseconds_list[pair_index_val]);
        printf(" %9.5f %10.5f\n", line_val.mine_error, line_val.cublas_error);
    }
    printf("\nall 8 checks passed\n");
    return 0;
}
