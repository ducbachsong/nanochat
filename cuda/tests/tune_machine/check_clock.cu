// check_clock.cu — can this machine hold the SM clock still while the tuner times its settings: with nothing locked
// (the machine's own clock fixed), by locking it (NVML, as root), or not at all; and at which clock. The load is
// qkv_8bit at its kernel file's setting, as hard on the power as the searches' products. The last line is for scripts
// (run_search.sh): clock_mode=fixed|locked|varies clock_mhz=<MHz>.
//
// | command                        | what it does                                                                          |
// |--------------------------------|---------------------------------------------------------------------------------------|
// | ./bin/check_clock              | the check; a lock it finds is let go at the end                                       |
// | ./bin/check_clock --keep       | the check; the lock found is kept for the searches (run_search.sh lets it go after)  |
// | ./bin/check_clock --lock 1395  | locks at that clock, checks it holds under the load, keeps it                         |
// | ./bin/check_clock --reset      | lets the lock go: the GPU's own boost again                                           |
// | --seconds 3, --tolerance 15    | each trial's load; how far (MHz) a reading may be from the clock and still hold     |
// | --tokens 16384, --width 2048   | the load's shape: qkv's {tokens, 3 x width} output with a sum of width                |
//
//     nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a cuda/tests/tune_machine/check_clock.cu -o bin/check_clock
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../../kernels/prod/qkv_8bit.cuh"
#include "../tune_helpers.h"          // gpu_milliseconds, warm_up_gpu
#include "sm_clock.h"                 // NVML: the SM clock read, sampled, locked

#define CHECK_PROBE_SHARE 0.8         // the probe lock: this share of the free clock's lowest, a clock the power holds

/// The load: qkv_8bit's operands, copies and output at one shape.
struct ClockLoad {
    Tensor output_tensor, bias_tensor;
    Qkv8bitCopies copies_val;

    /// Makes the load's tensors (random) and rounds its copies once.
    ///
    ///   tokens_val, width_val   the shape: output {tokens, 3 x width}, a sum of width
    ClockLoad(size_t tokens_val, size_t width_val)
        : output_tensor(Tensor::zeros({tokens_val, 3 * width_val}, DType::BFloat16)),
          bias_tensor(Tensor::randn({3 * width_val}, DType::BFloat16)),
          copies_val(tokens_val, 3 * width_val, width_val) {
        Tensor input_tensor = Tensor::randn({tokens_val, width_val}, DType::BFloat16);
        Tensor weight_tensor = Tensor::randn({3 * width_val, width_val}, DType::BFloat16);
        qkv_8bit_round(copies_val, input_tensor, weight_tensor);
    }
    /// Runs the product once.
    void run(void) const { qkv_8bit_rounded(output_tensor, bias_tensor, copies_val); }
};

/// One trial: the load run for a while, the SM clock sampled under it, the product's time.
struct ClockTrial {
    SmClockRange range;
    double milliseconds = 0.0;        // a product's, on average
};

/// Runs the load for seconds_val (after warm_up_gpu's second), the SM clock sampled the whole time.
///
///   load_val      the load
///   seconds_val   how long
static ClockTrial run_trial(const ClockLoad& load_val, double seconds_val) {
    auto run_val = [&] { load_val.run(); };
    warm_up_gpu(run_val);
    ClockTrial trial_val;
    SmClockSampler sampler_val;
    sampler_val.start();
    double total_val = 0.0;
    long long runs_val = 0;
    while (total_val < seconds_val * MILLISECONDS_PER_SECOND) {
        total_val += gpu_milliseconds(run_val);
        runs_val++;
    }
    trial_val.range = sampler_val.stop();
    trial_val.milliseconds = total_val / std::max(runs_val, 1LL);
    return trial_val;
}

/// Tells if a trial's clock held at a target: every reading within tolerance_val of it.
///
///   trial_val       the trial
///   target_val      the clock (MHz)
///   tolerance_val   MHz
static bool held_at(const ClockTrial& trial_val, unsigned target_val, unsigned tolerance_val) {
    return trial_val.range.samples > 0 && trial_val.range.lowest + tolerance_val >= target_val &&
           trial_val.range.highest <= target_val + tolerance_val;
}

/// Prints a trial: its readings' spread and the product's time.
///
///   label_ptr   what was tried
///   trial_val   the trial
static void print_trial(const char* label_ptr, const ClockTrial& trial_val) {
    printf("  %-30s SM clock %u to %u MHz (mean %.0f, %d readings), qkv %.4f ms\n", label_ptr, trial_val.range.lowest,
           trial_val.range.highest, trial_val.range.mean(), trial_val.range.samples, trial_val.milliseconds);
    fflush(stdout);
}

/// Prints the scripts' line and gives the exit code.
///
///   mode_ptr        fixed, locked or varies
///   megahertz_val   the clock the searches time at (0: none)
static int report(const char* mode_ptr, unsigned megahertz_val) {
    printf("clock_mode=%s clock_mhz=%u\n", mode_ptr, megahertz_val);
    return 0;
}

int main(int argc, char** argv) {
    // 1. the options
    bool keep_val = false, reset_val = false;
    unsigned lock_val = 0, tolerance_val = 15;
    double seconds_val = 3.0;
    size_t tokens_val = 16384, width_val = 2048;
    for (int i = 1; i < argc; i++) {
        std::string name_val = argv[i];
        bool has_value_val = i + 1 < argc;
        if (name_val == "--keep") keep_val = true;
        else if (name_val == "--reset") reset_val = true;
        else if (name_val == "--lock" && has_value_val) lock_val = (unsigned)atoi(argv[++i]);
        else if (name_val == "--tolerance" && has_value_val) tolerance_val = (unsigned)atoi(argv[++i]);
        else if (name_val == "--seconds" && has_value_val) seconds_val = atof(argv[++i]);
        else if (name_val == "--tokens" && has_value_val) tokens_val = (size_t)atoll(argv[++i]);
        else if (name_val == "--width" && has_value_val) width_val = (size_t)atoll(argv[++i]);
        else {
            fprintf(stderr, "usage: %s [--keep] [--lock MHz] [--reset] [--seconds 3] [--tolerance 15] [--tokens 16384] [--width 2048]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }

    // 2. NVML and what the GPU says of its clocks
    SmClock& clock_val = sm_clock();
    if (!clock_val.ready) {
        printf("no NVML: %s; the clock cannot be read, so the searches time each setting against the default around it\n", clock_val.why_not.c_str());
        return report("varies", 0);
    }
    if (reset_val) {
        nvmlReturn_t result_val = reset_sm_clock();
        printf("let the SM clock go: %s\n", nvml_text(result_val));
        return result_val == NVML_SUCCESS ? 0 : EXIT_FAILURE;
    }
    cudaDeviceProp properties_val;
    cudaCheck(cudaGetDeviceProperties(&properties_val, 0));
    unsigned max_sm_val = 0, power_limit_val = 0;
    clock_val.max_clock_ptr(clock_val.device, NVML_CLOCK_SM, &max_sm_val);
    clock_val.power_limit_ptr(clock_val.device, &power_limit_val);
    std::vector<unsigned> supported_list = supported_sm_clocks();
    printf("%s: SM clock now %u MHz, at most %u; memory %u MHz; power limit %.0f W; %zu SM clocks it can be locked at (%u to %u)\n",
           properties_val.name, clock_megahertz(), max_sm_val, clock_megahertz(NVML_CLOCK_MEM), power_limit_val / 1000.0, supported_list.size(),
           supported_list.empty() ? 0 : supported_list.front(), supported_list.empty() ? 0 : supported_list.back());
    printf("the load: qkv_8bit at %zu tokens, width %zu, %.1f s a trial; a clock holds when every reading is within %u MHz of it\n", tokens_val,
           width_val, seconds_val, tolerance_val);
    ClockLoad load_val(tokens_val, width_val);

    // 3. --lock: that clock, checked, kept
    if (lock_val > 0) {
        nvmlReturn_t result_val = lock_sm_clock(lock_val);
        if (result_val != NVML_SUCCESS) {
            printf("cannot lock at %u MHz: %s%s\n", lock_val, nvml_text(result_val), result_val == NVML_ERROR_NO_PERMISSION ? " (run as root)" : "");
            return report("varies", 0);
        }
        ClockTrial trial_val = run_trial(load_val, seconds_val);
        print_trial(("locked at " + std::to_string(lock_val) + " MHz").c_str(), trial_val);
        if (held_at(trial_val, lock_val, tolerance_val)) return report("locked", lock_val);
        reset_sm_clock();
        printf("the clock did not hold at %u MHz (the power limit, or the machine keeps its own): let go\n", lock_val);
        return report("varies", 0);
    }

    // 4. nothing locked: does the machine hold its own clock under the load?
    reset_sm_clock();                                          // a lock left by an earlier run would look fixed
    ClockTrial free_val = run_trial(load_val, seconds_val);
    print_trial("nothing locked", free_val);
    bool fixed_val = free_val.range.samples > 0 && free_val.range.highest - free_val.range.lowest <= tolerance_val;

    // 5. can the clock be changed: a lock below the free clock's lowest (one the power holds), does the clock follow?
    std::vector<unsigned> under_list;                           // the supported clocks up to the free clock's highest
    for (unsigned megahertz_val : supported_list)
        if (megahertz_val <= std::max(free_val.range.highest, 1u)) under_list.push_back(megahertz_val);
    bool follows_val = false;
    size_t probe_index_val = 0;
    if (under_list.empty()) printf("the GPU lists no SM clock to lock at: it cannot be changed\n");
    else {
        unsigned probe_target_val = (unsigned)(CHECK_PROBE_SHARE * free_val.range.lowest);
        while (probe_index_val + 1 < under_list.size() && under_list[probe_index_val + 1] <= probe_target_val) probe_index_val++;
        nvmlReturn_t result_val = lock_sm_clock(under_list[probe_index_val]);
        if (result_val != NVML_SUCCESS)
            printf("the clock cannot be changed: %s%s\n", nvml_text(result_val), result_val == NVML_ERROR_NO_PERMISSION ? " (run as root to lock it)" : "");
        else {
            ClockTrial probe_val = run_trial(load_val, seconds_val);
            print_trial(("probe: locked at " + std::to_string(under_list[probe_index_val]) + " MHz").c_str(), probe_val);
            follows_val = held_at(probe_val, under_list[probe_index_val], tolerance_val);
            printf("the clock can be changed: %s\n", follows_val ? "yes, it follows the lock" : "no, the lock is taken but the clock keeps its own");
        }
        reset_sm_clock();
    }

    // 6. the verdict: the machine's own clock if it holds; else the highest lock that holds under the load (bisection
    // over the supported clocks from the probe's up: lower clocks draw less power, so a clock that holds holds below it)
    if (fixed_val) {
        unsigned megahertz_val = (unsigned)(free_val.range.mean() + 0.5);
        printf("the SM clock holds by itself at about %u MHz: the searches time at it, nothing locked\n", megahertz_val);
        return report("fixed", megahertz_val);
    }
    if (!follows_val) {
        printf("the SM clock moves under the load and cannot be locked: the searches time each setting against the default around it\n");
        return report("varies", 0);
    }
    size_t low_index_val = probe_index_val, high_index_val = under_list.size() - 1;   // low holds; the answer in [low, high]
    while (low_index_val < high_index_val) {
        size_t middle_index_val = (low_index_val + high_index_val + 1) / 2;
        lock_sm_clock(under_list[middle_index_val]);
        ClockTrial trial_val = run_trial(load_val, seconds_val);
        print_trial(("locked at " + std::to_string(under_list[middle_index_val]) + " MHz").c_str(), trial_val);
        if (held_at(trial_val, under_list[middle_index_val], tolerance_val)) low_index_val = middle_index_val;
        else high_index_val = middle_index_val - 1;
    }
    unsigned locked_val = under_list[low_index_val];
    if (keep_val) {
        lock_sm_clock(locked_val);
        printf("the highest clock that holds under the load: %u MHz, locked (./bin/check_clock --reset lets it go)\n", locked_val);
    } else {
        reset_sm_clock();
        printf("the highest clock that holds under the load: %u MHz (let go; --keep keeps it locked)\n", locked_val);
    }
    return report("locked", locked_val);
}
