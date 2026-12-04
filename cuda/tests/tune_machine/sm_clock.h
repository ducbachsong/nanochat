// sm_clock.h — the GPU's SM clock through NVML, for the collectors and check_clock: reading it, sampling it while
// work runs, locking it. NVML is opened at run time (libnvidia-ml.so.1, the driver's), so no build needs a link flag;
// without it every reading is 0 and nothing locks.
//
// | name             | what it holds                                                                        |
// |------------------|--------------------------------------------------------------------------------------|
// | SmClock          | NVML's functions and CUDA device 0's handle; why_not when NVML is missing            |
// | SmClockRange     | a sampled stretch: the lowest and highest SM clock (MHz), their sum and count        |
// | SmClockSampler   | a thread reading the SM clock every SM_CLOCK_SAMPLE_MICROSECONDS while work runs     |
#ifndef SM_CLOCK_H
#define SM_CLOCK_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>                       // abs
#include <dlfcn.h>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include <nvml.h>                        // the types and the functions' signatures only: the functions come from dlsym

#define SM_CLOCK_SAMPLE_MICROSECONDS 200   // the sampler's period
#define SM_CLOCK_PCI_ID_LENGTH 32          // cudaDeviceGetPCIBusId's text: "0000:00:00.0" and room

/// NVML's functions the tuner uses and CUDA device 0's handle.
struct SmClock {
    bool ready = false;                  // NVML opened and the device found
    std::string why_not;                 // else why
    nvmlDevice_t device = nullptr;
    decltype(&nvmlDeviceGetClockInfo) clock_ptr = nullptr;
    decltype(&nvmlDeviceGetMaxClockInfo) max_clock_ptr = nullptr;
    decltype(&nvmlDeviceGetSupportedMemoryClocks) memory_clocks_ptr = nullptr;
    decltype(&nvmlDeviceGetSupportedGraphicsClocks) graphics_clocks_ptr = nullptr;
    decltype(&nvmlDeviceSetGpuLockedClocks) lock_ptr = nullptr;
    decltype(&nvmlDeviceResetGpuLockedClocks) reset_ptr = nullptr;
    decltype(&nvmlDeviceGetPowerUsage) power_ptr = nullptr;
    decltype(&nvmlDeviceGetEnforcedPowerLimit) power_limit_ptr = nullptr;
    decltype(&nvmlErrorString) error_text_ptr = nullptr;
};

/// Gives NVML for CUDA device 0, opened on the first call.
static SmClock& sm_clock(void) {
    static SmClock clock_val = [] {
        // 1. the library and its functions
        SmClock opened_val;
        void* library_ptr = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (library_ptr == nullptr) {
            opened_val.why_not = "no libnvidia-ml.so.1 (the driver's NVML)";
            return opened_val;
        }
        auto init_ptr = (decltype(&nvmlInit_v2))dlsym(library_ptr, "nvmlInit_v2");
        auto handle_ptr = (decltype(&nvmlDeviceGetHandleByPciBusId_v2))dlsym(library_ptr, "nvmlDeviceGetHandleByPciBusId_v2");
        opened_val.clock_ptr = (decltype(&nvmlDeviceGetClockInfo))dlsym(library_ptr, "nvmlDeviceGetClockInfo");
        opened_val.max_clock_ptr = (decltype(&nvmlDeviceGetMaxClockInfo))dlsym(library_ptr, "nvmlDeviceGetMaxClockInfo");
        opened_val.memory_clocks_ptr = (decltype(&nvmlDeviceGetSupportedMemoryClocks))dlsym(library_ptr, "nvmlDeviceGetSupportedMemoryClocks");
        opened_val.graphics_clocks_ptr = (decltype(&nvmlDeviceGetSupportedGraphicsClocks))dlsym(library_ptr, "nvmlDeviceGetSupportedGraphicsClocks");
        opened_val.lock_ptr = (decltype(&nvmlDeviceSetGpuLockedClocks))dlsym(library_ptr, "nvmlDeviceSetGpuLockedClocks");
        opened_val.reset_ptr = (decltype(&nvmlDeviceResetGpuLockedClocks))dlsym(library_ptr, "nvmlDeviceResetGpuLockedClocks");
        opened_val.power_ptr = (decltype(&nvmlDeviceGetPowerUsage))dlsym(library_ptr, "nvmlDeviceGetPowerUsage");
        opened_val.power_limit_ptr = (decltype(&nvmlDeviceGetEnforcedPowerLimit))dlsym(library_ptr, "nvmlDeviceGetEnforcedPowerLimit");
        opened_val.error_text_ptr = (decltype(&nvmlErrorString))dlsym(library_ptr, "nvmlErrorString");
        if (!init_ptr || !handle_ptr || !opened_val.clock_ptr || !opened_val.max_clock_ptr || !opened_val.memory_clocks_ptr ||
            !opened_val.graphics_clocks_ptr || !opened_val.lock_ptr || !opened_val.reset_ptr || !opened_val.power_ptr ||
            !opened_val.power_limit_ptr || !opened_val.error_text_ptr) {
            opened_val.why_not = "libnvidia-ml.so.1 lacks a function the tuner uses (an old driver)";
            return opened_val;
        }
        // 2. CUDA device 0's handle: the same GPU by its PCI id (NVML's order need not be CUDA's)
        nvmlReturn_t result_val = init_ptr();
        if (result_val != NVML_SUCCESS) {
            opened_val.why_not = std::string("nvmlInit: ") + opened_val.error_text_ptr(result_val);
            return opened_val;
        }
        char pci_id_text[SM_CLOCK_PCI_ID_LENGTH] = {};
        if (cudaDeviceGetPCIBusId(pci_id_text, SM_CLOCK_PCI_ID_LENGTH, 0) != cudaSuccess) {
            opened_val.why_not = "cudaDeviceGetPCIBusId failed";
            return opened_val;
        }
        result_val = handle_ptr(pci_id_text, &opened_val.device);
        if (result_val != NVML_SUCCESS) {
            opened_val.why_not = std::string("no NVML device at ") + pci_id_text + ": " + opened_val.error_text_ptr(result_val);
            return opened_val;
        }
        opened_val.ready = true;
        return opened_val;
    }();
    return clock_val;
}

/// Gives a clock's MHz now (0 without NVML).
///
///   clock_type   NVML_CLOCK_SM or NVML_CLOCK_MEM
static unsigned clock_megahertz(nvmlClockType_t clock_type = NVML_CLOCK_SM) {
    SmClock& clock_val = sm_clock();
    unsigned megahertz_val = 0;
    if (clock_val.ready && clock_val.clock_ptr(clock_val.device, clock_type, &megahertz_val) != NVML_SUCCESS) megahertz_val = 0;
    return megahertz_val;
}

/// Gives the SM clocks the GPU can be locked at (MHz, smallest first) at its memory's current clock; empty without NVML.
static std::vector<unsigned> supported_sm_clocks(void) {
    SmClock& clock_val = sm_clock();
    std::vector<unsigned> clocks_list;
    if (!clock_val.ready) return clocks_list;
    unsigned memory_megahertz_val = clock_megahertz(NVML_CLOCK_MEM);
    unsigned count_val = 0;
    clock_val.memory_clocks_ptr(clock_val.device, &count_val, nullptr);           // the count first
    std::vector<unsigned> memory_clocks_list(std::max(count_val, 1u));
    if (clock_val.memory_clocks_ptr(clock_val.device, &count_val, memory_clocks_list.data()) == NVML_SUCCESS && count_val > 0) {
        // the supported memory clock nearest the current one: the SM clocks are listed for each
        memory_clocks_list.resize(count_val);
        memory_megahertz_val = *std::min_element(memory_clocks_list.begin(), memory_clocks_list.end(), [&](unsigned a, unsigned b) {
            return std::abs((int)a - (int)memory_megahertz_val) < std::abs((int)b - (int)memory_megahertz_val);
        });
    }
    count_val = 0;
    clock_val.graphics_clocks_ptr(clock_val.device, memory_megahertz_val, &count_val, nullptr);
    clocks_list.resize(std::max(count_val, 1u));
    if (clock_val.graphics_clocks_ptr(clock_val.device, memory_megahertz_val, &count_val, clocks_list.data()) != NVML_SUCCESS) count_val = 0;
    clocks_list.resize(count_val);
    std::sort(clocks_list.begin(), clocks_list.end());
    clocks_list.erase(std::unique(clocks_list.begin(), clocks_list.end()), clocks_list.end());
    return clocks_list;
}

/// Locks the SM clock at one MHz (both bounds); gives NVML's answer (NVML_ERROR_NO_PERMISSION: not root).
///
///   megahertz_val   the clock
static nvmlReturn_t lock_sm_clock(unsigned megahertz_val) {
    SmClock& clock_val = sm_clock();
    return clock_val.ready ? clock_val.lock_ptr(clock_val.device, megahertz_val, megahertz_val) : NVML_ERROR_UNINITIALIZED;
}

/// Lets the SM clock go: the GPU's own boost again.
static nvmlReturn_t reset_sm_clock(void) {
    SmClock& clock_val = sm_clock();
    return clock_val.ready ? clock_val.reset_ptr(clock_val.device) : NVML_ERROR_UNINITIALIZED;
}

/// Gives NVML's text for an answer.
///
///   result_val   the answer
static const char* nvml_text(nvmlReturn_t result_val) {
    SmClock& clock_val = sm_clock();
    return clock_val.error_text_ptr ? clock_val.error_text_ptr(result_val) : "NVML missing";
}

/// A sampled stretch of the SM clock.
struct SmClockRange {
    unsigned lowest = 0, highest = 0;    // MHz; 0: no sample (no NVML)
    double sum = 0.0;
    int samples = 0;

    /// Adds a reading.
    ///
    ///   megahertz_val   the SM clock read
    void add(unsigned megahertz_val) {
        if (megahertz_val == 0) return;
        lowest = samples ? std::min(lowest, megahertz_val) : megahertz_val;
        highest = samples ? std::max(highest, megahertz_val) : megahertz_val;
        sum += megahertz_val;
        samples++;
    }
    /// Gives the readings' mean (0 without one).
    double mean(void) const { return samples ? sum / samples : 0.0; }
};

/// Reads the SM clock on a thread while work runs: start before it, stop after it (after its GPU work is done).
class SmClockSampler {
  public:
    /// Starts sampling: a reading now and every SM_CLOCK_SAMPLE_MICROSECONDS.
    void start(void) {
        range_val = SmClockRange();
        if (!sm_clock().ready) return;
        range_val.add(clock_megahertz());
        running_flag = true;
        thread_val = std::thread([this] {
            while (running_flag.load()) {
                std::this_thread::sleep_for(std::chrono::microseconds(SM_CLOCK_SAMPLE_MICROSECONDS));
                range_val.add(clock_megahertz());
            }
        });
    }
    /// Stops sampling (a last reading now); gives the stretch.
    SmClockRange stop(void) {
        if (thread_val.joinable()) {
            running_flag = false;
            thread_val.join();
            range_val.add(clock_megahertz());
        }
        return range_val;
    }
    ~SmClockSampler() { stop(); }

  private:
    std::atomic<bool> running_flag{false};
    std::thread thread_val;
    SmClockRange range_val;              // written by the thread only while it runs
};

#endif
