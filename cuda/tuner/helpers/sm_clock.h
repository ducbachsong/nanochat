// sm_clock.h: holds the GPU's SM clock at one speed while the tuner times settings, and reads it. Left free, the clock
// moves with the GPU's power and heat, so the same setting times faster or slower from one moment to the next.
//
// NVML is opened while the program runs, from the driver's own library, so no build needs a link flag. Holding the
// clock needs root.
#ifndef TUNER_HELPERS_SM_CLOCK_H
#define TUNER_HELPERS_SM_CLOCK_H

#include <cstdlib>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nvml.h>

#include "../config/config.h"
#include "../structures/Error.h"
#include "../structures/SmClock.h"

namespace tuner {

// The driver's NVML library, and the names of the functions taken from it.
constexpr const char* nvml_library_name = "libnvidia-ml.so.1";
constexpr const char* nvml_init_name = "nvmlInit_v2";
constexpr const char* nvml_find_device_name = "nvmlDeviceGetHandleByPciBusId_v2";
constexpr const char* nvml_read_clock_name = "nvmlDeviceGetClockInfo";
constexpr const char* nvml_lock_clock_name = "nvmlDeviceSetGpuLockedClocks";
constexpr const char* nvml_reset_clock_name = "nvmlDeviceResetGpuLockedClocks";
constexpr const char* nvml_error_text_name = "nvmlErrorString";
constexpr const char* cuda_pci_id_name = "cudaDeviceGetPCIBusId";
// The GPU the tuner runs on, and room for its PCI id's text, such as 0000:01:00.0.
constexpr int cuda_device = 0;
constexpr int pci_id_length = 32;

inline SmClock open_sm_clock();
template <typename Function>
Function find_nvml_function(void* library, const char* name);
inline void lock_sm_clock(const SmClock& sm_clock, unsigned clock_mhz);
inline unsigned read_sm_clock_mhz(const SmClock& sm_clock);
inline bool is_sm_clock_held(unsigned clock_mhz);
inline void reset_sm_clock(const SmClock& sm_clock);

/// Opens NVML and finds the tuner's GPU in it.
inline SmClock open_sm_clock() {
  void* library = dlopen(nvml_library_name, RTLD_NOW);
  if (library == nullptr) throw Error(error_message::cannot_open, nvml_library_name);
  const auto init_function = find_nvml_function<decltype(&nvmlInit_v2)>(library, nvml_init_name);
  const auto find_device_function = find_nvml_function<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(library, nvml_find_device_name);
  const auto read_clock_function = find_nvml_function<decltype(&nvmlDeviceGetClockInfo)>(library, nvml_read_clock_name);
  const auto lock_clock_function = find_nvml_function<decltype(&nvmlDeviceSetGpuLockedClocks)>(library, nvml_lock_clock_name);
  const auto reset_clock_function = find_nvml_function<decltype(&nvmlDeviceResetGpuLockedClocks)>(library, nvml_reset_clock_name);
  const auto error_text_function = find_nvml_function<decltype(&nvmlErrorString)>(library, nvml_error_text_name);

  const nvmlReturn_t init_result = init_function();
  if (init_result != NVML_SUCCESS) {
    const char* error_text = error_text_function(init_result);
    throw Error(error_message::nvml_failed, nvml_init_name, error_text);
  }
  // The GPU is found by its PCI id, since NVML may number the GPUs in another order than CUDA.
  char pci_id[pci_id_length] = {};
  const cudaError_t pci_id_result = cudaDeviceGetPCIBusId(pci_id, pci_id_length, cuda_device);
  if (pci_id_result != cudaSuccess) {
    const char* error_text = cudaGetErrorString(pci_id_result);
    throw Error(error_message::cuda_failed, cuda_pci_id_name, error_text);
  }
  nvmlDevice_t device = nullptr;
  const nvmlReturn_t find_device_result = find_device_function(pci_id, &device);
  if (find_device_result != NVML_SUCCESS) {
    const char* error_text = error_text_function(find_device_result);
    throw Error(error_message::nvml_failed, nvml_find_device_name, pci_id, error_text);
  }

  SmClock sm_clock;
  sm_clock.set_device(device);
  sm_clock.set_read_clock_function(read_clock_function);
  sm_clock.set_lock_clock_function(lock_clock_function);
  sm_clock.set_reset_clock_function(reset_clock_function);
  sm_clock.set_error_text_function(error_text_function);
  return sm_clock;
}

/// Returns the function with this name from the NVML library.
///
///   Function   the function's type, from nvml.h
///   library    the NVML library, as dlopen gives it
///   name       the function's name
template <typename Function>
Function find_nvml_function(void* library, const char* name) {
  void* symbol = dlsym(library, name);
  if (symbol == nullptr) throw Error(error_message::not_found, name, nvml_library_name);
  return reinterpret_cast<Function>(symbol);
}

/// Holds the SM clock at clock_mhz until reset_sm_clock lets it go.
///
///   sm_clock    NVML's functions and the GPU, as open_sm_clock gives them
///   clock_mhz   the clock to hold, one of the GPU's own steps
inline void lock_sm_clock(const SmClock& sm_clock, unsigned clock_mhz) {
  const nvmlDevice_t device = sm_clock.get_device();
  const auto lock_clock_function = sm_clock.get_lock_clock_function();
  // The lowest and the highest clock allowed are the same, so the clock stays at exactly that one.
  const nvmlReturn_t lock_result = lock_clock_function(device, clock_mhz, clock_mhz);
  if (lock_result != NVML_SUCCESS) {
    const auto error_text_function = sm_clock.get_error_text_function();
    const char* error_text = error_text_function(lock_result);
    throw Error(error_message::nvml_failed, nvml_lock_clock_name, clock_mhz, error_text);
  }
}

/// Returns the SM clock's MHz now.
///
///   sm_clock   NVML's functions and the GPU, as open_sm_clock gives them
inline unsigned read_sm_clock_mhz(const SmClock& sm_clock) {
  const nvmlDevice_t device = sm_clock.get_device();
  const auto read_clock_function = sm_clock.get_read_clock_function();
  unsigned clock_mhz = 0;
  const nvmlReturn_t read_result = read_clock_function(device, NVML_CLOCK_SM, &clock_mhz);
  if (read_result != NVML_SUCCESS) {
    const auto error_text_function = sm_clock.get_error_text_function();
    const char* error_text = error_text_function(read_result);
    throw Error(error_message::nvml_failed, nvml_read_clock_name, error_text);
  }
  return clock_mhz;
}

/// Returns whether a clock reading is within held_clock_tolerance_mhz of held_sm_clock_mhz.
///
///   clock_mhz   the SM clock read, as read_sm_clock_mhz gives it
inline bool is_sm_clock_held(unsigned clock_mhz) {
  const int clock_difference_mhz = static_cast<int>(clock_mhz) - static_cast<int>(held_sm_clock_mhz);
  const int clock_distance_mhz = std::abs(clock_difference_mhz);
  return clock_distance_mhz <= held_clock_tolerance_mhz;
}

/// Lets the SM clock move again. It does nothing if NVML was never opened, and it never throws, since main also calls
/// it while it handles another error.
///
///   sm_clock   NVML's functions and the GPU, as open_sm_clock gives them
inline void reset_sm_clock(const SmClock& sm_clock) {
  const auto reset_clock_function = sm_clock.get_reset_clock_function();
  if (reset_clock_function == nullptr) return;
  const nvmlDevice_t device = sm_clock.get_device();
  reset_clock_function(device);
}

}  // namespace tuner

#endif  // TUNER_HELPERS_SM_CLOCK_H
