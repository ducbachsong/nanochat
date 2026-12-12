// SmClock.h: the NVML functions the tuner calls to hold the GPU's SM clock still and read it, and the GPU they work on.
#ifndef TUNER_STRUCTURES_SM_CLOCK_H
#define TUNER_STRUCTURES_SM_CLOCK_H

#include <nvml.h>

namespace tuner {

/// NVML's functions for the SM clock, taken from the driver's library while the program runs, and CUDA device 0's
/// handle in NVML.
class SmClock {
 private:
  nvmlDevice_t device_ = nullptr;  // CUDA device 0, found in NVML by its PCI id, since NVML's order need not be CUDA's.
  decltype(&nvmlDeviceGetClockInfo) read_clock_function_ = nullptr;  // Reads a clock's MHz now.
  decltype(&nvmlDeviceSetGpuLockedClocks) lock_clock_function_ = nullptr;  // Holds the SM clock between two MHz.
  decltype(&nvmlDeviceResetGpuLockedClocks) reset_clock_function_ = nullptr;  // Lets the SM clock move again.
  decltype(&nvmlErrorString) error_text_function_ = nullptr;  // Gives an NVML answer's text.

 public:
  nvmlDevice_t get_device() const { return device_; }
  void set_device(nvmlDevice_t device) { device_ = device; }
  decltype(&nvmlDeviceGetClockInfo) get_read_clock_function() const { return read_clock_function_; }
  void set_read_clock_function(decltype(&nvmlDeviceGetClockInfo) read_clock_function) { read_clock_function_ = read_clock_function; }
  decltype(&nvmlDeviceSetGpuLockedClocks) get_lock_clock_function() const { return lock_clock_function_; }
  void set_lock_clock_function(decltype(&nvmlDeviceSetGpuLockedClocks) lock_clock_function) { lock_clock_function_ = lock_clock_function; }
  decltype(&nvmlDeviceResetGpuLockedClocks) get_reset_clock_function() const { return reset_clock_function_; }
  void set_reset_clock_function(decltype(&nvmlDeviceResetGpuLockedClocks) reset_clock_function) { reset_clock_function_ = reset_clock_function; }
  decltype(&nvmlErrorString) get_error_text_function() const { return error_text_function_; }
  void set_error_text_function(decltype(&nvmlErrorString) error_text_function) { error_text_function_ = error_text_function; }
};

}  // namespace tuner

#endif  // TUNER_STRUCTURES_SM_CLOCK_H
