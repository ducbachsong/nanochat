// kernel_copy.cu: one compiled copy of a kernel, the same file for every kernel.
//
// The builder compiles this file once for each combination of the kernel's compiled knobs, each time into its own
// object file, with the knobs as KNOB_ macros. It does not include a run file itself: the build puts the kernel's run
// file in front of it (nvcc -include), which gives add_kernel_copy and KERNEL_COMPILED_KNOBS. When the program starts,
// each object file adds its copy to kernel_copies(), so the program can find the copy for any setting.

namespace tuner {
// The names inside are private to this object file, so the many copies linked together do not clash.
namespace {

// Set when the program starts, before main runs: setting it adds this file's copy to the table.
const bool is_added = add_kernel_copy<KERNEL_COMPILED_KNOBS>();

}  // namespace
}  // namespace tuner
