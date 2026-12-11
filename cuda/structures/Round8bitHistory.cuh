// Round8bitHistory.cuh — what round_8bit_per_tensor keeps for one place in a model from call to call.
//
//     tensor     type in memory      shape
//     largest    float, as its bits  {2}
#ifndef ROUND_8BIT_HISTORY_CUH
#define ROUND_8BIT_HISTORY_CUH

#include <cstddef>
#include "../common/tensor.cuh"

/// What round_8bit_per_tensor keeps for one place in a model from call to call.
struct Round8bitHistory {
    // What round_8bit_per_tensor keeps for one place in a model (one tensor of one layer) from call to call: the largest
    // |value| of the tensor it rounded last, and of the one before, in GPU memory (the float's bits, in turns).
    Tensor largest_tensor = Tensor::zeros({2});             // the last two tensors' largest |value|, as float bits
    mutable size_t calls_val = 0;                           // tensors rounded here so far: the last one's slot is (calls - 1) % 2
};

#endif // ROUND_8BIT_HISTORY_CUH
