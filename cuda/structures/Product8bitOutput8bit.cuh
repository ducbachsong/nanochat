// Product8bitOutput8bit.cuh — a product's output written straight in 8 bits: both copies the next products read, and
// their one scale.
#ifndef PRODUCT_8BIT_OUTPUT_8BIT_CUH
#define PRODUCT_8BIT_OUTPUT_8BIT_CUH

#include <cstddef>
#include "../common/tensor.cuh"

/// A product's output in 8 bits: both copies the next products read, and their one scale.
struct Product8bitOutput8bit {
    // The output in 8 bits, as a product's _output_8bit_at call writes it: both copies the next products read, their one
    // scale (a float in GPU memory, written here), and where that scale comes from. rows_8bit is the output as it
    // sits, turned_8bit the output turned; scale is both's.
    Tensor rows_8bit_tensor;                       // {rows, columns} E4M3: written
    Tensor scale_tensor;                           // {1} float: written, the one scale of both copies
    Tensor turned_8bit_tensor;                     // {columns, rows} E4M3: written
    const unsigned* scale_largest_ptr = nullptr;   // the largest |value| the scale is made from (a float's bits, in GPU memory)
    float margin_val = 1.0f;                       // ... times this (ROUND_8BIT_DELAYED_MARGIN for a delayed one)
    unsigned* next_largest_ptr = nullptr;          // this tensor's largest |value| maxed onto it (0 before), or nullptr
};

#endif // PRODUCT_8BIT_OUTPUT_8BIT_CUH
