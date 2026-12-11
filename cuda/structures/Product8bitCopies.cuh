// Product8bitCopies.cuh — the 8-bit copies of the product's two sides, each E4M3 with one float scale for the whole side.
#ifndef PRODUCT_8BIT_COPIES_CUH
#define PRODUCT_8BIT_COPIES_CUH

#include <cstddef>
#include "../common/tensor.cuh"

/// The 8-bit copies of the product's two sides, each E4M3 with one float scale for the whole side.
struct Product8bitCopies {
    // The 8-bit copies of the product's two sides: left {rows, k} and right {columns, k}, each E4M3
    // with one float scale for the whole side, as round_8bit_per_tensor writes them and the product reads them. Made once for a size, used
    // by every call.
    Tensor left_8bit_tensor;             // {rows, k} E4M3
    Tensor left_scale_tensor;            // {1} float: every value's scale
    Tensor right_8bit_tensor;            // {columns, k} E4M3
    Tensor right_scale_tensor;           // {1} float: every value's scale

    Product8bitCopies() = default;
    /// Makes the copies, all 0, for output {rows, columns} with a sum of k (a multiple of ROUND_8BIT_ROW_LENGTH_MULTIPLE).
    Product8bitCopies(size_t rows_val, size_t columns_val, size_t k_val)
        : left_8bit_tensor(Tensor::zeros({rows_val, k_val}, DType::E4M3)),
          left_scale_tensor(Tensor::zeros({1})),
          right_8bit_tensor(Tensor::zeros({columns_val, k_val}, DType::E4M3)),
          right_scale_tensor(Tensor::zeros({1})) {}
};

#endif // PRODUCT_8BIT_COPIES_CUH
