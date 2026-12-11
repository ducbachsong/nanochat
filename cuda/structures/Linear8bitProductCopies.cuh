// Linear8bitProductCopies.cuh — the 8-bit copies of one product's two sides, as round_8bit writes them and
// wgmma_matmul_8bit reads them.
//
//     tensor           type in memory   shape
//     left_8bit        E4M3             {rows, k}
//     left_scales      float            {rows}
//     right_8bit       E4M3             {columns, k}
//     right_scales     float            {columns}
#ifndef LINEAR_8BIT_PRODUCT_COPIES_CUH
#define LINEAR_8BIT_PRODUCT_COPIES_CUH

#include "../common/tensor.cuh"

/// The 8-bit copies of one product's two sides, each E4M3 with one float scale per row.
struct Linear8bitProductCopies {
    // The 8-bit copies of one product's two sides: left {rows, k} and right {columns, k}, each E4M3
    // with one float scale per row, as round_8bit writes them and wgmma_matmul_8bit reads them.
    Tensor left_8bit_tensor;             // {rows, k} E4M3
    Tensor left_scales_tensor;           // {rows} float
    Tensor right_8bit_tensor;            // {columns, k} E4M3
    Tensor right_scales_tensor;          // {columns} float

    Linear8bitProductCopies() = default;
    Linear8bitProductCopies(size_t rows_val, size_t columns_val, size_t k_val);
};

/// Makes one product's 8-bit copies, all 0.
///
///   rows_val, columns_val   left's and right's rows: the product's shape
///   k_val                   the length summed over: a multiple of ROUND_8BIT_ROW_LENGTH_MULTIPLE
inline Linear8bitProductCopies::Linear8bitProductCopies(size_t rows_val, size_t columns_val, size_t k_val) {
    left_8bit_tensor = Tensor::zeros({rows_val, k_val}, DType::E4M3);
    left_scales_tensor = Tensor::zeros({rows_val});
    right_8bit_tensor = Tensor::zeros({columns_val, k_val}, DType::E4M3);
    right_scales_tensor = Tensor::zeros({columns_val});
}

#endif // LINEAR_8BIT_PRODUCT_COPIES_CUH
