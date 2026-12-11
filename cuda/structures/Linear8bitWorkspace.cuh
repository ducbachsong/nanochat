// Linear8bitWorkspace.cuh — what an 8-bit linear layer's copies live in: one Linear8bitProductCopies for each of its
// three products, made once for a size and used by every call.
#ifndef LINEAR_8BIT_WORKSPACE_CUH
#define LINEAR_8BIT_WORKSPACE_CUH

#include "Linear8bitProductCopies.cuh"

/// What the layer's 8-bit copies live in, one set per product: made once for a size, used by every call.
struct Linear8bitWorkspace {
    // Only used inside a call, so one is enough for all the layers of a model that have the same sizes.
    Linear8bitProductCopies output_copies;        // output:      input {rows, in},        weight {out, in}
    Linear8bitProductCopies input_grad_copies;    // input_grad:  output_grad {rows, out}, weight turned {in, out}
    Linear8bitProductCopies weight_grad_copies;   // weight_grad: output_grad turned {out, rows}, input turned {in, rows}

    Linear8bitWorkspace() = default;
    Linear8bitWorkspace(size_t rows_val, size_t in_features_val, size_t out_features_val);
};

// (rows x out_features + out_features x in_features) + (rows x out_features + in_features x out_features) +
// (out_features x rows + in_features x rows) bytes of E4M3s, and a float per row of each.
/// Makes the copies of the layer's three products, all 0.
///
///   rows_val                            batch_size x seq_len
///   in_features_val, out_features_val   the layer's
inline Linear8bitWorkspace::Linear8bitWorkspace(size_t rows_val, size_t in_features_val, size_t out_features_val)
    : output_copies(rows_val, out_features_val, in_features_val),
      input_grad_copies(rows_val, in_features_val, out_features_val),
      weight_grad_copies(out_features_val, in_features_val, rows_val) {}

#endif // LINEAR_8BIT_WORKSPACE_CUH
