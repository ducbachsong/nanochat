// shape_view.cuh: views of a kernel's inputs at a smaller shape. A run file makes its inputs once, at the largest shape
// the data set holds, and each run reads only the first values its own shape needs, so a new shape makes nothing.
#ifndef TUNER_SHAPE_VIEW_CUH
#define TUNER_SHAPE_VIEW_CUH

#include <cstddef>

#include "../../common/tensor.cuh"
#include "../../structures/Product8bitCopies.cuh"

namespace tuner {

inline Tensor make_shape_view(const Tensor& tensor, const Shape& shape);
inline Product8bitCopies make_copies_view(const Product8bitCopies& copies, std::size_t m, std::size_t n, std::size_t k);

/// Returns the tensor's first values as a tensor of a smaller shape, on the same GPU memory: nothing is copied, and
/// the memory stays the tensor's.
///
///   tensor   the tensor made at the largest shape
///   shape    the smaller shape; its values must be no more than the tensor's
inline Tensor make_shape_view(const Tensor& tensor, const Shape& shape) {
  std::size_t view_value_count = 1;
  for (const std::size_t dim_size : shape) view_value_count *= dim_size;
  // Read in row order, the first values of a {rows, columns} tensor are a whole tensor of any shape with fewer values.
  const std::size_t value_count = tensor.numel();
  const Shape flat_shape = {value_count};
  const Tensor flat_tensor = tensor.view(flat_shape);
  const Tensor first_values = flat_tensor.narrow(0, 0, view_value_count);
  return first_values.view(shape);
}

/// Returns the 8-bit copies as copies for a smaller product: each side's first values, with the same scales.
///
///   copies   the copies made at the largest shape
///   m        the product's rows, the left side's rows
///   n        the product's columns, the right side's rows
///   k        the length of each sum, each side's columns
inline Product8bitCopies make_copies_view(const Product8bitCopies& copies, std::size_t m, std::size_t n, std::size_t k) {
  const Shape left_shape = {m, k};
  const Shape right_shape = {n, k};
  Product8bitCopies copies_view;
  copies_view.left_8bit_tensor = make_shape_view(copies.left_8bit_tensor, left_shape);
  copies_view.left_scale_tensor = copies.left_scale_tensor;
  copies_view.right_8bit_tensor = make_shape_view(copies.right_8bit_tensor, right_shape);
  copies_view.right_scale_tensor = copies.right_scale_tensor;
  return copies_view;
}

}  // namespace tuner

#endif  // TUNER_SHAPE_VIEW_CUH
