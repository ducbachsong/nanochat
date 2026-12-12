// mse_loss.cuh: the cost model's loss and its gradient: the mean of the squared differences between the predicted
// scores and the real ones. Every setting counts alike, whatever its shape.
//
//     tensor                               type in memory   shape
//     scores, scores_grad, real_scores     float            {settings}
//     loss                                 float            {1}
#ifndef MSE_LOSS_CUH
#define MSE_LOSS_CUH

#include <cstddef>

#include <cuda_runtime.h>

#include "cuda_common.h"
#include "../common/tensor.cuh"

// One block for the whole batch, its threads across the settings.
constexpr int mse_loss_threads_per_block = 256;

inline void mse_loss_forward_backward(const Tensor& loss, const Tensor& scores_grad, const Tensor& scores, const Tensor& real_scores);
static __global__ void mse_loss_forward_backward_kernel(float* loss, float* scores_grad, const float* scores, const float* real_scores, int settings);

/// Writes the loss and every score's gradient.
///
///   loss          {1} float: written
///   scores_grad   {settings} float: written
///   scores        {settings} float
///   real_scores   {settings} float
inline void mse_loss_forward_backward(const Tensor& loss, const Tensor& scores_grad, const Tensor& scores, const Tensor& real_scores) {
  const std::size_t settings = scores.numel();
  float* loss_data = loss.data();
  float* scores_grad_data = scores_grad.data();
  const float* scores_data = scores.data();
  const float* real_scores_data = real_scores.data();
  mse_loss_forward_backward_kernel<<<1, mse_loss_threads_per_block>>>(loss_data, scores_grad_data, scores_data, real_scores_data, static_cast<int>(settings));
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes the loss and the scores' gradients; one block for the whole batch.
///
///   loss                  {1}: written
///   scores_grad           {settings}: written
///   scores, real_scores   {settings}
///   settings              the size
static __global__ void mse_loss_forward_backward_kernel(float* loss, float* scores_grad, const float* scores, const float* real_scores, int settings) {
  //     loss = mean (score - real_score)²
  //     d loss / d score_i = 2 (score_i - real_score_i) / settings
  float squared_sum = 0.0f;
  for (int setting = threadIdx.x; setting < settings; setting += blockDim.x) {
    const float difference = scores[setting] - real_scores[setting];
    squared_sum += difference * difference;
    scores_grad[setting] = 2.0f * difference / static_cast<float>(settings);
  }
  squared_sum = block_reduce_sum(squared_sum);
  if (threadIdx.x == 0) loss[0] = squared_sum / static_cast<float>(settings);
}

#endif  // MSE_LOSS_CUH
