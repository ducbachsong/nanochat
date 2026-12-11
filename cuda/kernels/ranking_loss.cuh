// ranking_loss.cuh: the cost model's loss and its gradient. Settings are compared only within one shape, so the loss
// is worked out over each shape's group of settings: how far the scores' ranking is from the real one, plus a little
// squared error so the scores also stay near the real ones. The loss is the mean over the groups.
//
//     tensor                               type in memory   shape
//     scores, scores_grad, real_scores     float            {groups x settings_per_group}: one group after another
//     losses                               float            {groups}
#ifndef RANKING_LOSS_CUH
#define RANKING_LOSS_CUH

#include <cfloat>
#include <cstddef>

#include <cuda_runtime.h>

#include "cuda_common.h"
#include "../common/tensor.cuh"

// One block for each group, its threads across the group's settings.
constexpr int ranking_loss_threads_per_block = 256;

inline void ranking_loss_forward_backward(const Tensor& losses, const Tensor& scores_grad, const Tensor& scores, const Tensor& real_scores, std::size_t settings_per_group, float temperature, float regression_weight);
static __global__ void ranking_loss_forward_backward_kernel(float* losses, float* scores_grad, const float* scores, const float* real_scores, int settings_per_group, int groups, float temperature, float regression_weight);

/// Writes each group's loss and every score's gradient.
///
///   losses               {groups} float: written
///   scores_grad          {groups x settings_per_group} float: written, the gradient of the mean over the groups
///   scores               {groups x settings_per_group} float
///   real_scores          the same shape
///   settings_per_group   how many settings each group has
///   temperature          the ranking's softness: the smaller, the more only the fastest setting counts
///   regression_weight    the squared error's weight
inline void ranking_loss_forward_backward(const Tensor& losses, const Tensor& scores_grad, const Tensor& scores, const Tensor& real_scores, std::size_t settings_per_group, float temperature, float regression_weight) {
  const std::size_t groups = losses.numel();
  float* losses_data = losses.data();
  float* scores_grad_data = scores_grad.data();
  const float* scores_data = scores.data();
  const float* real_scores_data = real_scores.data();
  ranking_loss_forward_backward_kernel<<<static_cast<int>(groups), ranking_loss_threads_per_block>>>(losses_data, scores_grad_data, scores_data, real_scores_data, static_cast<int>(settings_per_group), static_cast<int>(groups), temperature, regression_weight);
  const cudaError_t launch_status = cudaGetLastError();
  cudaCheck(launch_status);
}

/// Writes one group's loss and its scores' gradients; one block for each group.
///
///   losses                {groups}: written
///   scores_grad           {groups x settings_per_group}: written
///   scores, real_scores   {groups x settings_per_group}
///   settings_per_group, groups               the sizes
///   temperature, regression_weight           as ranking_loss_forward_backward takes them
static __global__ void ranking_loss_forward_backward_kernel(float* losses, float* scores_grad, const float* scores, const float* real_scores, int settings_per_group, int groups, float temperature, float regression_weight) {
  // With p = softmax(real_score / temperature) and q = softmax(score / temperature):
  //     loss = sum p (log p - log q) + regression_weight x mean (score - real_score)²
  // The ranking part is KL(p || q): ListNet's -sum p log q less p's own entropy, so it is 0 when the scores rank the
  // settings as the real scores do, even when a group holds the same setting more than once.
  //     d loss / d score_i = (q_i - p_i) / temperature + regression_weight x 2 (score_i - real_score_i) / settings
  // each divided by the groups, since the loss is their mean.
  const std::size_t group_first = static_cast<std::size_t>(blockIdx.x) * settings_per_group;
  const float* group_scores = scores + group_first;
  const float* group_real_scores = real_scores + group_first;
  float* group_scores_grad = scores_grad + group_first;

  // 1. Each softmax's largest value and its sum of exponents.
  float largest_real = -FLT_MAX;
  float largest_score = -FLT_MAX;
  for (int setting = threadIdx.x; setting < settings_per_group; setting += blockDim.x) {
    largest_real = fmaxf(largest_real, group_real_scores[setting] / temperature);
    largest_score = fmaxf(largest_score, group_scores[setting] / temperature);
  }
  largest_real = block_reduce_max(largest_real);
  largest_score = block_reduce_max(largest_score);
  float real_exponent_sum = 0.0f;
  float score_exponent_sum = 0.0f;
  for (int setting = threadIdx.x; setting < settings_per_group; setting += blockDim.x) {
    real_exponent_sum += expf(group_real_scores[setting] / temperature - largest_real);
    score_exponent_sum += expf(group_scores[setting] / temperature - largest_score);
  }
  real_exponent_sum = block_reduce_sum(real_exponent_sum);
  score_exponent_sum = block_reduce_sum(score_exponent_sum);

  // 2. The loss's two parts, and the gradients.
  const float log_real_exponent_sum = logf(real_exponent_sum);
  const float log_score_exponent_sum = logf(score_exponent_sum);
  float ranking_part = 0.0f;
  float squared_part = 0.0f;
  for (int setting = threadIdx.x; setting < settings_per_group; setting += blockDim.x) {
    const float log_p = group_real_scores[setting] / temperature - largest_real - log_real_exponent_sum;
    const float log_q = group_scores[setting] / temperature - largest_score - log_score_exponent_sum;
    const float p = expf(log_p);
    const float q = expf(log_q);
    const float difference = group_scores[setting] - group_real_scores[setting];
    ranking_part += p * (log_p - log_q);
    squared_part += difference * difference;
    const float gradient = (q - p) / temperature + regression_weight * 2.0f * difference / settings_per_group;
    group_scores_grad[setting] = gradient / groups;
  }
  ranking_part = block_reduce_sum(ranking_part);
  squared_part = block_reduce_sum(squared_part);
  if (threadIdx.x == 0) losses[blockIdx.x] = ranking_part + regression_weight * squared_part / settings_per_group;
}

#endif  // RANKING_LOSS_CUH
