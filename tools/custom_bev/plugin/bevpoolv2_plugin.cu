#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <cuda_fp16.h>

/*
  Function: pillar pooling (FP32 / FP16 vectorized)
  Args:
    c                : number of channels
    n_intervals      : number of unique points
    depth            : input depth, [b,n,d,h,w]
    feat             : input feat, [b,n,h,w,c]
    ranks_depth      : input index of depth, IntTensor[n_points]
    ranks_feat       : input index of feat, IntTensor[n_points]
    ranks_bev        : output index, IntTensor[n_points]
    interval_starts  : starting position for pooled point, IntTensor[n_intervals]
    interval_lengths : how many points in each pooled point, IntTensor[n_intervals]
    out              : output features, [b, z, h, w, c]
*/
__global__ void bev_pool_v2_kernel(int c, int n_intervals,
                                   const float *__restrict__ depth,
                                   const float *__restrict__ feat,
                                   const int *__restrict__ ranks_depth,
                                   const int *__restrict__ ranks_feat,
                                   const int *__restrict__ ranks_bev,
                                   const int *__restrict__ interval_starts,
                                   const int *__restrict__ interval_lengths,
                                   float *__restrict__ out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int index = idx / c;
  int cur_c = idx - index * c;
  if (index >= n_intervals) return;
  int interval_start = __ldg(interval_starts + index);
  int interval_length = __ldg(interval_lengths + index);
  if (interval_length == 0) return;  // Ignore padded intervals during calibration.
  float psum = 0.0f;
  for (int i = 0; i < interval_length; i++) {
    int pos = interval_start + i;
    float d = __ldg(depth + __ldg(ranks_depth + pos));
    float f = __ldg(feat + __ldg(ranks_feat + pos) * c + cur_c);
    psum = fmaf(f, d, psum);
  }
  int cur_rank = __ldg(ranks_bev + interval_start);
  out[cur_rank * c + cur_c] = psum;
}

__global__ void bev_pool_v2_kernel_f32x2(int c2, int n_intervals,
                                         const float *__restrict__ depth,
                                         const float2 *__restrict__ feat2,
                                         const int *__restrict__ ranks_depth,
                                         const int *__restrict__ ranks_feat,
                                         const int *__restrict__ ranks_bev,
                                         const int *__restrict__ interval_starts,
                                         const int *__restrict__ interval_lengths,
                                         float2 *__restrict__ out2) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int index = idx / c2;
  int cur_c2 = idx - index * c2;
  if (index >= n_intervals) return;
  int interval_start = __ldg(interval_starts + index);
  int interval_length = __ldg(interval_lengths + index);
  if (interval_length == 0) return;  // Ignore padded intervals during calibration.
  float psum0 = 0.0f;
  float psum1 = 0.0f;
  for (int i = 0; i < interval_length; i++) {
    int pos = interval_start + i;
    float d = __ldg(depth + __ldg(ranks_depth + pos));
    float2 f = __ldg(feat2 + __ldg(ranks_feat + pos) * c2 + cur_c2);
    psum0 = fmaf(f.x, d, psum0);
    psum1 = fmaf(f.y, d, psum1);
  }
  int cur_rank = __ldg(ranks_bev + interval_start);
  out2[cur_rank * c2 + cur_c2] = make_float2(psum0, psum1);
}

// FP16 vectorized kernel: for c=64, c2=32 => 1 warp = 1 complete BEV pillar,
// 128-byte coalesced load/store + FP32 accumulation for high accuracy.
__global__ void bev_pool_v2_kernel_fp16x2(int c2, int n_intervals,
                                          const __half *__restrict__ depth,
                                          const __half2 *__restrict__ feat2,
                                          const int *__restrict__ ranks_depth,
                                          const int *__restrict__ ranks_feat,
                                          const int *__restrict__ ranks_bev,
                                          const int *__restrict__ interval_starts,
                                          const int *__restrict__ interval_lengths,
                                          __half2 *__restrict__ out2) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int index = idx / c2;
  int cur_c2 = idx - index * c2;
  if (index >= n_intervals) return;
  int interval_start = __ldg(interval_starts + index);
  int interval_length = __ldg(interval_lengths + index);
  if (interval_length == 0) return;  // Ignore padded intervals during calibration.
  float psum0 = 0.0f;
  float psum1 = 0.0f;
  for (int i = 0; i < interval_length; i++) {
    int pos = interval_start + i;
    float d = __half2float(__ldg(depth + __ldg(ranks_depth + pos)));
    __half2 fh = __ldg(feat2 + __ldg(ranks_feat + pos) * c2 + cur_c2);
    float2 f = __half22float2(fh);
    psum0 = fmaf(f.x, d, psum0);
    psum1 = fmaf(f.y, d, psum1);
  }
  int cur_rank = __ldg(ranks_bev + interval_start);
  out2[cur_rank * c2 + cur_c2] = __float22half2_rn(make_float2(psum0, psum1));
}

__global__ void bev_pool_v2_kernel_fp16(int c, int n_intervals,
                                        const __half *__restrict__ depth,
                                        const __half *__restrict__ feat,
                                        const int *__restrict__ ranks_depth,
                                        const int *__restrict__ ranks_feat,
                                        const int *__restrict__ ranks_bev,
                                        const int *__restrict__ interval_starts,
                                        const int *__restrict__ interval_lengths,
                                        __half *__restrict__ out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int index = idx / c;
  int cur_c = idx - index * c;
  if (index >= n_intervals) return;
  int interval_start = __ldg(interval_starts + index);
  int interval_length = __ldg(interval_lengths + index);
  if (interval_length == 0) return;  // Ignore padded intervals during calibration.
  float psum = 0.0f;
  for (int i = 0; i < interval_length; i++) {
    int pos = interval_start + i;
    float d = __half2float(__ldg(depth + __ldg(ranks_depth + pos)));
    float f = __half2float(__ldg(feat + __ldg(ranks_feat + pos) * c + cur_c));
    psum = fmaf(f, d, psum);
  }
  int cur_rank = __ldg(ranks_bev + interval_start);
  out[cur_rank * c + cur_c] = __float2half_rn(psum);
}

void bev_pool_v2(int c, int n_intervals, const float* depth, const float* feat, const int* ranks_depth,
  const int* ranks_feat, const int* ranks_bev, const int* interval_starts, const int* interval_lengths, float* out,
  cudaStream_t stream) {
  if ((c & 1) == 0 && (reinterpret_cast<uintptr_t>(feat) & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 7) == 0) {
    int c2 = c >> 1;
    int threads = 256;
    int blocks = (n_intervals * c2 + threads - 1) / threads;
    bev_pool_v2_kernel_f32x2<<<blocks, threads, 0, stream>>>(
      c2, n_intervals, depth, reinterpret_cast<const float2*>(feat), ranks_depth, ranks_feat,
      ranks_bev, interval_starts, interval_lengths, reinterpret_cast<float2*>(out));
  } else {
    int threads = 256;
    int blocks = (n_intervals * c + threads - 1) / threads;
    bev_pool_v2_kernel<<<blocks, threads, 0, stream>>>(
      c, n_intervals, depth, feat, ranks_depth, ranks_feat,
      ranks_bev, interval_starts, interval_lengths, out);
  }
}

void bev_pool_v2_fp16(int c, int n_intervals, const __half* depth, const __half* feat, const int* ranks_depth,
  const int* ranks_feat, const int* ranks_bev, const int* interval_starts, const int* interval_lengths, __half* out,
  cudaStream_t stream) {
  if ((c & 1) == 0 && (reinterpret_cast<uintptr_t>(feat) & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 3) == 0) {
    int c2 = c >> 1;
    int threads = 256;
    int blocks = (n_intervals * c2 + threads - 1) / threads;
    bev_pool_v2_kernel_fp16x2<<<blocks, threads, 0, stream>>>(
      c2, n_intervals, depth, reinterpret_cast<const __half2*>(feat), ranks_depth, ranks_feat,
      ranks_bev, interval_starts, interval_lengths, reinterpret_cast<__half2*>(out));
  } else {
    int threads = 256;
    int blocks = (n_intervals * c + threads - 1) / threads;
    bev_pool_v2_kernel_fp16<<<blocks, threads, 0, stream>>>(
      c, n_intervals, depth, feat, ranks_depth, ranks_feat,
      ranks_bev, interval_starts, interval_lengths, out);
  }
}

void bev_pool_v2_set_zero(int n_points, float* out, cudaStream_t stream) {
  cudaMemsetAsync(out, 0, static_cast<size_t>(n_points) * sizeof(float), stream);
}
