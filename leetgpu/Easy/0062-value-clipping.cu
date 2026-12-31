// 62. Value Clipping
// https://leetgpu.com/challenges/value-clipping
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void clip_kernel(const float* input, float* output, float lo, float hi, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N) {
        float val = input[idx];
        if (val < lo) {
            output[idx] = lo;
        }
        else if (val > hi) {
            output[idx] = hi;
        }
        else {
            output[idx] = val;
        }
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, float lo, float hi, int N) {
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    clip_kernel<<<blocks_per_grid, threads_per_block>>>(input, output, lo, hi, N);
    cudaDeviceSynchronize();
}
