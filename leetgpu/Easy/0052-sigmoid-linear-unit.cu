// 52. Sigmoid Linear Unit
// https://leetgpu.com/challenges/sigmoid-linear-unit
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void silu_kernel(const float* input, float* output, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if(idx < N) {
        float x = input[idx];
        output[idx] = x / (1.0f + __expf(-x));
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    silu_kernel<<<blocks_per_grid, threads_per_block>>>(input, output, N);
    cudaDeviceSynchronize();
}
