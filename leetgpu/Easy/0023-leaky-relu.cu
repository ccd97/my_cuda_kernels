// 23. Leaky ReLU
// https://leetgpu.com/challenges/leaky-relu
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void leaky_relu_kernel(const float* input, float* output, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N) {
        float val = input[idx];
        output[idx] = (val > 0.0f) ? val : 0.01f * val;
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    leaky_relu_kernel<<<blocks_per_grid, threads_per_block>>>(input, output, N);
    cudaDeviceSynchronize();
}
