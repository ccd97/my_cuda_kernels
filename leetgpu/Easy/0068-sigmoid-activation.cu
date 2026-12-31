// 68. Sigmoid Activation
// https://leetgpu.com/challenges/sigmoid-activation
// Difficulty: Easy

#include <cuda_runtime.h>
#include <math.h>

__global__ void sigmoid_kernel(const float* input, float* output, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if(idx < N) {
        output[idx] = 1.0f / (1.0f + __expf(-input[idx]));
    }
}

// X, Y are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* X, float* Y, int N) {
    int threads_per_block = 256;
    int blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    sigmoid_kernel<<<blocks_per_grid, threads_per_block>>>(X, Y, N);
    cudaDeviceSynchronize();
}
