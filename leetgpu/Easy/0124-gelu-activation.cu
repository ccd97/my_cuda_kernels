// 124. GELU Activation
// https://leetgpu.com/challenges/gelu-activation
// Difficulty: Easy

#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>

__global__ void gelu_kernel(const float* X, float* Y, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N) {
        float x = X[idx];
        Y[idx] = (1.0f + erff(x / CUDART_SQRT_TWO_F)) * (x / 2);
    }
}

// X, Y are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* X, float* Y, int N) {
    int threads_per_block = 256;
    int blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    gelu_kernel<<<blocks_per_grid, threads_per_block>>>(X, Y, N);
    cudaDeviceSynchronize();
}
