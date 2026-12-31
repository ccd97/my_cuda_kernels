// 63. Interleave Arrays
// https://leetgpu.com/challenges/interleave-arrays
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void interleave_kernel(const float* A, const float* B, float* output, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N) {
        output[idx * 2] = A[idx];
        output[idx * 2 + 1] = B[idx];
    }
}

// A, B, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* output, int N) {
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    interleave_kernel<<<blocks_per_grid, threads_per_block>>>(A, B, output, N);
    cudaDeviceSynchronize();
}
