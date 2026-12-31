// 8. Matrix Addition
// https://leetgpu.com/challenges/matrix-addition
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void matrix_add(const float* A, const float* B, float* C, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N * N) {
        C[idx] = A[idx] + B[idx];
    }
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (N * N + threads_per_block - 1) / threads_per_block;

    matrix_add<<<blocks_per_grid, threads_per_block>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
