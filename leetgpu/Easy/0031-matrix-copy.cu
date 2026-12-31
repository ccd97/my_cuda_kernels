// 31. Matrix Copy
// https://leetgpu.com/challenges/matrix-copy
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void copy_matrix_kernel(const float* A, float* B, int N) {
    size_t col = blockDim.x * blockIdx.x + threadIdx.x;
    size_t row = blockDim.y * blockIdx.y + threadIdx.y;

    if (row < N && col < N) {
        B[row * N + col] = A[row * N + col];
    }
}

// A, B are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, float* B, int N) {
    dim3 thread_per_block = dim3(16, 16);
    dim3 blocks_per_grid = dim3(
        (N + thread_per_block.x - 1) / thread_per_block.x,
        (N + thread_per_block.y - 1) / thread_per_block.y
    );
    copy_matrix_kernel<<<blocks_per_grid, thread_per_block>>>(A, B, N);
    cudaDeviceSynchronize();
}
