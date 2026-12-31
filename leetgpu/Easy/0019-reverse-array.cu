// 19. Reverse Array
// https://leetgpu.com/challenges/reverse-array
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void reverse_array(float* input, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N/2) {
        auto tmp = input[idx];
        input[idx] = input[N-1-idx];
        input[N-1-idx] = tmp;
    }
}

// input is device pointer
extern "C" void solve(float* input, int N) {
    size_t compute_units = N/2;
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (compute_units + threads_per_block - 1) / threads_per_block;

    reverse_array<<<blocks_per_grid, threads_per_block>>>(input, N);
    cudaDeviceSynchronize();
}
