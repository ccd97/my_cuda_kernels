// 3. Matrix Transpose
// https://leetgpu.com/challenges/matrix-transpose
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    size_t col = blockDim.x * blockIdx.x + threadIdx.x;
    size_t row = blockDim.y * blockIdx.y + threadIdx.y;

    if(row < rows && col < cols) {
        output[col * rows + row] = input[row * cols + col];
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threads_per_block(16, 16);
    dim3 blocks_per_grid((cols + threads_per_block.x - 1) / threads_per_block.x,
                         (rows + threads_per_block.y - 1) / threads_per_block.y);

    matrix_transpose_kernel<<<blocks_per_grid, threads_per_block>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
