// 10. 2D Convolution
// https://leetgpu.com/challenges/2d-convolution
// Difficulty: Medium

#include <cuda_runtime.h>

__global__ void convolution_2d_kernel(const float* input, const float* kernel, float* output,
                                      int input_rows, int input_cols,
                                      int kernel_rows, int kernel_cols) {
    size_t col = blockDim.x * blockIdx.x + threadIdx.x;
    size_t row = blockDim.y * blockIdx.y + threadIdx.y;

    size_t output_rows = input_rows - kernel_rows + 1;
    size_t output_cols = input_cols - kernel_cols + 1;

    if (col >= output_cols || row >= output_rows) return;

    float val = 0.0f;
    for (int i=0; i<kernel_rows; i++) {
        for (int j=0; j<kernel_cols; j++) {
            val += input[(row+i) * input_cols + (col+j)] * kernel[i * kernel_cols + j];
        }
    }
    output[row * output_cols + col] = val;
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_rows,
                      int input_cols, int kernel_rows, int kernel_cols) {
    size_t output_rows = input_rows - kernel_rows + 1;
    size_t output_cols = input_cols - kernel_cols + 1;
    dim3 thread_per_block = dim3(16, 16);
    dim3 block_per_grid = dim3(
        (output_cols + thread_per_block.x - 1) / thread_per_block.x,
        (output_rows + thread_per_block.y - 1) / thread_per_block.y
    );
    convolution_2d_kernel<<<block_per_grid, thread_per_block>>>(
        input, kernel, output, input_rows, input_cols, kernel_rows, kernel_cols
    );
    cudaDeviceSynchronize();
}
