// 11. 3D Convolution
// https://leetgpu.com/challenges/3d-convolution
// Difficulty: Medium

#include <cuda_runtime.h>

#define IDX3(d, r, c, rows, cols) (((d) * (rows) + (r)) * (cols) + (c))

__global__ void convolution_3d_kernel(const float* input, const float* kernel, float* output,
                                      int input_depth, int input_rows, int input_cols,
                                      int kernel_depth, int kernel_rows, int kernel_cols) {
    size_t col = blockDim.x * blockIdx.x + threadIdx.x;
    size_t row = blockDim.y * blockIdx.y + threadIdx.y;
    size_t depth = blockDim.z * blockIdx.z + threadIdx.z;

    size_t output_rows = input_rows - kernel_rows + 1;
    size_t output_cols = input_cols - kernel_cols + 1;
    size_t output_depth = input_depth - kernel_depth + 1;

    if (col >= output_cols || row >= output_rows || depth >= output_depth) return;

    float val = 0.0f;
    for (int i=0; i<kernel_rows; i++) {
        for (int j=0; j<kernel_cols; j++) {
            for (int k=0; k<kernel_depth; k++) {
                val += input[IDX3(depth+k, row+i, col+j, input_rows, input_cols)]
                        * kernel[IDX3(k, i, j, kernel_rows, kernel_cols)];
            }
        }
    }
    output[IDX3(depth, row, col, output_rows, output_cols)] = val;
}

// input, kernel, output are device pointers
extern "C" void solve(const float* input, const float* kernel, float* output, int input_depth,
                      int input_rows, int input_cols, int kernel_depth, int kernel_rows,
                      int kernel_cols) {
    size_t output_rows = input_rows - kernel_rows + 1;
    size_t output_cols = input_cols - kernel_cols + 1;
    size_t output_depth = input_depth - kernel_depth + 1;

    dim3 thread_per_block = dim3(8,8,8);
    dim3 block_per_grid = dim3(
        (output_cols + thread_per_block.x - 1) / thread_per_block.x,
        (output_rows + thread_per_block.y - 1) / thread_per_block.y,
        (output_depth + thread_per_block.z - 1) / thread_per_block.z
    );
    convolution_3d_kernel<<<block_per_grid, thread_per_block>>>(
        input, kernel, output, input_depth, input_rows, input_cols,
        kernel_depth, kernel_rows, kernel_cols
    );
    cudaDeviceSynchronize();
}
