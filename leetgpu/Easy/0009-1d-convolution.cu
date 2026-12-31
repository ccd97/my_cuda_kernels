// 9. 1D Convolution
// https://leetgpu.com/challenges/1d-convolution
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void convolution_1d_kernel(const float* input, const float* kernel, float* output,
                                      int input_size, int kernel_size) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if(idx < input_size - kernel_size + 1) {
        output[idx] = 0.0f;
        for (int i=0; i<kernel_size; i++) {
            output[idx] += input[idx+i] * kernel[i];
        }
    }
}

// input, kernel, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, const float* kernel, float* output, int input_size,
                      int kernel_size) {
    size_t output_size = input_size - kernel_size + 1;
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (output_size + threads_per_block - 1) / threads_per_block;

    convolution_1d_kernel<<<blocks_per_grid, threads_per_block>>>(input, kernel, output,
                                                                  input_size, kernel_size);
    cudaDeviceSynchronize();
}
