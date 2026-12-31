// 66. RGB to Grayscale
// https://leetgpu.com/challenges/rgb-to-grayscale
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void rgb_to_grayscale_kernel(const float* input, float* output, int totalPixels) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < totalPixels) {
        size_t rgbIdx = idx * 3;
        output[idx] = 0.299f * input[rgbIdx] + 0.587f * input[rgbIdx+1] + 0.114f * input[rgbIdx+2];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int width, int height) {
    size_t total_pixels = width * height;
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (total_pixels + threads_per_block - 1) / threads_per_block;

    rgb_to_grayscale_kernel<<<blocks_per_grid, threads_per_block>>>(input, output, total_pixels);
    cudaDeviceSynchronize();
}
