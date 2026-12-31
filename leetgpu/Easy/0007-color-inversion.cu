// 7. Color Inversion
// https://leetgpu.com/challenges/color-inversion
// Difficulty: Easy

#include <cuda_runtime.h>

__global__ void invert_kernel(unsigned char* image, int width, int height) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    size_t rgbaIdx = idx * 4;
    image[rgbaIdx] = 255 - image[rgbaIdx];
    image[rgbaIdx+1] = 255 - image[rgbaIdx+1];
    image[rgbaIdx+2] = 255 - image[rgbaIdx+2];
}

// image is a device pointer (i.e. pointer to memory on the GPU)
extern "C" void solve(unsigned char* image, int width, int height) {
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (width * height + threads_per_block - 1) / threads_per_block;

    invert_kernel<<<blocks_per_grid, threads_per_block>>>(image, width, height);
    cudaDeviceSynchronize();
}
