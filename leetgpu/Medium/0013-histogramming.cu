// 13. Histogramming
// https://leetgpu.com/challenges/histogramming
// Difficulty: Medium

#include <cuda_runtime.h>

__global__ void histogram_kernel(const int* input, int* histogram, int N, int num_bins) {
    size_t tid = threadIdx.x;
    size_t stride = blockDim.x;
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    // Initalize local & global histogram
    extern __shared__ int local_histogram[];
    for(int i=tid; i<num_bins; i+=stride) {
        local_histogram[i] = 0;
    }
    __syncthreads();

    // Update local
    if (idx < N) {
        int val = input[idx];
        if (val < num_bins && val >= 0) {
            atomicAdd(&local_histogram[val], 1);
        }
    }
    __syncthreads();

    // Update global
    for(int i=tid; i<num_bins; i+=stride) {
        atomicAdd(&histogram[i], local_histogram[i]);
    }
}

// input, histogram are device pointers
extern "C" void solve(const int* input, int* histogram, int N, int num_bins) {
    size_t thread_per_block = 256;
    size_t block_per_grid = (N + thread_per_block - 1) / thread_per_block;
    size_t bin_size = num_bins * sizeof(int);

    cudaMemset(histogram, 0, bin_size);

    histogram_kernel<<<block_per_grid, thread_per_block, bin_size>>>(input, histogram, N, num_bins);
}
