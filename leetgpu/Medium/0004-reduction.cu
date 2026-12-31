// 4. Reduction
// https://leetgpu.com/challenges/reduction
// Difficulty: Medium

#include <cuda_runtime.h>

const int THREAD_PER_BLOCK = 512; // Power of 2 only

__global__ void reduction_kernel(const float* input, float* output, int N) {
    size_t tid = threadIdx.x;
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ float working_mem[THREAD_PER_BLOCK];
    working_mem[tid] = (idx < N) ? input[idx] : 0.0f;
    __syncthreads();

    for (int i=2; i<=THREAD_PER_BLOCK; i<<=1) {
        if(tid % i == 0) {
            working_mem[tid] += working_mem[tid + (i >> 1)];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = working_mem[0];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    size_t thread_per_block = THREAD_PER_BLOCK;
    size_t block_per_grid = (N + thread_per_block - 1) / thread_per_block;

    float* block_sum;
    cudaMalloc(&block_sum, block_per_grid * sizeof(float));

    reduction_kernel<<<block_per_grid, thread_per_block>>>(input, block_sum, N);
    if (block_per_grid > 1) {
        if (block_per_grid <= thread_per_block) {
            reduction_kernel<<<1, thread_per_block>>>(block_sum, block_sum, block_per_grid);
        }
        else {
            solve(block_sum, block_sum, block_per_grid);
        }
    }
    cudaMemcpy(output, block_sum, sizeof(float), cudaMemcpyDeviceToDevice);

    cudaDeviceSynchronize();
    cudaFree(block_sum);
}
