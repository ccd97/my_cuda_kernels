// 17. Dot Product
// https://leetgpu.com/challenges/dot-product
// Difficulty: Medium

#include <cuda_runtime.h>

#define THREAD_PER_BLOCK 512

__device__ void reduce_add_fn(float* mem, float* out) {
    size_t tid = threadIdx.x;
    for (size_t i=2; i<=THREAD_PER_BLOCK; i<<=1) {
        if(tid % i == 0) {
            mem[tid] += mem[tid + (i >> 1)];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[blockIdx.x] = mem[0];
    }
}

__global__ void multiply_kernel(const float* A, const float* B, float* block_result, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ float working_mem[THREAD_PER_BLOCK];
    working_mem[threadIdx.x] = (idx < N) ? A[idx] * B[idx] : 0.0f;
    __syncthreads();

    reduce_add_fn(working_mem, block_result);
}

__global__ void reduction_kernel(const float* input, float* output, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ float working_mem[THREAD_PER_BLOCK];
    working_mem[threadIdx.x] = (idx < N) ? input[idx] : 0.0f;
    __syncthreads();

    reduce_add_fn(working_mem, output);
}

void reduce_add(const float* input, float* output, int N) {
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
            reduce_add(block_sum, block_sum, block_per_grid);
        }
    }
    cudaMemcpy(output, block_sum, sizeof(float), cudaMemcpyDeviceToDevice);

    cudaDeviceSynchronize();
    cudaFree(block_sum);
}

// A, B, result are device pointers
extern "C" void solve(const float* A, const float* B, float* result, int N) {
    size_t thread_per_block = THREAD_PER_BLOCK;
    size_t block_per_grid = (N + thread_per_block - 1) / thread_per_block;

    float* block_result;
    cudaMalloc(&block_result, block_per_grid * sizeof(float));

    multiply_kernel<<<block_per_grid, thread_per_block>>>(A, B, block_result, N);
    reduce_add(block_result, result, block_per_grid);

    cudaDeviceSynchronize();
    cudaFree(block_result);
}
