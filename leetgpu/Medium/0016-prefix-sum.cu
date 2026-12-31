// 16. Prefix Sum
// https://leetgpu.com/challenges/prefix-sum
// Difficulty: Medium

#include <cuda_runtime.h>

#define THREAD_PER_BLOCK 256

__global__ void prefix_local_sum_kernel(const float* input, float* output, float* block_sum, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;
    size_t tid = threadIdx.x;

    __shared__ float local_out[THREAD_PER_BLOCK];
    local_out[tid] = (idx < N) ? input[idx] : 0.0f;
    __syncthreads();

    for (int stride=2; stride <= blockDim.x ; stride<<=1) {
        int pos = tid % stride;
        int chunk = tid / stride;

        if (pos >= (stride>>1)) { // (stride >> 1) is half
            local_out[tid] += local_out[stride * chunk + (stride>>1) - 1];
        }
        __syncthreads();
    }
    if (idx < N) {
        output[idx] = local_out[tid];
    }
    if (tid == blockDim.x - 1) {
        block_sum[blockIdx.x] = local_out[tid];
    }
}

__global__ void prefix_block_sum_kernel(float* block_sum, int N) {
    size_t tid = threadIdx.x;

    extern __shared__ float temp_out[];
    temp_out[tid] = (tid < N) ? block_sum[tid] : 0.0f;
    __syncthreads();

    for (int stride=2; stride <= blockDim.x; stride<<=1) {
        int pos = tid % stride;
        int chunk = tid / stride;

        if (pos >= (stride>>1)) { // stride >> 1 is half
            temp_out[tid] += temp_out[stride * chunk + (stride>>1) - 1];
        }
        __syncthreads();
    }
    if (tid < N) {
        block_sum[tid] = temp_out[tid];
    }
}

__global__ void prefix_sum_calc_kernel(float* output, float* block_sum, int N) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N && blockIdx.x > 0) {
        output[idx] += block_sum[blockIdx.x - 1];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    size_t thread_per_block = THREAD_PER_BLOCK;
    size_t block_per_grid  = (N + thread_per_block - 1) / thread_per_block;

    float* block_sum = nullptr;
    cudaMalloc(&block_sum, block_per_grid * sizeof(float));

    prefix_local_sum_kernel<<<block_per_grid, thread_per_block>>>(input, output, block_sum, N);
    if (block_per_grid > 1) {
        if (block_per_grid <= thread_per_block) {
            size_t mem_size = thread_per_block * sizeof(float);
            prefix_block_sum_kernel<<<1, thread_per_block, mem_size>>>(block_sum, block_per_grid);
        }
        else {
            solve(block_sum, block_sum, block_per_grid);
        }
        prefix_sum_calc_kernel<<<block_per_grid, thread_per_block>>>(output, block_sum, N);
    }

    cudaDeviceSynchronize();
    cudaFree(block_sum);
}
