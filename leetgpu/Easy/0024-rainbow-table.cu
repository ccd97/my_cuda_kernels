// 24. Rainbow Table
// https://leetgpu.com/challenges/rainbow-table
// Difficulty: Easy

#include <cuda_runtime.h>

__device__ unsigned int fnv1a_hash(unsigned int input) {
    const unsigned int FNV_PRIME = 16777619;
    const unsigned int OFFSET_BASIS = 2166136261;

    unsigned int hash = OFFSET_BASIS;

    for (int byte_pos = 0; byte_pos < 4; byte_pos++) {
        unsigned char byte = (input >> (byte_pos * 8)) & 0xFFu;
        hash = (hash ^ byte) * FNV_PRIME;
    }

    return hash;
}

__global__ void fnv1a_hash_kernel(const int* input, unsigned int* output, int N, int R) {
    size_t idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < N) {
        int num = input[idx];
        for (int i=0; i<R; i++) {
            num = fnv1a_hash(num);
        }
        output[idx] = num;
    }
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const int* input, unsigned int* output, int N, int R) {
    size_t threads_per_block = 256;
    size_t blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    fnv1a_hash_kernel<<<blocks_per_grid, threads_per_block>>>(input, output, N, R);
    cudaDeviceSynchronize();
}
