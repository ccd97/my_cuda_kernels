// 5. Softmax
// https://leetgpu.com/challenges/softmax
// Difficulty: Medium

#include <cuda_runtime.h>

const int THREAD_PER_BLOCK = 256; //Power of 2

__device__ float max_value;
__device__ float summation;

__device__ __forceinline__ void atomicMaxFloat(float* outAddr, float value) {
    unsigned int* addr = reinterpret_cast<unsigned int*>(outAddr);
    unsigned int observed = *addr;
    unsigned int expected;
    do {
        expected = observed;
        float current = __uint_as_float(expected);
        float desired = __float_as_uint(max(current, value));
        observed = atomicCAS(addr, expected, desired);
    } while (observed != expected);
}

__global__ void reset_globals() {
    max_value = -INFINITY;
    summation = 0.0f;
}

__global__ void reduce_max(const float* input, int N) {
    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float workingMem[THREAD_PER_BLOCK];
    workingMem[tid] = (idx < N) ? input[idx] : -INFINITY;
    __syncthreads();

    for (int i = 2; i <= THREAD_PER_BLOCK; i <<= 1) {
        if (tid % i == 0) {
            workingMem[tid] = max(workingMem[tid], workingMem[tid + (i >> 1)]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicMaxFloat(&max_value, workingMem[0]);
    }
}

__global__ void exponentiate_and_sum(const float* input, float* output, int N) {
    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        output[idx] = expf(input[idx] - max_value);
    }

    __shared__ float workingMem[THREAD_PER_BLOCK];
    workingMem[tid] = (idx < N) ? output[idx] : 0.0f;
    __syncthreads();

    for (int i = 2; i <= THREAD_PER_BLOCK; i <<= 1) {
        if (tid % i == 0) {
            workingMem[tid] += workingMem[tid + (i >> 1)];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&summation, workingMem[0]);
    }
}

__global__ void normalize(float* output, int N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] /= summation;
    }
}

void softmax_kernels(const float* input, float* output, int N, int blocks, int threads) {
    reset_globals<<<1, 1>>>();
    reduce_max<<<blocks, threads>>>(input, N);
    exponentiate_and_sum<<<blocks, threads>>>(input, output, N);
    normalize<<<blocks, threads>>>(output, N);
}

// input, output are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* input, float* output, int N) {
    int threads_per_block = THREAD_PER_BLOCK;
    int blocks_per_grid = (N + threads_per_block - 1) / threads_per_block;

    softmax_kernels(input, output, N, blocks_per_grid, threads_per_block);
    cudaDeviceSynchronize();
}
