// src/models/qwen4exp/kernels/capture.cu - see include/basalt/models/qwen4exp/kernels/capture.hpp.
#include "basalt/models/qwen4exp/kernels/capture.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;

struct State {
    bool on = false;
    int L = 0, hc = 0;
    int64_t n = 0;
    double* sum = nullptr;     // [2][L][n]
    double* sumsq = nullptr;   // [2][L]
    double* tok_sq = nullptr;  // scratch, tok_cap
    int64_t tok_cap = 0;
    int64_t span[4] = {0, 0, 0, 0};
};
State g;

// a token's mean over its hc streams, in a fixed order (so the sum and the squared norm see the same float)
__device__ __forceinline__ float stream_mean(const float* r, int d, int n, int hc) {
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += r[(int64_t) c * n + d];
    return s / (float) hc;
}

// one block per token: the squared L2 norm of the token's stream mean
__global__ void sq_kernel(const float* __restrict__ R, int64_t r_ld, int n, int hc, double* __restrict__ tok_sq) {
    const float* r = R + (int64_t) blockIdx.x * r_ld;
    double acc = 0.0;
    for (int d = threadIdx.x; d < n; d += THREADS) {
        const double m = (double) stream_mean(r, d, n, hc);
        acc += m * m;
    }
    __shared__ double part[THREADS / 32];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < THREADS / 32; ++w) t += part[w];   // fixed order
        tok_sq[blockIdx.x] = t;
    }
}

// one thread per coordinate: loops over the chunk's tokens in order (deterministic, no atomics)
__global__ void sum_kernel(const float* __restrict__ R, int64_t r_ld, int n, int hc, int64_t T, int64_t p0, int64_t a0,
                           int64_t a1, int64_t b0, int64_t b1, double* __restrict__ sum0, double* __restrict__ sum1,
                           const double* __restrict__ tok_sq, double* __restrict__ sq0, double* __restrict__ sq1) {
    const int d = blockIdx.x * THREADS + threadIdx.x;
    if (d < n) {
        double s0 = 0.0, s1 = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t pos = p0 + t;
            const bool in0 = pos >= a0 && pos < a1, in1 = pos >= b0 && pos < b1;
            if (!in0 && !in1) continue;
            const double m = (double) stream_mean(R + t * r_ld, d, n, hc);
            if (in0) s0 += m;
            if (in1) s1 += m;
        }
        sum0[d] += s0;
        sum1[d] += s1;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double q0 = 0.0, q1 = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            const int64_t pos = p0 + t;
            if (pos >= a0 && pos < a1) q0 += tok_sq[t];
            if (pos >= b0 && pos < b1) q1 += tok_sq[t];
        }
        *sq0 += q0;
        *sq1 += q1;
    }
}

void free_all() {
    if (g.sum) cudaFree(g.sum);
    if (g.sumsq) cudaFree(g.sumsq);
    if (g.tok_sq) cudaFree(g.tok_sq);
    g = State{};
}

}  // namespace

bool capture_arm(int n_layers, int64_t n_embd, int hc, std::string& err) {
    if (g.on) free_all();
    if (n_layers < 1 || n_embd < 1 || hc < 1) { err = "capture: bad shape"; return false; }
    g.L = n_layers;
    g.n = n_embd;
    g.hc = hc;
    if (cudaMalloc(&g.sum, sizeof(double) * 2 * (size_t) n_layers * (size_t) n_embd) != cudaSuccess ||
        cudaMalloc(&g.sumsq, sizeof(double) * 2 * (size_t) n_layers) != cudaSuccess) {
        err = "capture: device allocation failed";
        free_all();
        return false;
    }
    g.on = true;
    return true;
}

void capture_disarm() { cudaDeviceSynchronize(); free_all(); }

bool capture_active() { return g.on; }

bool capture_begin(int64_t a0, int64_t a1, int64_t b0, int64_t b1, std::string& err) {
    if (!g.on) { err = "capture: not armed"; return false; }
    cudaDeviceSynchronize();
    if (cudaMemset(g.sum, 0, sizeof(double) * 2 * (size_t) g.L * (size_t) g.n) != cudaSuccess ||
        cudaMemset(g.sumsq, 0, sizeof(double) * 2 * (size_t) g.L) != cudaSuccess) {
        err = "capture: memset failed";
        return false;
    }
    g.span[0] = a0; g.span[1] = a1; g.span[2] = b0; g.span[3] = b1;
    return true;
}

void capture_apply(const float* R, int64_t layer, int64_t T, int64_t r_ld, int64_t p0, void* stream) {
    if (!g.on || T < 1 || layer < 0 || layer >= g.L) return;
    g.hc = (int) (r_ld / g.n);   // a row is hc streams of n_embd
    const int64_t* s = g.span;
    if (p0 + T <= std::min(s[0], s[2]) || p0 >= std::max(s[1], s[3])) return;   // the chunk holds no span token
    cudaStream_t cs = (cudaStream_t) stream;
    if (T > g.tok_cap) {
        cudaStreamSynchronize(cs);
        if (g.tok_sq) cudaFree(g.tok_sq);
        g.tok_sq = nullptr;
        g.tok_cap = 0;
        if (cudaMalloc(&g.tok_sq, sizeof(double) * (size_t) T) != cudaSuccess) return;
        g.tok_cap = T;
    }
    sq_kernel<<<(unsigned) T, THREADS, 0, cs>>>(R, r_ld, (int) g.n, g.hc, g.tok_sq);
    double* sum0 = g.sum + ((size_t) 0 * g.L + (size_t) layer) * g.n;
    double* sum1 = g.sum + ((size_t) 1 * g.L + (size_t) layer) * g.n;
    sum_kernel<<<(unsigned) ((g.n + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
        R, r_ld, (int) g.n, g.hc, T, p0, s[0], s[1], s[2], s[3], sum0, sum1, g.tok_sq,
        g.sumsq + (size_t) 0 * g.L + layer, g.sumsq + (size_t) 1 * g.L + layer);
}

bool capture_fetch(std::vector<double>& sum, std::vector<double>& sumsq, std::string& err) {
    if (!g.on) { err = "capture: not armed"; return false; }
    sum.assign((size_t) 2 * g.L * g.n, 0.0);
    sumsq.assign((size_t) 2 * g.L, 0.0);
    cudaDeviceSynchronize();
    if (cudaMemcpy(sum.data(), g.sum, sum.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(sumsq.data(), g.sumsq, sumsq.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "capture: readback failed";
        return false;
    }
    return true;
}

}  // namespace basalt::kernels
