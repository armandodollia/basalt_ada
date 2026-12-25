// src/prefill/fp4_dense_ada_blas.cuh - Ada (sm_89) prompt products through cuBLAS: the E2M1 planes written out as FP16
// (exact, as fp4_dense_ada.cuh decodes them), then FP16 GEMMs with FP32 sums, which run nearer the card's rate than its kernel.
#pragma once

constexpr int64_t kBlasMinTokens = 2048;           // a shorter chunk gains little or nothing from it
constexpr int64_t kBlasRows = 512;                  // weight rows written out at a time: they stay in the L2 cache for their product

// Rows [row0, row0 + rows) of planes as FP16 [rows][K]. ACT: an activation's scale tiles (256 tokens x 16 groups), else a matrix's.
template <bool ACT>
__global__ void __launch_bounds__(256) ada_to_f16_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
                                                         int64_t row0, int64_t rows, int K, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;   // one thread a group of 16 values
    const int groups = K / 16;
    if (i >= rows * groups) return;
    const int64_t r = i / groups, row = row0 + r;
    const int g = (int) (i % groups);
    const uint8_t s = ACT ? scales[((row / 256) * (K / 256) + g / 16) * 4096 + (row % 256) * 16 + (g & 15)]
                          : scales[basalt::kernels::nvfp4p::scale_index(row, g, K)];
    uint4 lo, hi;
    ada_decode_16_f16(*reinterpret_cast<const uint2*>(codes + row * (K / 2) + g * 8), s, lo, hi);
    uint4* const o = reinterpret_cast<uint4*>(out + r * K + g * 16);
    o[0] = lo;
    o[1] = hi;
}

__global__ void ada_scale_kernel(float* __restrict__ y, const float* __restrict__ gs, const float* __restrict__ ws, int64_t rows,
                                 int64_t tokens, int64_t ld) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * tokens) return;
    const int64_t t = i / rows;
    y[t * ld + i % rows] = __fmul_rn(y[t * ld + i % rows], __fmul_rn(gs[t], *ws));
}

__global__ void ada_swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ y,
                                  const float* __restrict__ gs, const float* __restrict__ sg, const float* __restrict__ su,
                                  int64_t rows, int64_t tokens, int64_t ld) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * tokens) return;
    const int64_t t = i / rows;
    const float a = __fmul_rn(gate[i], __fmul_rn(gs[t], *sg)), b = __fmul_rn(up[i], __fmul_rn(gs[t], *su));
    y[t * ld + i % rows] = __fmul_rn(kernels::silu_quotient(a), b);
}

inline unsigned ada_blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }

// The product (w1 null) or the SwiGLU pair, FP32 out. False, with nothing launched, when its scratch does not fit: the caller runs
// the kernel that needs none.
inline bool blas_ada(const void* w0, const void* w1, const float* ws0, const float* ws1, int64_t rows, int64_t K, const void* act,
                     const float* gs, int64_t tokens, float* dst, int64_t ld, cudaStream_t s) {
    if (tokens < kBlasMinTokens) return false;
    static thread_local cublasHandle_t handles[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (!handles[dev] && cublasCreate(&handles[dev]) != CUBLAS_STATUS_SUCCESS) return false;
    cublasHandle_t h = handles[dev];
    if (cublasSetStream(h, s) != CUBLAS_STATUS_SUCCESS) return false;
    const int64_t slab = std::min(rows, kBlasRows);
    const size_t xb = (size_t) tokens * K * 2, wb = (size_t) slab * K * 2, pb = w1 ? 2 * (size_t) tokens * slab * 4 : 0;
    uint8_t* base = nullptr;
    if (cudaMallocAsync((void**) &base, xb + wb + pb, s) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    __half* const x = (__half*) base;
    __half* const w = (__half*) (base + xb);
    float* const gate = (float*) (base + xb + wb);
    float* const up = gate + (size_t) tokens * slab;
    const uint8_t* const a = (const uint8_t*) act;
    ada_to_f16_kernel<true><<<ada_blocks(tokens * K / 16), 256, 0, s>>>(a, a + tokens * (K / 2), 0, tokens, (int) K, x);
    const float one = 1.0f, zero = 0.0f;
    const auto gemm = [&](const void* m, int64_t r0, int64_t n, float* y, int64_t ly) {
        const uint8_t* const c = (const uint8_t*) m;
        ada_to_f16_kernel<false><<<ada_blocks(n * K / 16), 256, 0, s>>>(c, c + rows * (K / 2), r0, n, (int) K, w);
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) tokens, (int) K, &one, w, CUDA_R_16F, (int) K, x, CUDA_R_16F,
                         (int) K, &zero, y, CUDA_R_32F, (int) ly, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            basalt::log::error("basalt", "fp4 dense: cuBLAS product failed");
            std::exit(1);
        }
    };
    for (int64_t r0 = 0; r0 < rows; r0 += slab) {
        const int64_t n = std::min(slab, rows - r0);
        if (w1) {
            gemm(w0, r0, n, gate, n);
            gemm(w1, r0, n, up, n);
            ada_swiglu_kernel<<<ada_blocks(n * tokens), 256, 0, s>>>(gate, up, dst + r0, gs, ws0, ws1, n, tokens, ld);
        } else {
            gemm(w0, r0, n, dst + r0, ld);
            ada_scale_kernel<<<ada_blocks(n * tokens), 256, 0, s>>>(dst + r0, gs, ws0, n, tokens, ld);   // while it is cached
        }
    }
    ck(cudaGetLastError(), "product");
    ck(cudaFreeAsync(base, s), "product scratch");
    return true;
}
