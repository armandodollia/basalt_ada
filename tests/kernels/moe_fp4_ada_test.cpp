// tests/kernels/moe_fp4_ada_test.cpp - the NVFP4 expert product of builds below sm_100 (src/prefill/moe_fp4_ada.cuh).
//   - every scale byte with every code at every place of a sub-block, read back through one-hot rows, against the values
//     of the format (a scale's sign bit ignored, its NaN codes 0);
//   - a 2,048-wide product of random codes, scales and rows against the dequantized product accumulated in double
//     precision, and its bits against those of the kernel before the packed decode (frozen);
//   - a row's bits do not depend on the call's row count or on the row's place in it.
// --bench: us a call and TFLOP/s of that product at 4,096 rows.  Exit 77 without a card or in an sm_100+ build.
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace fp4 = basalt::prefill::fp4;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

namespace {

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { CK(cudaMalloc(&p, n)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

double scale_value(int b) {
    const int a = b & 127, e = a >> 3, m = a & 7;
    if (a == 127) return 0.0;
    return e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
}
double code_value(int c) {
    static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return c & 8 ? -v[c & 7] : v[c & 7];
}

// NVFP4 rows: per 64 values four scales, then 32 bytes of codes, the 8 bytes of a sub-block holding its values 0-7 in the
// low nibbles and 8-15 in the high ones
struct Weights {
    int64_t rows, cols;
    std::vector<uint8_t> blob;
    std::vector<double> val;
    Weights(int64_t r, int64_t c) : rows(r), cols(c), blob((size_t) (r * c / 64 * 36)), val((size_t) (r * c)) {}
    void set_sub(int64_t row, int64_t sub, int scale, const int* codes) {
        uint8_t* b = blob.data() + (row * (cols / 64) + sub / 4) * 36;
        b[sub % 4] = (uint8_t) scale;
        for (int i = 0; i < 8; ++i) b[4 + (sub % 4) * 8 + i] = (uint8_t) (codes[i] | codes[i + 8] << 4);
        for (int i = 0; i < 16; ++i) val[(size_t) (row * cols + sub * 16 + i)] = scale_value(scale) * code_value(codes[i]);
    }
};

// rows [t0, t0 + n) of the FP16 rows `a` through w, FP32 out
std::vector<float> product(const Weights& w, const Dev& blob, const Dev& a, int64_t t0, int64_t n) {
    const int32_t bh[2] = {0, (int32_t) n};
    Dev bounds(8), out((size_t) (n * w.rows) * 4);
    CK(cudaMemcpy(bounds.p, bh, 8, cudaMemcpyHostToDevice));
    fp4::Product p;
    p.blob[0] = static_cast<const uint8_t*>(blob.p);
    p.w_rows = w.rows;
    p.w_cols = w.cols;
    p.n = 1;
    p.a4 = static_cast<const uint16_t*>(a.p) + t0 * w.cols;
    p.bounds = static_cast<const int32_t*>(bounds.p);
    p.dst = static_cast<float*>(out.p);
    p.ld_dst = w.rows;
    p.max_rows = n;
    fp4::run(p, nullptr);
    std::vector<float> h((size_t) (n * w.rows));
    CK(cudaMemcpy(h.data(), out.p, h.size() * 4, cudaMemcpyDeviceToHost));
    return h;
}

int every_value() {
    Weights w(256 * 16, 64);
    for (int64_t r = 0; r < w.rows; ++r)
        for (int sub = 0; sub < 4; ++sub) {
            int c[16];
            for (int i = 0; i < 16; ++i) c[i] = (int) (i + r / 256) & 15;
            w.set_sub(r, sub, (int) (r + 64 * sub) & 255, c);
        }
    std::vector<uint16_t> one(64 * 64, 0);
    for (int k = 0; k < 64; ++k) one[(size_t) (k * 65)] = 0x3c00;
    Dev blob(w.blob.size()), a(one.size() * 2);
    CK(cudaMemcpy(blob.p, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(a.p, one.data(), one.size() * 2, cudaMemcpyHostToDevice));
    const std::vector<float> got = product(w, blob, a, 0, 64);
    int64_t differ = 0;
    for (int64_t k = 0; k < 64; ++k)
        for (int64_t r = 0; r < w.rows; ++r) differ += got[(size_t) (k * w.rows + r)] != (float) w.val[(size_t) (r * 64 + k)];
    std::printf("%s   256 scales x 16 codes x 16 places in 4 sub-blocks: %lld of %lld values differ\n", differ ? "FAIL" : "ok",
                (long long) differ, (long long) (64 * w.rows));
    return differ != 0;
}

int random_product(bool bench) {
    constexpr int64_t T = 4096, TC = 300;   // rows of the bench, rows checked
    std::mt19937 rng(31);
    Weights w(1024, 2048);
    for (int64_t r = 0; r < w.rows; ++r)
        for (int64_t sub = 0; sub < w.cols / 16; ++sub) {
            int c[16];
            for (int& v : c) v = (int) (rng() >> 28);
            w.set_sub(r, sub, (int) (rng() % 64), c);
        }
    std::vector<uint16_t> a((size_t) (T * w.cols));   // halves of either sign in [2^-7, 2)
    for (auto& v : a) {   // one draw per statement: kFrozen depends on their order
        const uint32_t sign = (uint32_t) (rng() & 0x8000u);
        v = (uint16_t) (sign | (0x2000u + rng() % 0x2000u));
    }
    const auto half = [](uint16_t h) {
        const double v = std::ldexp(1024 + (h & 1023), ((h >> 10) & 31) - 25);
        return h & 0x8000 ? -v : v;
    };
    Dev blob(w.blob.size()), da(a.size() * 2);
    CK(cudaMemcpy(blob.p, w.blob.data(), w.blob.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(da.p, a.data(), a.size() * 2, cudaMemcpyHostToDevice));
    const std::vector<float> all = product(w, blob, da, 0, TC);
    double abs_err = 0, rel_err = 0, term_err = 0;
    for (int64_t t = 0; t < TC; t += 13)
        for (int64_t r = 0; r < w.rows; ++r) {
            double sum = 0, terms = 0;
            for (int64_t k = 0; k < w.cols; ++k) {
                const double v = half(a[(size_t) (t * w.cols + k)]) * w.val[(size_t) (r * w.cols + k)];
                sum += v;
                terms += std::fabs(v);
            }
            const double e = std::fabs(all[(size_t) (t * w.rows + r)] - sum);
            abs_err = std::max(abs_err, e);
            if (sum != 0) rel_err = std::max(rel_err, e / std::fabs(sum));
            term_err = std::max(term_err, e / terms);
        }
    int bad = 0;
    const bool close = term_err <= (double) (w.cols / 16) * 0x1p-24;   // an FP32 rounding for every 16 columns added
    bad += !close;
    std::printf("%s   against double precision: max abs error %.3g, max rel error %.3g, max error over the sum of the terms' sizes %.3g\n",
                close ? "ok" : "FAIL", abs_err, rel_err, term_err);
    uint64_t h = 1469598103934665603ull;
    for (const float v : all) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        h = (h ^ u) * 1099511628211ull;
    }
    constexpr uint64_t kFrozen = 0xa2427168d816ed69ull;
    bad += h != kFrozen;
    std::printf("%s   hash %016llx, frozen %016llx\n", h == kFrozen ? "ok" : "FAIL", (unsigned long long) h, (unsigned long long) kFrozen);
    int differ = 0;
    for (const int64_t n : {1, 63, 64, 65, 128, 129, 200})
        for (const int64_t t0 : {(int64_t) 0, (int64_t) 37, TC - n}) {
            const std::vector<float> part = product(w, blob, da, t0, n);
            if (std::memcmp(part.data(), all.data() + t0 * w.rows, part.size() * 4) == 0) continue;
            std::printf("FAIL   rows [%lld, %lld) alone differ from the %lld-row product\n", (long long) t0, (long long) (t0 + n), (long long) TC);
            ++differ;
        }
    std::printf("%s   windows of 1 to 200 rows at 3 places: %s\n", differ ? "FAIL" : "ok", differ ? "differ" : "the whole product's bits");
    if (bench) {
        const int32_t bh[2] = {0, (int32_t) T};
        Dev bounds(8), out((size_t) (T * w.rows) * 4);
        CK(cudaMemcpy(bounds.p, bh, 8, cudaMemcpyHostToDevice));
        fp4::Product p;
        p.blob[0] = static_cast<const uint8_t*>(blob.p);
        p.w_rows = w.rows;
        p.w_cols = w.cols;
        p.n = 1;
        p.a4 = da.p;
        p.bounds = static_cast<const int32_t*>(bounds.p);
        p.dst = static_cast<float*>(out.p);
        p.ld_dst = w.rows;
        p.max_rows = T;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        double best = 1e30;
        for (int set = 0; set < 10; ++set) {
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 20; ++i) fp4::run(p, nullptr);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, 1e3 * ms / 20);
        }
        std::printf("bench  %lld rows x %lld x %lld: %.1f us a call, %.2f TFLOP/s\n", (long long) T, (long long) w.cols,
                    (long long) w.rows, best, 2e-6 * (double) (T * w.cols * w.rows) / best);
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
    }
    return bad + differ;
}

}  // namespace

int main(int argc, char** argv) {
#if BASALT_CUDA_CC >= 100
    (void) argc; (void) argv;
    std::printf("skip: this build has the FP4 tensor core kernels\n");
    return 77;
#else
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("skip: no card\n");
        return 77;
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int bad = every_value() + random_product(bench);
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
#endif
}
