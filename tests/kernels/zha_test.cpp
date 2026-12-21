// Both native INT8 layouts, the chunk boundary, summary selection, and a single-row replay.
// Keys and values are constant across channels with binary-exact group scales.
#include "basalt/kernels/zha.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt;
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
constexpr int n = 2176;
int code(int t, int h, bool v) { return v ? (t * 3 + h) % 11 - 5 : (t / 64 + h) % 7 + t % 2; }

double reference(int pos, int h) {
    // A unit query on channel zero. Each full chunk's key mean is its first key plus 1/2.
    const int far = std::max(0, (pos + 1 - 1024) / 64);
    double sum = 0, mass = 0;
    for (int first = 0; first < far; first += 16) {
        int best = first;
        for (int c = first; c < std::min(far, first + 16); ++c)
            if (code(64*c,h,false) > code(64*best,h,false)) best = c;
        for (int c = first; c < std::min(far, first + 16); ++c)
            for (int t = 64*c; t < 64*c+64; ++t) {
                const double w = std::exp(c == best ? double(code(t,h,false)) : code(c*64,h,false) + 0.5);
                sum += w * code(t,h,true);
                mass += w;
            }
    }
    for (int t = far * 64; t <= pos; ++t) {
        const double w = std::exp(double(code(t,h,false)));
        sum += w * code(t,h,true);
        mass += w;
    }
    return sum / mass;
}
bool run(bool ink) {
    const int heads = ink ? 8 : 2, qh = ink ? 24 : 32;
    const int row = zha::row_bytes(ink, heads), step = zha::summary_step(heads);
    zha::Cache cache;
    std::string err;
    if (!cache.init(ink, heads, 1, 1, n, UINT64_MAX, err)) return false;
    uint8_t* pool;
    check(cudaMalloc(&pool, 2 * n * step));
    auto& a = cache.bind(0, pool, pool + n * step, step);
    std::vector<uint8_t> bytes(row * n);
    for (int v = 0; v < 2; ++v) {
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < heads; ++h) {
                uint8_t* p = bytes.data() + t * row;
                std::fill_n(p + h * (ink ? 144 : 128), 128, uint8_t(code(t,h,v != 0)));
                int scale = ink ? h * 144 + 128 : heads * 128 + h * 4;
                p[scale+1] = p[scale+3] = 0x3c;   // fp16 1
            }
        check(cudaMemcpy2D(v ? a.v : a.k, a.stride, bytes.data(), row, row, n, cudaMemcpyDefault));
    }
    constexpr int rows = 128;
    std::vector<float> q(rows * qh * 128);
    for (size_t i = 0; i < q.size(); i += 128) q[i] = 1;
    int pos[rows];
    for (int i = 0; i < rows; ++i) pos[i] = n - rows + i;
    int* dp;
    float *dq, *out;
    check(cudaMalloc(&dp, sizeof pos));
    check(cudaMalloc(&dq, q.size() * sizeof(float)));
    check(cudaMalloc(&out, q.size() * sizeof(float)));
    check(cudaMemcpy(dp, pos, sizeof pos, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    cache.rebuild(n - rows, nullptr);
    zha::attend(a, {dp, dq, qh, 1.f, out}, rows, nullptr);
    check(cudaMemcpy(q.data(), out, q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < qh; ++j) {
            const double expected = reference(pos[i], j / (qh / heads));
            for (int d = 0; d < 128; ++d) {
                const double diff = std::abs(q[(i * qh + j) * 128 + d] - expected);
                if (!std::isfinite(diff)) return false;
                worst = std::max(worst, diff);
            }
        }
    zha::attend(a, {dp + rows - 1, dq, qh, 1.f, out}, 1, nullptr);
    std::vector<float> last(qh * 128);
    check(cudaMemcpy(last.data(), out, last.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(dp)); check(cudaFree(dq)); check(cudaFree(out)); check(cudaFree(pool));
    std::printf("%s max absolute error %.8g\n", ink ? "inkling2" : "museglimmer", worst);
    return worst < 1e-5 && std::equal(last.begin(), last.end(), q.end() - last.size());
}
}  // namespace
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    return run(false) && run(true) ? 0 : 1;
}
