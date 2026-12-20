// tests/models/museglimmer/attn_parity.cpp - the prompt attention against a CPU reference in double over the same fp16
// queries and the keys and values as the cache decodes them (fp16, E4M3, int8 with its group scales): 32 query heads
// over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring of 4128 cells) and a global one, rows
// that start past the window, the output times sigmoid of the gate. Each case also runs as two calls of other widths
// and positions and must give the same bits. Exits 77 without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// One position's keys or values [KV][HD] into a cell of type t; dec gets the values the kernel reads back.
void encode(mg::KvType t, const float* x, int kv, int hd, uint8_t* cell, double* dec) {
    if (t == mg::KvType::F16) {
        for (int i = 0; i < kv * hd; ++i) {
            const __half h = __float2half_rn(x[i]);
            std::memcpy(cell + 2 * i, &h, 2);
            dec[i] = __half2float(h);
        }
    } else if (t == mg::KvType::F8) {
        for (int i = 0; i < kv * hd; ++i) {
            const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(x[i], __NV_SATFINITE, __NV_E4M3);
            cell[i] = b;
            dec[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
        }
    } else {   // I8: codes [kv][hd], then an fp16 scale per kKvGroup channels
        __half* scales = reinterpret_cast<__half*>(cell + (size_t) kv * hd);
        for (int g = 0; g < kv * hd / mg::kKvGroup; ++g) {
            float m = 0;
            for (int i = 0; i < mg::kKvGroup; ++i) m = std::max(m, std::fabs(x[g * mg::kKvGroup + i]));
            const __half sc = __float2half_rn(m > 0 ? m / 127.f : 1.f);
            std::memcpy(&scales[g], &sc, 2);
            for (int i = 0; i < mg::kKvGroup; ++i) {
                const int at = g * mg::kKvGroup + i;
                const int c = (int) std::max(-127.f, std::min(127.f, std::nearbyint(x[at] / __half2float(sc))));
                cell[at] = (uint8_t) (int8_t) c;
                dec[at] = __half2float(__float2half_rn((float) c * __half2float(sc)));
            }
        }
    }
}

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, mg::KvType t, int window, int64_t cap, int64_t pos0, int rows, double q_std, int split) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cb = mg::kv_cell_bytes(t, KV, HD);
    std::vector<uint8_t> kc((size_t) (cap * cb)), vc(kc.size());
    std::vector<double> kd(kf.size()), vd(vf.size());
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
        const size_t at = (size_t) (p * KV * HD);
        encode(t, &kf[at], KV, HD, &kc[(size_t) ((p % cap) * cb)], &kd[at]);
        encode(t, &vf[at], KV, HD, &vc[(size_t) ((p % cap) * cb)], &vd[at]);
    }
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv_type = t;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<float> out(q.size()), again(q.size());
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaMemcpy(again.data(), dout, again.size() * 4, cudaMemcpyDeviceToHost));
    // the same rows as two calls, split at `split`: other widths and other first positions
    std::vector<float> parts(q.size());
    for (int part = 0; part < 2; ++part) {
        const int r0 = part ? split : 0, n = part ? rows - split : split;
        mg::AttnPrompt b = a;
        const size_t at = (size_t) r0 * H * HD;
        b.q = dq + at, b.gate = dg + at, b.out = dout + at, b.pos0 = pos0 + r0;
        mg::attn_prompt(b, n, nullptr);
    }
    ck(cudaMemcpy(parts.data(), dout, parts.size() * 4, cudaMemcpyDeviceToHost));
    // the reference on every 7th row (and the last): fp16 q, k, v as the kernel reads them, everything else in double
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += fp16(qr[i]) * kd[(size_t) ((j * KV + kh) * HD + i)];
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * vd[(size_t) ((j * KV + kh) * HD + i)];
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    check(std::equal(out.begin(), out.end(), parts.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits as two calls of other widths");
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    for (const mg::KvType t : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8}) {
        std::printf("-- %s\n", mg::kv_name(t));
        run("sliding window 2048, ring of 4128, rows 3000..3299", t, 2048, 4128, 3000, 300, 0.25, 37);
        run("global, rows 2048..2347 over every key", t, 0, 2048 + 300, 2048, 300, 0.25, 129);
        run("global, sharp scores, rows 0..199", t, 0, 200, 0, 200, 0.6, 64);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
