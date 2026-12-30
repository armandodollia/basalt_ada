// tests/kernels/route_tail_skip_parity.cpp - the route tail skip against a plain CPU rule.
//
//     build/route_tail_skip_parity [--bench]
//
// Random windows of 1..8 tokens at each MoE model's geometry (512 experts top 10, 384 top 6, 512 top 16: distinct within
// a token, shared between tokens), random residency on 1..4 tables, ranks 1..k-1, weights sorted as the router leaves
// them and shuffled. An entry must be dropped (id -1, weight 0) exactly when no table holds its expert and every entry
// naming it ranks R or lower by weight in its token; every other id and weight must be untouched, and the counters
// must match the reference.
//
// --bench: one launch of the window kernel at the largest window, timed over many launches.
#include <cstddef>

#include "basalt/kernels/route_lossy.hpp"

#include <cuda_runtime.h>

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {
constexpr int kMaxExperts = 512, kMaxT = 8;
struct Geometry {
    int experts, top;
};
constexpr Geometry kGeometries[] = {{512, 10}, {384, 6}, {512, 16}};

// the entry's rank by weight in its token: heavier entries first, equal weights in position order
int weight_rank(const std::vector<float>& w, int i, int top) {
    const int base = i - i % top;
    int r = 0;
    for (int j = 0; j < top; ++j) r += w[base + j] > w[i] || (w[base + j] == w[i] && base + j < i);
    return r;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_tail_skip_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261030);
    int32_t *d_ids = nullptr, *d_tab[ResidentTabs::kMax] = {};
    float* d_w = nullptr;
    unsigned long long* d_cnt = nullptr;
    cudaMalloc(&d_ids, kRouteTailSkipWide * 4);
    cudaMalloc(&d_w, kRouteTailSkipWide * 4);
    cudaMalloc(&d_cnt, 8 * 8);
    for (auto& t : d_tab) cudaMalloc(&t, kMaxExperts * 4);
    cudaMemset(d_cnt, 0, 8 * 8);
    long bad = 0, dropped = 0, total = 0, missed = 0;
    for (int it = 0; it < 6000; ++it) {
        const int kExperts = kGeometries[it % 3].experts, kTop = kGeometries[it % 3].top;
        const int nt = 1 + (int) (rng() % kMaxT), n = nt * kTop, R = 1 + (int) (rng() % (kTop - 1));
        const int ntab = 1 + (int) (rng() % ResidentTabs::kMax);
        const int pool = kTop + 2 + (int) (rng() % 60);   // a small pool of experts so the tokens share them
        std::vector<std::vector<int32_t>> tab(ntab, std::vector<int32_t>(kExperts));
        for (auto& t : tab)
            for (int e = 0; e < kExperts; ++e) t[e] = rng() % (3 + ntab) == 0 ? e : -1;
        std::vector<int32_t> ids(n);
        std::vector<float> w(n);
        std::vector<int32_t> p(kExperts);
        std::iota(p.begin(), p.end(), 0);
        for (int t = 0; t < nt; ++t) {
            std::vector<int32_t> q(pool);
            for (int j = 0; j < pool; ++j) q[j] = (int32_t) (j * 13 % kExperts);
            std::shuffle(q.begin(), q.end(), rng);
            std::vector<float> ww(kTop);
            for (auto& x : ww) x = 0.01f + (float) (rng() % 1000) / 1000.0f;
            if (it % 2 == 0) std::sort(ww.begin(), ww.end(), std::greater<float>());   // the router's order
            if (it % 7 == 0) ww[3] = ww[4];                                            // an exact tie
            for (int j = 0; j < kTop; ++j) { ids[t * kTop + j] = q[j]; w[t * kTop + j] = ww[j]; }
        }
        std::vector<int32_t> want = ids;
        std::vector<float> wantw = w;
        long want_miss = 0, want_drop = 0;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            bool held = false;
            for (const auto& t : tab) held |= t[e] >= 0;
            if (held) continue;
            ++want_miss;
            bool keep = false;
            for (int j = 0; j < n && !keep; ++j) keep = ids[j] == e && weight_rank(w, j, kTop) < R;
            if (!keep) { want[i] = -1; wantw[i] = 0.0f; ++want_drop; }
        }
        ResidentTabs held;
        for (int q = 0; q < ntab; ++q) {
            cudaMemcpy(d_tab[q], tab[q].data(), kExperts * 4, cudaMemcpyHostToDevice);
            held.add(d_tab[q]);
        }
        cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 3 * 8);
        route_tail_skip(d_ids, d_w, held, n, kTop, R, kExperts, d_cnt, nullptr);
        std::vector<int32_t> gi(n);
        std::vector<float> gw(n);
        unsigned long long c[3] = {};
        cudaMemcpy(gi.data(), d_ids, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gw.data(), d_w, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(c, d_cnt, sizeof c, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) bad += gi[i] != want[i] || std::memcmp(&gw[i], &wantw[i], 4) != 0;
        bad += (long) c[0] != n || (long) c[1] != want_miss || (long) c[2] != want_drop;
        total += n;
        missed += want_miss;
        dropped += want_drop;
    }
    std::printf("route_tail_skip_parity: %ld of %ld entries dropped (%ld held by no GPU), %ld mismatches\n", dropped, total,
                missed, bad);
    // Tiered weight-threshold skip + warm-drop ID encoding + 8-element counters against plain CPU reference.
    long t_bad = 0, t_dropped = 0, t_disk = 0, t_disk_dropped = 0, t_total = 0;
    for (int it = 0; it < 3000; ++it) {
        const int kExperts = kGeometries[it % 3].experts, kTop = kGeometries[it % 3].top;
        const int nt = 1 + (int) (rng() % kMaxT), n = nt * kTop;
        const int ntab = 1 + (int) (rng() % ResidentTabs::kMax);
        const int pool = kTop + 2 + (int) (rng() % 60);
        std::vector<std::vector<int32_t>> tab(ntab, std::vector<int32_t>(kExperts));
        for (auto& t : tab)
            for (int e = 0; e < kExperts; ++e) {
                const int m = (int) (rng() % 6);
                t[e] = m == 0 ? e : m <= 2 ? kResidentRam : kResidentDisk;
            }
        std::vector<int32_t> ids(n);
        std::vector<float> w(n);
        for (int t = 0; t < nt; ++t) {
            std::vector<int32_t> q(pool);
            for (int j = 0; j < pool; ++j) q[j] = (int32_t) (j * 17 % kExperts);
            std::shuffle(q.begin(), q.end(), rng);
            std::vector<float> ww(kTop);
            for (auto& x : ww) x = 0.01f + (float) (rng() % 1000) / 1000.0f;
            if (it % 2 == 0) std::sort(ww.begin(), ww.end(), std::greater<float>());
            if (it % 7 == 0) ww[1] = ww[2];
            for (int j = 0; j < kTop; ++j) { ids[t * kTop + j] = q[j]; w[t * kTop + j] = ww[j]; }
        }
        RouteSkipArgs args;
        args.rank = (it % 3 == 0) ? 0 : 1 + (int) (rng() % (kTop - 1));
        args.ssd_thresh = (it % 4 == 0) ? 0.0f : 0.05f + 0.05f * (float) (rng() % 6);
        args.ram_thresh = (it % 5 == 0) ? 0.0f : 0.04f + 0.03f * (float) (rng() % 4);
        args.ssd_warm = (it % 2) == 0;
        if (!args.active()) args.ssd_thresh = 0.20f;
        const bool has_ram = (it % 9) != 0;
        std::vector<int32_t> want = ids;
        std::vector<float> wantw = w;
        std::vector<uint8_t> droppable(n, 0), is_miss(n, 0), is_disk(n, 0);
        long want_miss = 0, want_drop = 0, want_disk = 0, want_disk_drop = 0;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            bool g = false, r_in = false;
            for (const auto& t : tab) { g |= t[e] >= 0; r_in |= t[e] == kResidentRam; }
            is_miss[i] = !g;
            is_disk[i] = has_ram && !g && !r_in;
            if (is_miss[i]) ++want_miss;
            if (is_disk[i]) ++want_disk;
            const int rk = weight_rank(w, i, kTop);
            bool ok = args.rank >= 1 && args.rank < kTop && rk >= args.rank;
            if (!ok && is_miss[i] && rk >= 1) {
                const int base = i - i % kTop;
                float sum = 0.0f;
                for (int j = 0; j < kTop; ++j) sum += w[base + j];
                const float share = sum > 0.0f ? w[i] / sum : 0.0f;
                const float thr = is_disk[i] ? args.ssd_thresh : args.ram_thresh;
                if (thr > 0.0f && share < thr) ok = true;
            }
            droppable[i] = ok ? 1 : 0;
        }
        for (int i = 0; i < n; ++i) {
            if (!is_miss[i]) continue;
            bool drop = true;
            for (int j = 0; j < n && drop; ++j)
                if (ids[j] == ids[i] && !droppable[j]) drop = false;
            if (drop) {
                want[i] = (args.ssd_warm && is_disk[i]) ? encode_ssd_warm_drop(ids[i]) : -1;
                wantw[i] = 0.0f;
                ++want_drop;
                if (is_disk[i]) ++want_disk_drop;
            }
        }
        ResidentTabs held;
        held.has_ram = has_ram;
        for (int q = 0; q < ntab; ++q) {
            cudaMemcpy(d_tab[q], tab[q].data(), kExperts * 4, cudaMemcpyHostToDevice);
            held.add(d_tab[q]);
        }
        cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 8 * 8);
        route_skip_tiered(d_ids, d_w, held, n, kTop, args, kExperts, d_cnt, nullptr);
        std::vector<int32_t> gi(n);
        std::vector<float> gw(n);
        unsigned long long c[8] = {};
        cudaMemcpy(gi.data(), d_ids, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gw.data(), d_w, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(c, d_cnt, sizeof c, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) t_bad += gi[i] != want[i] || std::memcmp(&gw[i], &wantw[i], 4) != 0;
        t_bad += (long) c[0] != n || (long) c[1] != want_miss || (long) c[2] != want_drop ||
                 (long) c[3] != 0 || (long) c[4] != 0 || (long) c[5] != 0 ||
                 (long) c[6] != want_disk || (long) c[7] != want_disk_drop;
        t_total += n;
        t_dropped += want_drop;
        t_disk += want_disk;
        t_disk_dropped += want_disk_drop;
    }
    // Batch-width / position invariance for disjoint-expert tokens (T=1 vs inside T=8), plus edge cases (negative/OOB IDs,
    // zero-sum weights, out-of-range rank with zero thresholds) and wide DeepSeek batches (21, 22, 43, 64 rows at k=6).
    {
        constexpr int kExperts = 384, kTop = 6;
        std::vector<int32_t> tab(kExperts, kResidentDisk);
        for (int e = 0; e < kExperts; ++e) tab[e] = (e % 6 == 0) ? 0 : (e % 3 != 0) ? kResidentRam : kResidentDisk;
        ResidentTabs held;
        held.has_ram = true;
        cudaMemcpy(d_tab[0], tab.data(), kExperts * 4, cudaMemcpyHostToDevice);
        held.add(d_tab[0]);
        RouteSkipArgs args;
        args.rank = 4;
        args.ssd_thresh = 0.20f;
        args.ram_thresh = 0.10f;
        args.ssd_warm = true;

        // Disjoint tokens across T=8: each token alone (T=1) must match its slice inside T=8 bit for bit.
        std::vector<int32_t> ids8(8 * kTop);
        std::vector<float> w8(8 * kTop);
        for (int t = 0; t < 8; ++t) {
            for (int j = 0; j < kTop; ++j) {
                ids8[t * kTop + j] = t * kTop + j;
                w8[t * kTop + j] = (float) (kTop - j) * 0.15f;
            }
        }
        cudaMemcpy(d_ids, ids8.data(), ids8.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w8.data(), w8.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 8 * 8);
        route_skip_tiered(d_ids, d_w, held, 8 * kTop, kTop, args, kExperts, d_cnt, nullptr);
        std::vector<int32_t> gi8(8 * kTop);
        std::vector<float> gw8(8 * kTop);
        cudaMemcpy(gi8.data(), d_ids, gi8.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gw8.data(), d_w, gw8.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < 8; ++t) {
            cudaMemcpy(d_ids, ids8.data() + t * kTop, kTop * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w8.data() + t * kTop, kTop * 4, cudaMemcpyHostToDevice);
            route_skip_tiered(d_ids, d_w, held, kTop, kTop, args, kExperts, nullptr, nullptr);
            std::vector<int32_t> gi1(kTop);
            std::vector<float> gw1(kTop);
            cudaMemcpy(gi1.data(), d_ids, kTop * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gw1.data(), d_w, kTop * 4, cudaMemcpyDeviceToHost);
            for (int j = 0; j < kTop; ++j)
                t_bad += gi1[j] != gi8[t * kTop + j] || std::memcmp(&gw1[j], &gw8[t * kTop + j], 4) != 0;
        }

        // Edge cases: negative/OOB IDs stay untouched, zero-sum weights stay safe, and rank>=k with zero thresholds is a no-op.
        std::vector<int32_t> eids = {-1, INT32_MIN, kExperts, 3, 9, 15};
        std::vector<float> ew = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        cudaMemcpy(d_ids, eids.data(), kTop * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, ew.data(), kTop * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 8 * 8);
        RouteSkipArgs noop_args;
        noop_args.rank = kTop;
        route_skip_tiered(d_ids, d_w, held, kTop, kTop, noop_args, kExperts, d_cnt, nullptr);
        std::vector<int32_t> eout(kTop);
        unsigned long long ec[8] = {};
        cudaMemcpy(eout.data(), d_ids, kTop * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ec, d_cnt, sizeof ec, cudaMemcpyDeviceToHost);
        t_bad += (eout != eids) || ec[0] != 0;

        route_skip_tiered(d_ids, d_w, held, kTop, kTop, args, kExperts, d_cnt, nullptr);
        cudaMemcpy(eout.data(), d_ids, kTop * 4, cudaMemcpyDeviceToHost);
        t_bad += eout[0] != -1 || eout[1] != INT32_MIN || eout[2] != kExperts;

        // Wide batch boundaries: 21 (126), 22 (132), 43 (258), and 64 (384) rows at k=6 with cross-window sharing
        // between row 0 (rank 0 keeps SSD expert 3) and the last row (rank 5 would otherwise drop it).
        for (int rows : {21, 22, 43, 64}) {
            const int n = rows * kTop;
            std::vector<int32_t> wids(n);
            std::vector<float> ww(n);
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < kTop; ++j) {
                    wids[r * kTop + j] = (j == 0) ? 0 : (j == 5) ? 9 : (1 + j);
                    ww[r * kTop + j] = (j == 0) ? 0.50f : (j == 5) ? 0.04f : 0.115f;
                }
            }
            wids[0] = 3;                          // row 0 rank 0: SSD expert 3 (must be kept)
            wids[(rows - 1) * kTop + 5] = 3;      // last row rank 5: same SSD expert 3 (must be kept via sharing!)
            wids[(rows - 1) * kTop + 4] = 15;     // last row rank 4: SSD expert 15 only in tail (must be warm-dropped!)
            ww[(rows - 1) * kTop + 4] = 0.05f;
            cudaMemcpy(d_ids, wids.data(), n * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, ww.data(), n * 4, cudaMemcpyHostToDevice);
            cudaMemset(d_cnt, 0, 8 * 8);
            route_skip_tiered(d_ids, d_w, held, n, kTop, args, kExperts, d_cnt, nullptr, kRouteTailSkipWide);
            std::vector<int32_t> wgi(n);
            unsigned long long wc[8] = {};
            cudaMemcpy(wgi.data(), d_ids, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(wc, d_cnt, sizeof wc, cudaMemcpyDeviceToHost);
            t_bad += (long) wc[0] != n || wgi[0] != 3 || wgi[(rows - 1) * kTop + 5] != 3 ||
                     wgi[(rows - 1) * kTop + 4] != encode_ssd_warm_drop(15);
        }
    }
    std::printf("route_skip_tiered_parity: %ld of %ld dropped (%ld of %ld SSD), %ld mismatches\n",
                t_dropped, t_total, t_disk_dropped, t_disk, t_bad);
    bad += t_bad;
    if (bench) {
        constexpr int kWarmup = 100, kRuns = 2000, kTotal = kWarmup + kRuns;
        cudaStream_t s;
        cudaStreamCreate(&s);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);

        // Legacy route_tail_skip bench: independent untouched windows per launch and fresh 4-table residency.
        {
            ResidentTabs held;
            for (int t = 0; t < ResidentTabs::kMax; ++t) {
                std::vector<int32_t> tab(kMaxExperts, -1);
                for (int e = 0; e < kMaxExperts; ++e) tab[e] = (e + t) % 8 == 0 ? e : -1;
                cudaMemcpy(d_tab[t], tab.data(), kMaxExperts * 4, cudaMemcpyHostToDevice);
                held.add(d_tab[t]);
            }
            constexpr int kTop = 16, kWinN = kMaxT * kTop;
            std::vector<int32_t> ids((size_t) kTotal * kWinN);
            std::vector<float> w((size_t) kTotal * kWinN, 0.1f);
            for (int run = 0; run < kTotal; ++run) {
                for (int t = 0; t < kMaxT; ++t) {
                    const size_t base = ((size_t) run * kMaxT + t) * kTop;
                    for (int j = 0; j < kTop; ++j) {
                        ids[base + j] = (int32_t) ((rng() % (kMaxExperts / kTop)) * kTop + j);
                        w[base + j] = (float) (kTop - j) / (float) kTop;
                    }
                }
            }
            int32_t* d_bids = nullptr;
            float* d_bw = nullptr;
            cudaMalloc(&d_bids, ids.size() * 4);
            cudaMalloc(&d_bw, w.size() * 4);
            cudaMemcpy(d_bids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_bw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
            for (int i = 0; i < kWarmup; ++i)
                route_tail_skip(d_bids + (size_t) i * kWinN, d_bw + (size_t) i * kWinN, held, kWinN, kTop, 7, kMaxExperts,
                                d_cnt, s);
            cudaStreamSynchronize(s);
            cudaMemsetAsync(d_cnt, 0, 8 * 8, s);
            cudaEventRecord(a, s);
            for (int i = 0; i < kRuns; ++i)
                route_tail_skip(d_bids + (size_t) (kWarmup + i) * kWinN, d_bw + (size_t) (kWarmup + i) * kWinN, held, kWinN,
                                kTop, 7, kMaxExperts, d_cnt, s);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            unsigned long long bc[8] = {};
            cudaMemcpy(bc, d_cnt, sizeof bc, cudaMemcpyDeviceToHost);
            bad += bc[0] != (unsigned long long) kRuns * kWinN || bc[2] != (unsigned long long) kRuns * kWinN / 4;
            std::printf("route_tail_skip_parity: bench %d-token window, top 16, 4 tables: %.2f us per launch (%llu dropped)\n",
                        kMaxT, 1000.0 * ms / kRuns, bc[2]);
            cudaFree(d_bids);
            cudaFree(d_bw);
        }

        // Tiered route_skip_tiered bench: fresh 384-expert 3-tier table and independent untouched windows per launch.
        {
            constexpr int kBenchExp = 384, kBenchT = 6, kBenchTop = 6, kBenchN = kBenchT * kBenchTop;
            std::vector<int32_t> ttab(kBenchExp, kResidentDisk);
            for (int e = 0; e < 24; ++e) ttab[e] = e;
            for (int e = 24; e < 156; ++e) ttab[e] = kResidentRam;
            int32_t* d_ttab = nullptr;
            cudaMalloc(&d_ttab, kBenchExp * 4);
            cudaMemcpy(d_ttab, ttab.data(), kBenchExp * 4, cudaMemcpyHostToDevice);
            ResidentTabs theld;
            theld.has_ram = true;
            theld.add(d_ttab);

            constexpr float kBaseW[kBenchTop] = {0.42f, 0.22f, 0.14f, 0.10f, 0.07f, 0.05f};
            std::vector<int32_t> tids((size_t) kTotal * kBenchN);
            std::vector<float> tw((size_t) kTotal * kBenchN);
            for (int run = 0; run < kTotal; ++run) {
                for (int t = 0; t < kBenchT; ++t) {
                    const size_t base = ((size_t) run * kBenchT + t) * kBenchTop;
                    int32_t start = (int32_t) (rng() % kBenchExp);
                    for (int j = 0; j < kBenchTop; ++j) {
                        tids[base + j] = (start + j * 53) % kBenchExp;
                        tw[base + j] = kBaseW[j];
                    }
                }
            }
            int32_t* d_tids = nullptr;
            float* d_tw = nullptr;
            cudaMalloc(&d_tids, tids.size() * 4);
            cudaMalloc(&d_tw, tw.size() * 4);
            cudaMemcpy(d_tids, tids.data(), tids.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_tw, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice);

            const RouteSkipArgs targs{4, 0.20f, 0.10f, true};
            for (int i = 0; i < kWarmup; ++i)
                route_skip_tiered(d_tids + (size_t) i * kBenchN, d_tw + (size_t) i * kBenchN, theld, kBenchN, kBenchTop, targs,
                                  kBenchExp, d_cnt, s, kRouteTailSkipWide);
            cudaStreamSynchronize(s);
            cudaMemsetAsync(d_cnt, 0, 8 * 8, s);
            cudaEventRecord(a, s);
            for (int i = 0; i < kRuns; ++i)
                route_skip_tiered(d_tids + (size_t) (kWarmup + i) * kBenchN, d_tw + (size_t) (kWarmup + i) * kBenchN, theld,
                                  kBenchN, kBenchTop, targs, kBenchExp, d_cnt, s, kRouteTailSkipWide);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            unsigned long long bc[8] = {};
            cudaMemcpy(bc, d_cnt, sizeof bc, cudaMemcpyDeviceToHost);
            bad += bc[0] != (unsigned long long) kRuns * kBenchN || bc[2] <= (unsigned long long) kRuns ||
                   bc[7] <= (unsigned long long) kRuns;
            std::printf("route_skip_tiered_parity: bench %d-token window, top %d, %d experts: %.2f us per launch (%llu dropped, %llu SSD dropped)\n",
                        kBenchT, kBenchTop, kBenchExp, 1000.0 * ms / kRuns, bc[2], bc[7]);
            cudaFree(d_tids);
            cudaFree(d_tw);
            cudaFree(d_ttab);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaStreamDestroy(s);
    }
    return bad == 0 && dropped > 0 && t_dropped > 0 && t_disk_dropped > 0 ? 0 : 1;
}
