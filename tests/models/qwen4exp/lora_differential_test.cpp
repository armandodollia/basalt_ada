// tests/models/qwen4exp/lora_differential_test.cpp - the merge itself, held against an implementation written from
// the conventions rather than from the code: production f32 rows versus an independent double-precision reference on
// random adapters in every stored order; bit-identity across thread counts (rows are independent and each element's
// sum runs over the rank in one fixed order); Rows/Cols permutations equal to the same delta expressed without them,
// bit for bit; a zero row requantizing to zero codes and a zero scale. Host only.
#include "lora_fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace li = basalt::models::qwen4exp::lora_internal;
namespace fx = basalt::tests::lora_fixture;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// the test geometry, as in the positive test: k=2 key heads, 4 value heads of dim 8.
static constexpr int64_t K = 2, V = 4, D = 8;

using Merged = std::pair<std::vector<uint8_t>, std::vector<float>>;

// one production merge from a fresh copy of the synthetic projection, through the given stored order.
static Merged merge_once(int64_t in, int64_t out, int64_t rank, float scale, const std::vector<float>& a,
                         const std::vector<float>& b, li::Perm perm, int64_t first,
                         const std::vector<int64_t>* col_src, const std::vector<uint8_t>& base_codes,
                         const std::vector<float>& base_scales, int thread_cap) {
    Merged m{base_codes, base_scales};   // copies: the merge mutates in place
    li::merge_rows(in, out, rank, scale, a.data(), b.data(), perm, first, K, V, D, col_src, m.first.data(),
                   m.second.data(), thread_cap);
    return m;
}

// production against the reference: every mismatch explained (±1 on a rounding boundary with agreeing scales), the
// rate sane, and nothing larger than one step anywhere. `scale_d` is what BOTH sides scale by - the float the engine
// computes cast back up, so a scale that is not exact in binary does not read as a disagreement.
static void diff_check(const std::string& what, int64_t in, int64_t out, int64_t rank, double scale_d,
                       const std::vector<float>& a, const std::vector<float>& b, const std::vector<uint8_t>& base_codes,
                       const std::vector<float>& base_scales, const Merged& prod, const std::vector<int64_t>* row_src,
                       const std::vector<int64_t>* col_src) {
    std::vector<uint8_t> ref_codes = base_codes;
    std::vector<float> ref_scales = base_scales;
    std::vector<double> q_ref((size_t) out * (size_t) in);
    fx::ref_merge(in, out, rank, scale_d, a.data(), b.data(), row_src, col_src, ref_codes, ref_scales, &q_ref);

    const fx::DiffReport r = fx::compare_merged(prod.first, prod.second, ref_codes, ref_scales, in, &q_ref);
    check(r.unexplained == 0 && r.worst_delta <= 1,
          what + ": every mismatch explained (" + std::to_string(r.mismatches) + " of " + std::to_string(out * in) +
              ", worst step " + std::to_string(r.worst_delta) + ")");
    const double rate = (double) r.mismatches / (double)(out * in);
    check(rate < 0.005, what + ": mismatch rate " + std::to_string(rate) + " stays under half a percent");
    check(r.worst_scale_rel < 1e-3, what + ": row scales agree with the reference (worst rel " +
                                        std::to_string(r.worst_scale_rel) + ")");

    int64_t changed = 0;
    for (size_t i = 0; i < base_codes.size(); ++i)
        if (prod.first[i] != base_codes[i]) ++changed;
    check(changed > 0, what + ": the delta actually moved codes (" + std::to_string(changed) + " elements)");
}

int main() {
    // ---- A: unpermuted attention-shaped projection, alpha/rank exact (12/3 = 4).
    {
        const int64_t in = 48, out = 24, rank = 3;
        const std::vector<float> a = fx::small_matrix(rank, in, 101);
        const std::vector<float> b = fx::small_matrix(out, rank, 102);
        std::vector<uint8_t> base_codes;
        std::vector<float> base_scales;
        fx::synth_projection(in, out, 7, base_codes, base_scales);

        const Merged prod = merge_once(in, out, rank, (float) 4.0, a, b, li::Perm::None, 0, nullptr, base_codes,
                                       base_scales, 16);
        diff_check("attn-like [24][48] rank 3", in, out, rank, 4.0, a, b, base_codes, base_scales, prod, nullptr, nullptr);

        // the same merge pinned to one thread must be bit-identical: rows are independent and each element's sum
        // runs over the rank in one fixed order, so chunking cannot reach the bits.
        const Merged single = merge_once(in, out, rank, (float) 4.0, a, b, li::Perm::None, 0, nullptr, base_codes,
                                         base_scales, 1);
        check(prod.first == single.first && prod.second == single.second,
              "thread-count invariance: one thread and many produce the same bits");
    }

    // ---- B: GDN rows above `first` (attn_qkv's stored order), a scale that is exact (5/2 = 2.5).
    std::vector<int64_t> row_src_b;
    {
        const int64_t in = 16, out = 64, rank = 2, first = 2 * K * D;   // 32: q and k channels ahead of the value rows
        const std::vector<float> a = fx::small_matrix(rank, in, 201);
        const std::vector<float> b = fx::small_matrix(out, rank, 202);
        row_src_b.resize((size_t) out);
        for (int64_t j = 0; j < out; ++j) row_src_b[(size_t) j] = fx::spec_gdn_src(j, first, V, K, D);

        std::vector<uint8_t> base_codes;
        std::vector<float> base_scales;
        fx::synth_projection(in, out, 17, base_codes, base_scales);

        const Merged prod = merge_once(in, out, rank, (float) 2.5, a, b, li::Perm::Rows, first, nullptr, base_codes,
                                       base_scales, 16);
        diff_check("qkv-like rows [64][16] rank 2", in, out, rank, 2.5, a, b, base_codes, base_scales, prod, &row_src_b,
                   nullptr);

        const Merged single = merge_once(in, out, rank, (float) 2.5, a, b, li::Perm::Rows, first, nullptr, base_codes,
                                         base_scales, 1);
        check(prod.first == single.first && prod.second == single.second, "thread-count invariance under the row permutation");

        // the same delta without the permutation: pre-permute B into stored order and merge unpermuted - every element
        // sees the same values added in the same order, so the bits must agree.
        std::vector<float> b_perm((size_t) out * rank);
        for (int64_t j = 0; j < out; ++j)
            for (int64_t kk = 0; kk < rank; ++kk)
                b_perm[(size_t) j * rank + (size_t) kk] = b[(size_t) row_src_b[(size_t) j] * rank + (size_t) kk];
        const Merged equiv = merge_once(in, out, rank, (float) 2.5, a, b_perm, li::Perm::None, 0, nullptr, base_codes,
                                        base_scales, 16);
        check(prod.first == equiv.first && prod.second == equiv.second,
              "GDN rows equal the same delta expressed without the permutation, bit for bit");
    }

    // ---- C: GDN columns (ssm_out's stored order), first=0.
    {
        const int64_t in = 32, out = 16, rank = 4;   // in = v*d = 32 columns, permuted above first=0
        std::vector<int64_t> col_src((size_t) in);
        for (int64_t c = 0; c < in; ++c) col_src[(size_t) c] = fx::spec_gdn_src(c, 0, V, K, D);
        const std::vector<float> a = fx::small_matrix(rank, in, 301);
        const std::vector<float> b = fx::small_matrix(out, rank, 302);

        std::vector<uint8_t> base_codes;
        std::vector<float> base_scales;
        fx::synth_projection(in, out, 27, base_codes, base_scales);

        const Merged prod = merge_once(in, out, rank, (float) 2.0, a, b, li::Perm::Cols, 0, &col_src, base_codes,
                                       base_scales, 16);
        diff_check("ssm_out-like cols [16][32] rank 4", in, out, rank, 2.0, a, b, base_codes, base_scales, prod, nullptr,
                   &col_src);

        const Merged single = merge_once(in, out, rank, (float) 2.0, a, b, li::Perm::Cols, 0, &col_src, base_codes,
                                         base_scales, 1);
        check(prod.first == single.first && prod.second == single.second, "thread-count invariance under the column permutation");

        // pre-permute A's columns into stored order and merge unpermuted: bit for bit the same.
        std::vector<float> a_perm((size_t) rank * (size_t) in);
        for (int64_t kk = 0; kk < rank; ++kk)
            for (int64_t c = 0; c < in; ++c)
                a_perm[(size_t) kk * in + (size_t) c] = a[(size_t) kk * in + (size_t) col_src[(size_t) c]];
        const Merged equiv = merge_once(in, out, rank, (float) 2.0, a_perm, b, li::Perm::None, 0, nullptr, base_codes,
                                        base_scales, 16);
        check(prod.first == equiv.first && prod.second == equiv.second,
              "GDN columns equal the same delta expressed without the permutation, bit for bit");
    }

    // ---- D: a scale that is NOT exact in binary (7/3): both sides must scale by the very float the engine computes.
    {
        const int64_t in = 24, out = 12, rank = 3;
        const float fscale = (float)((double) 7 / (double) rank);
        const std::vector<float> a = fx::small_matrix(rank, in, 401);
        const std::vector<float> b = fx::small_matrix(out, rank, 402);
        std::vector<uint8_t> base_codes;
        std::vector<float> base_scales;
        fx::synth_projection(in, out, 35, base_codes, base_scales);

        const Merged prod = merge_once(in, out, rank, fscale, a, b, li::Perm::None, 0, nullptr, base_codes, base_scales, 16);
        diff_check("alpha 7 over rank 3", in, out, rank, (double) fscale, a, b, base_codes, base_scales, prod, nullptr,
                   nullptr);
    }

    // ---- E: a row whose delta is exactly zero and whose codes are already zero requantizes to nothing: scale 0,
    // codes 0 - the converter's rule for an all-zero row.
    {
        const int64_t in = 8, out = 3, rank = 1;
        std::vector<uint8_t> base_codes;
        std::vector<float> base_scales;
        fx::synth_projection(in, out, 99, base_codes, base_scales);
        std::memset(base_codes.data() + (size_t) in, 0, (size_t) in);   // row 1 starts all zero
        const std::vector<float> a((size_t) rank * (size_t) in, 3.0f);  // every element allocated: rows 0 and 2 read all of A
        const std::vector<float> b = {1.0f, 0.0f, -2.0f};               // only row 1 is zero; its delta cannot land

        const Merged prod = merge_once(in, out, rank, (float) 4.0, a, b, li::Perm::None, 0, nullptr, base_codes,
                                       base_scales, 16);
        bool zero_row = prod.second[(size_t) 1] == 0.0f;
        for (int64_t c = 0; c < in && zero_row; ++c)
            if (prod.first[(size_t) 1 * in + (size_t) c] != 0) zero_row = false;
        check(zero_row, "a zero row keeps a zero scale and zero codes");

        diff_check("zero-row case", in, out, rank, 4.0, a, b, base_codes, base_scales, prod, nullptr, nullptr);
    }

    // ---- F: the stored order at the model's own head counts. At k=2/v=4 the block map swaps pairs and is its own
    // inverse, so an implementation that inverted it would pass every case above; at 16 key heads / 48 value heads of
    // dim 128 - ModelGeometry's real GDN fields - it no longer is: production must match a reference given the forward
    // map and NOT one given the inverted map.
    {
        const int64_t RK = 16, RV = 48, RD = 128;
        const int64_t first = 2 * RK * RD;               // 4096: q and k channels ahead of the value rows
        const int64_t in = 16, out = first + RV * RD;    // 10240 stored rows
        const int64_t rank = 2;

        std::vector<uint8_t> base_codes;
        std::vector<float> base_scales;
        fx::synth_projection(in, out, 77, base_codes, base_scales);
        const std::vector<float> a = fx::small_matrix(rank, in, 501);
        const std::vector<float> b = fx::small_matrix(out, rank, 502);

        // model_sections.py gdn_index recomputed independently: h maps checkpoint blocks to stored positions' sources.
        const int64_t grp = RV / RK;
        auto h = [&](int64_t x) { return (x % RK) * grp + x / RK; };
        auto h_inv = [&](int64_t s) { return (s % grp) * RK + s / grp; };   // the functional inverse of h
        std::vector<int64_t> fwd((size_t) out), inv((size_t) out);
        for (int64_t j = 0; j < out; ++j) {
            if (j < first) { fwd[(size_t) j] = j; inv[(size_t) j] = j; continue; }
            const int64_t blk = (j - first) / RD, lane = (j - first) % RD;
            fwd[(size_t) j] = first + h(blk) * RD + lane;
            inv[(size_t) j] = first + h_inv(blk) * RD + lane;
        }
        for (const std::vector<int64_t>* m : {&fwd, &inv}) {   // both maps must be permutations of the region
            std::vector<int64_t> sorted(m->begin() + first, m->end());
            std::sort(sorted.begin(), sorted.end());
            std::vector<int64_t> want(out - first);
            std::iota(want.begin(), want.end(), first);
            check(sorted == want, "the map under test is a permutation of the stored region");
        }

        Merged prod{base_codes, base_scales};
        li::merge_rows(in, out, rank, 4.0f, a.data(), b.data(), li::Perm::Rows, first, RK, RV, RD, nullptr,
                       prod.first.data(), prod.second.data());

        auto run_ref = [&](const std::vector<int64_t>& row_src, std::vector<uint8_t>* rc, std::vector<float>* rs,
                           std::vector<double>* q) {
            *rc = base_codes;
            *rs = base_scales;
            q->assign((size_t) out * (size_t) in, 0.0);
            fx::ref_merge(in, out, rank, 4.0, a.data(), b.data(), &row_src, nullptr, *rc, *rs, q);
        };

        std::vector<uint8_t> fcodes;
        std::vector<float> fscales;
        std::vector<double> fq;
        run_ref(fwd, &fcodes, &fscales, &fq);
        const fx::DiffReport rf = fx::compare_merged(prod.first, prod.second, fcodes, fscales, in, &fq);
        check(rf.unexplained == 0 && rf.worst_delta <= 1,
              "production matches the forward map at real head counts (worst step " +
                  std::to_string(rf.worst_delta) + ")");

        std::vector<uint8_t> icodes;
        std::vector<float> iscales;
        std::vector<double> iq;
        run_ref(inv, &icodes, &iscales, &iq);
        const fx::DiffReport ri = fx::compare_merged(prod.first, prod.second, icodes, iscales, in, &iq);
        size_t map_diffs = 0;
        for (size_t i = 0; i < fcodes.size(); ++i)
            if (fcodes[i] != icodes[i]) ++map_diffs;
        check(map_diffs > 0 && ri.mismatches > rf.mismatches,
              "forward and inverted maps diverge here (" + std::to_string(map_diffs) +
                  " differing codes), so a reversed implementation would be caught");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}