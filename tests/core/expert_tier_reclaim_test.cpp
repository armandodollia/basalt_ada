// tests/core/expert_tier_reclaim_test.cpp - RAM duplicate reclamation (ExpertTierSpec::reclaim_copies) on real CUDA:
// uniform spilling copies-only tiers and mixed-size v8 ram_classes tiers with VRAM homes + ext_ copies, verifying
// size-class-safe reclamation, copy-back behind promotions (including card-duplicate preference and hotter-RAM guard),
// save/restore across shrink()/lend_bytes()/lend_all(), independent GPU+RAM byte-exactness and RAM place conservation,
// reclaim_copies=false and visit_reads=true guards, and CUDA save/sync failure rollback.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

#if defined(BASALT_TEST_RECLAIM_FAILURE)
static thread_local int g_fail_d2h = 0;
static thread_local bool g_fail_sync_after_d2h = false;
static thread_local bool g_saw_d2h = false;
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                              cudaStream_t stream) {
    if (kind == cudaMemcpyDeviceToHost) {
        if (g_fail_d2h > 0 && --g_fail_d2h == 0) return cudaErrorInvalidValue;
        g_saw_d2h = true;
    }
    return __real_cudaMemcpyAsync(dst, src, count, kind, stream);
}
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (g_fail_sync_after_d2h && g_saw_d2h) {
        g_fail_sync_after_d2h = false;
        g_saw_d2h = false;
        return cudaErrorUnknown;
    }
    return __real_cudaStreamSynchronize(stream);
}
#endif

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 4, kExperts = 32, kDim = 256, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

// Count every physical RAM place owned by each layer (occupied + idle) right after attach() as the conservation baseline.
std::vector<size_t> ram_place_totals(const core::ExpertTier& tier, int n_layers) {
    const std::vector<int32_t> rtab = tier.ram_table();
    std::vector<size_t> totals((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        size_t n = tier.ram_idle_places(l).size();
        for (int e = 0; e < kExperts; ++e)
            if (rtab[(size_t) l * kExperts + (size_t) e] >= 0) ++n;
        totals[(size_t) l] = n;
    }
    return totals;
}

// Verify every GPU copy and every RAM copy independently (including dual-resident experts) plus exact [0..N-1]
// bijection conservation across occupied (`ram_table()`) and idle (`ram_idle_places()`) RAM places per layer.
void verify_all_bytes(const core::ExpertTier& tier, const std::vector<core::ExpertTierSpec::Layer>& layers,
                      const std::vector<uint8_t>& data, uint64_t max_blob,
                      const std::vector<size_t>& expected_places) {
    std::vector<uint8_t> buf((size_t) max_blob);
    const std::vector<int32_t> rtab = tier.ram_table();
    for (int l = 0; l < (int) layers.size(); ++l) {
        const auto& ly = layers[(size_t) l];
        std::vector<int32_t> places = tier.ram_idle_places(l);
        for (int e = 0; e < kExperts; ++e) {
            const uint64_t sz = ly.has_per_expert() ? ly.expert_bytes[(size_t) e] : ly.blob_bytes;
            const uint64_t off =
                ly.offset + (ly.has_per_expert() ? ly.expert_offset[(size_t) e] : (uint64_t) e * ly.blob_bytes);
            const uint8_t* want = data.data() + off;
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (src.dev) {
                CHECK(cudaMemcpy(buf.data(), src.dev, (size_t) sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(buf.data(), want, (size_t) sz) == 0);
            }
            const int32_t rp = rtab[(size_t) l * kExperts + (size_t) e];
            if (rp >= 0) {
                places.push_back(rp);
                const uint8_t* ram = tier.ram_blob(l, e);
                CHECK(ram != nullptr);
                if (ram) CHECK(std::memcmp(ram, want, (size_t) sz) == 0);
            }
        }
        std::sort(places.begin(), places.end());
        CHECK(places.size() == expected_places[(size_t) l]);
        for (size_t i = 0; i < places.size(); ++i) CHECK(places[i] == (int32_t) i);
    }
}

void verify_lookup_bytes(const core::ExpertTier::Lookup& lk, const core::ExpertTierSpec::Layer& ly,
                         const std::vector<uint8_t>& data, std::vector<uint8_t>& buf) {
    for (int i = 0; i < lk.k; ++i) {
        const int e = lk.experts[i];
        const uint64_t sz = ly.has_per_expert() ? ly.expert_bytes[(size_t) e] : ly.blob_bytes;
        const uint64_t off =
            ly.offset + (ly.has_per_expert() ? ly.expert_offset[(size_t) e] : (uint64_t) e * ly.blob_bytes);
        const uint8_t* want = data.data() + off;
        if (lk.dev[i]) {
            CHECK(cudaMemcpy(buf.data(), lk.dev[i], (size_t) sz, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(buf.data(), want, (size_t) sz) == 0);
        } else {
            CHECK(lk.host[i] != nullptr);
            if (lk.host[i]) CHECK(std::memcmp(lk.host[i], want, (size_t) sz) == 0);
        }
    }
}

void run_step(core::ExpertTier& tier, int layer, const int32_t* ids, int k, const core::ExpertTierSpec::Layer& ly,
              const std::vector<uint8_t>& data, std::vector<uint8_t>& buf, bool do_promote = true) {
    std::string err;
    core::ExpertTier::Lookup lk{};
    CHECK(tier.lookup(layer, ids, k, lk, err));
    if (!err.empty()) std::fprintf(stderr, "lookup err: %s\n", err.c_str());
    CHECK(tier.await_reads(err));
    verify_lookup_bytes(lk, ly, data, buf);
    if (do_promote) {
        tier.promote(layer, lk);
        tier.pump(layer, 64);
    }
}

// Case 1: Uniform spilling copies-only tier (homes_.main == 0): guards (reclaim_copies=false, visit_reads=true),
// duplicate-first reclamation preserving RAM-only experts, promotion copy-back + hotter-RAM skip, partial lend
// (keep_hottest), and lend_all()/reclaim().
void test_uniform_copies_only(float* h_rows) {
    const kernels::NativeExpertLayout lay = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    const uint64_t blob = lay.bytes;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_reclaim_uniform.bin";
    std::vector<uint8_t> data((size_t) kLayers * kExperts * (size_t) blob);
    Lcg rng{12345};
    for (uint8_t& b : data) b = (uint8_t) rng.next();
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return;

    std::vector<core::ExpertTierSpec::Layer> layers(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        layers[(size_t) l].gu_type = kQ8_0;
        layers[(size_t) l].d_type = kQ8_0;
        layers[(size_t) l].offset = (uint64_t) l * kExperts * blob;
        layers[(size_t) l].blob_bytes = blob;
    }

    auto make_spec = [&](bool reclaim, bool visits = false) {
        core::ExpertTierSpec s;
        s.area = "basalt test";
        s.name = visits ? "reclaim-uniform-visits" : (reclaim ? "reclaim-uniform-on" : "reclaim-uniform-off");
        s.n_layers = kLayers;
        s.n_expert = kExperts;
        s.top_k = 4;
        s.n_embd = kDim;
        s.n_ff = kDim;
        s.layers = layers;
        s.path = path;
        s.fd = fd;
        s.range = core::FileRange(path, 0, data.size());
        s.diag_tier_vram = 6;
        s.diag_tier_ram = 12;   // 6 VRAM copies (from 0..5), 12 RAM (0..11), 20 SSD (12..31)
        s.admit_uses = 1;
        s.victim_half_life = 64;
        s.reclaim_copies = reclaim;
        s.visit_reads = visits;
        if (core::vmm::supported()) s.lend_segment = core::vmm::granularity();
        return s;
    };

    uint64_t free_b = 0, total_b = 0;
    std::string why;
    CHECK(core::device_memory(-1, free_b, total_b, why));

    // Guard 1: reclaim_copies=false never reclaims or demotes.
    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec(false));
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        res.homes = free_b;
        std::string err;
        CHECK(tier->open(res, h_rows, plan, err));
        core::Loader loader;
        CHECK(loader.run(plan, err) && tier->attach(err));
        CHECK(tier->main_card_homes() == 0);
        CHECK(tier->slots() == (int64_t) kLayers * 6);
        std::vector<uint8_t> buf((size_t) blob);
        const int32_t misses[4] = {12, 13, 14, 15};
        tier->begin_token(1);
        run_step(*tier, 0, misses, 4, layers[0], data, buf);
        tier->settle();
        CHECK(tier->reclaimed_places() == 0);
        CHECK(tier->demoted_copies() == 0);
        CHECK(tier->saved_copies() == 0);
    }

    // Guard 2: visit_reads=true disables reclaim_copies to preserve concurrent visit thread safety.
    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec(true, /*visits=*/true));
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        res.homes = free_b;
        std::string err;
        CHECK(tier->open(res, h_rows, plan, err));
        core::Loader loader;
        CHECK(loader.run(plan, err) && tier->attach(err));
        const int32_t misses[4] = {12, 13, 14, 15};
        bool reading[4] = {}, landed[4] = {};
        CHECK(tier->visit(0, misses, 4, reading, err));
        while (tier->next_landed(reading, landed, 4, err) > 0) {}
        tier->settle();
        CHECK(tier->reclaimed_places() == 0);
        CHECK(tier->demoted_copies() == 0);
        CHECK(tier->saved_copies() == 0);
    }

    // Active uniform copies-only tier: reclaim, demote, hotter-RAM skip, partial lend (keep_hottest), and lend_all.
    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec(true));
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        res.homes = free_b;
        std::string err;
        CHECK(tier->open(res, h_rows, plan, err));
        core::Loader loader;
        CHECK(loader.run(plan, err) && tier->attach(err));
        CHECK(tier->main_card_homes() == 0);
        CHECK(tier->slots() == (int64_t) kLayers * 6);
        const std::vector<size_t> ram_totals = ram_place_totals(*tier, kLayers);
        for (size_t n : ram_totals) CHECK(n >= 12);
        std::vector<uint8_t> buf((size_t) blob);

        // Touch RAM-only experts 6..9 without promoting them, then read 6 SSD experts 12..17.
        // All 6 reads should reclaim RAM places from VRAM copies 0..5, keeping 6..11 in RAM.
        const int32_t ram_only[4] = {6, 7, 8, 9};
        tier->begin_token(1);
        run_step(*tier, 0, ram_only, 4, layers[0], data, buf, /*do_promote=*/false);
        tier->settle();

        const int32_t ssd1[4] = {12, 13, 14, 15};
        tier->begin_token(1);
        run_step(*tier, 0, ssd1, 4, layers[0], data, buf, /*do_promote=*/false);
        tier->settle();
        CHECK(tier->reclaimed_places() == 4);

        const int32_t ssd2[2] = {16, 17};
        tier->begin_token(1);
        run_step(*tier, 0, ssd2, 2, layers[0], data, buf, /*do_promote=*/false);
        tier->settle();
        CHECK(tier->reclaimed_places() == 6);
        for (int e = 6; e <= 11; ++e) CHECK(tier->ram_blob(0, e) != nullptr);
        verify_all_bytes(*tier, layers, data, blob, ram_totals);

        // Hotter-RAM skip check: every RAM expert (6..17) is now hotter than cold card-only copies 0..5 (stamp 0).
        // First promotion uses the 1 spare in free_places_ (demotes 1), then once all RAM-only experts are warmed
        // above cold copies 0..5 and no duplicate card copy exists, promoting a RAM expert over a cold card-only copy
        // must skip copy-back rather than evict a strictly hotter RAM expert.
        const int32_t warm_a[4] = {6, 7, 8, 9}, warm_b[4] = {10, 11, 12, 13}, warm_c[4] = {14, 15, 16, 17};
        for (int r = 0; r < 4; ++r) {
            for (const int32_t* g : {warm_a, warm_b, warm_c}) {
                tier->begin_token(1);
                run_step(*tier, 0, g, 4, layers[0], data, buf, /*do_promote=*/false);
            }
        }
        // Promote 12..15 in one batch over cold card-only 0..5: the first takes the 1 spare in free_places_ (+1 demoted);
        // the remaining three have no free/vacant place and no non-busy card duplicate, and every RAM-only expert
        // (6..11, 16..17) is strictly hotter than 1..3 (stamp 0), so take_copy_place must skip copy-back.
        const int64_t demoted_before = tier->demoted_copies();
        tier->begin_token(1);
        run_step(*tier, 0, ssd1, 4, layers[0], data, buf, /*do_promote=*/true);
        tier->settle();
        CHECK(tier->demoted_copies() == demoted_before + 1);
        for (int e = 6; e <= 11; ++e) CHECK(tier->ram_blob(0, e) != nullptr);
        CHECK(tier->ram_blob(0, 16) != nullptr && tier->ram_blob(0, 17) != nullptr);
        verify_all_bytes(*tier, layers, data, blob, ram_totals);

        // Card-duplicate preference in take_copy_place: 12..15 now hold landed VRAM copies with duplicate RAM places,
        // while 4..5 are card-only and free_places_ is empty. Promoting 16 over card-only 4/5 must reclaim a staying
        // card duplicate (reclaimed_places +1, demoted_copies +1) rather than evicting any RAM-only expert (6..11, 17).
        const int64_t rec_before_dup = tier->reclaimed_places();
        const int64_t dem_before_dup = tier->demoted_copies();
        const int32_t promo16[1] = {16};
        tier->begin_token(1);
        run_step(*tier, 0, promo16, 1, layers[0], data, buf, /*do_promote=*/true);
        tier->settle();
        CHECK(tier->reclaimed_places() == rec_before_dup + 1);
        CHECK(tier->demoted_copies() == dem_before_dup + 1);
        for (int e = 6; e <= 11; ++e) CHECK(tier->ram_blob(0, e) != nullptr);
        CHECK(tier->ram_blob(0, 17) != nullptr);
        verify_all_bytes(*tier, layers, data, blob, ram_totals);

        // Partial lend (keep_hottest): create card-only copies on all layers, then lend one VMM granule so
        // 0 < kept < live on the base arena and keep_hottest() saves cold card-only copies before move_slot().
        for (int l = 0; l < kLayers; ++l) {
            const int32_t m1[4] = {18, 19, 20, 21}, m2[4] = {22, 23, 24, 25};
            tier->begin_token(1);
            run_step(*tier, l, m1, 4, layers[(size_t) l], data, buf, /*do_promote=*/true);
            tier->settle();
            tier->begin_token(1);
            run_step(*tier, l, m2, 4, layers[(size_t) l], data, buf, /*do_promote=*/false);
            tier->settle();
        }
        if (tier->partial_lend()) {
            const int64_t slots_before = tier->slots();
            const int64_t saved_before = tier->saved_copies();
            CHECK(tier->lend_bytes(core::vmm::granularity()));
            CHECK(tier->slots() > 0 && tier->slots() < slots_before);
            CHECK(tier->saved_copies() > saved_before);
            verify_all_bytes(*tier, layers, data, blob, ram_totals);
            CHECK(tier->reclaim(err, /*restore=*/true));
            CHECK(tier->slots() == slots_before);
            verify_all_bytes(*tier, layers, data, blob, ram_totals);
        }

        // Full lend_all() + reclaim(restore=true): ensure fresh card-only copies exist, then save all on lend_all.
        for (int l = 0; l < kLayers; ++l) {
            const int32_t m3[4] = {26, 27, 28, 29};
            tier->begin_token(1);
            run_step(*tier, l, m3, 4, layers[(size_t) l], data, buf, /*do_promote=*/false);
            tier->settle();
        }
        const int64_t saved_before_all = tier->saved_copies();
        tier->lend_all();
        CHECK(tier->slots() == 0);
        CHECK(tier->saved_copies() > saved_before_all);
        verify_all_bytes(*tier, layers, data, blob, ram_totals);
        CHECK(tier->reclaim(err, /*restore=*/true));
        tier->settle();
        verify_all_bytes(*tier, layers, data, blob, ram_totals);
    }

#if defined(BASALT_TEST_RECLAIM_FAILURE)
    // Fault 1: save_copies() D2H cudaMemcpyAsync failure during lend_all() must latch tier_failed_,
    // leave slots intact (no destructive cache close), make reclaim(restore=false) return false, and keep RAM intact.
    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec(true));
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        res.homes = free_b;
        std::string err;
        CHECK(tier->open(res, h_rows, plan, err));
        core::Loader loader;
        CHECK(loader.run(plan, err) && tier->attach(err));
        const std::vector<size_t> ram_totals = ram_place_totals(*tier, kLayers);
        std::vector<uint8_t> buf((size_t) blob);
        const int32_t m1[4] = {12, 13, 14, 15}, m2[4] = {16, 17, 18, 19};
        tier->begin_token(1);
        run_step(*tier, 0, m1, 4, layers[0], data, buf, /*do_promote=*/true);
        tier->settle();
        tier->begin_token(1);
        run_step(*tier, 0, m2, 4, layers[0], data, buf, /*do_promote=*/false);
        tier->settle();
        const int64_t slots_before = tier->slots();
        g_fail_d2h = 1;
        tier->lend_all();
        CHECK(g_fail_d2h == 0);   // prove the D2H submission fault fired
        g_fail_d2h = 0;
        CHECK(tier->slots() == slots_before);
        err.clear();
        CHECK(!tier->reclaim(err, /*restore=*/false) && !err.empty());
        core::ExpertTier::Lookup lk{};
        err.clear();
        CHECK(!tier->lookup(0, m1, 4, lk, err));
        verify_all_bytes(*tier, layers, data, blob, ram_totals);
    }
#endif

    platform::close_fd(fd);
    std::remove(path.c_str());
}

// Case 2: Mixed-size v8 spilling tier with ram_classes, homes_.main > 0, and VMM-segmented ext_ copy slots
// (mirrors DeepSeek-V4.1-Flash auto placement on v0.12.0), covering keep_hottest_ext() partial lend, shrink()/grow(),
// and land_saves() sync failure rollback.
void test_v8_homes_and_ext_reclaim(float* h_rows) {
    const kernels::NativeExpertLayout l_xl = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    const kernels::NativeExpertLayout l_md = kernels::native_expert_layout(kQ6K, kQ6K, kDim, kDim);
    const kernels::NativeExpertLayout l_sm = kernels::native_expert_layout(kQ4K, kQ4K, kDim, kDim);
    CHECK(l_xl.bytes > l_md.bytes && l_md.bytes > l_sm.bytes);

    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_reclaim_v8.bin";
    std::vector<uint8_t> data;
    std::vector<core::ExpertTierSpec::Layer> layers(kLayers);
    Lcg rng{98765};
    for (int l = 0; l < kLayers; ++l) {
        auto& ly = layers[(size_t) l];
        ly.gu_type = kQ8_0;
        ly.d_type = kQ8_0;
        ly.offset = data.size();
        ly.blob_bytes = l_xl.bytes;
        ly.expert_gu_type.resize(kExperts);
        ly.expert_up_type.resize(kExperts);
        ly.expert_d_type.resize(kExperts);
        ly.expert_offset.resize(kExperts);
        ly.expert_bytes.resize(kExperts);
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int k = e % 4;
            const int ty = k == 0 ? kQ8_0 : (k == 1 ? kQ6K : kQ4K);
            const uint64_t sz = k == 0 ? l_xl.bytes : (k == 1 ? l_md.bytes : l_sm.bytes);
            ly.expert_gu_type[(size_t) e] = ty;
            ly.expert_up_type[(size_t) e] = ty;
            ly.expert_d_type[(size_t) e] = ty;
            ly.expert_offset[(size_t) e] = rel;
            ly.expert_bytes[(size_t) e] = sz;
            const size_t base = data.size();
            data.resize(base + (size_t) sz);
            for (size_t i = 0; i < (size_t) sz; ++i) data[base + i] = (uint8_t) rng.next();
            rel += sz;
        }
    }
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return;

    // Reserve enough VRAM during open() so base homes take ~4 slots/layer (< 4 MiB kVmmHeadroom) and attach() grows
    // VMM-segmented ext_ copy slots up to 12 total per layer (~4.8 MiB -> 3 x 2 MiB granules).
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    CHECK(core::device_memory(-1, free_b, total_b, why));
    const uint64_t a_xl = (l_xl.bytes + 255) / 256 * 256;
    const uint64_t one_each = (uint64_t) kLayers * a_xl;
    const uint64_t base_budget = 4ull * one_each + one_each / 2;

    auto make_spec = [&](const char* name) {
        core::ExpertTierSpec s;
        s.area = "basalt test";
        s.name = name;
        s.n_layers = kLayers;
        s.n_expert = kExperts;
        s.top_k = 4;
        s.n_embd = kDim;
        s.n_ff = kDim;
        s.layers = layers;
        s.path = path;
        s.fd = fd;
        s.range = core::FileRange(path, 0, data.size());
        s.diag_tier_vram = 12;
        s.diag_tier_ram = 14;
        s.keep_homes = true;
        s.admit_uses = 1;
        s.victim_half_life = 64;
        s.reclaim_copies = true;
        if (core::vmm::supported()) s.lend_segment = core::vmm::granularity();
        return s;
    };

    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec("reclaim-v8-homes-ext"));
        core::ExpertTier::Reserve res;
        res.homes = free_b > base_budget ? free_b - base_budget : 0;
        core::LoadPlan plan;
        std::string err;
        CHECK(tier->open(res, h_rows, plan, err));
        core::Loader loader;
        CHECK(loader.run(plan, err) && tier->attach(err));
        CHECK(tier->spill().experts > 0);
        CHECK(tier->main_card_homes() > 0 && tier->main_card_homes() < 12);
        CHECK(tier->slots() == (int64_t) kLayers * 12);

        const std::vector<size_t> ram_totals = ram_place_totals(*tier, kLayers);
        for (size_t n : ram_totals) CHECK(n >= 14);
        std::vector<uint8_t> buf((size_t) l_xl.bytes);
        verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);

        Lcg r2{24680};
        for (int step = 0; step < 120; ++step) {
            tier->begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                int32_t ids[4];
                for (int i = 0; i < 4; ++i) {
                    const int pool = (step % 3 == 0) ? kExperts : 24;
                    ids[i] = (int32_t) (r2.next() % (uint32_t) pool);
                }
                run_step(*tier, l, ids, 4, layers[(size_t) l], data, buf);
            }
            if (step == 40 && tier->partial_lend()) {
                // Partial ext_ lend (keep_hottest_ext): keep a strict non-empty prefix of ext_ and save cold copies.
                tier->settle();
                verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
                const int64_t ext_before = tier->ext_live_slots();
                const int64_t saved_before = tier->saved_copies();
                CHECK(tier->lend_bytes(core::vmm::granularity()));
                CHECK(tier->ext_live_slots() > 0 && tier->ext_live_slots() < ext_before);
                CHECK(tier->saved_copies() > saved_before);
                verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
                CHECK(tier->reclaim(err, /*restore=*/true));
                CHECK(tier->ext_live_slots() == ext_before);
                verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
            }
            if (step == 80) {
                tier->settle();
                verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
                tier->shrink();
                verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
                CHECK(tier->grow());
                tier->settle();
                verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
            }
        }
        tier->settle();
        verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
        CHECK(tier->reclaimed_places() > 0);
        CHECK(tier->demoted_copies() > 0);
        CHECK(tier->saved_copies() > 0);
    }

#if defined(BASALT_TEST_RECLAIM_FAILURE)
    // Fault 2: land_saves() cudaStreamSynchronize failure during shrink() must not publish failed saves,
    // must not destructively close ext_, and must latch tier_failed_.
    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec("reclaim-v8-sync-fault"));
        core::ExpertTier::Reserve res;
        res.homes = free_b > base_budget ? free_b - base_budget : 0;
        core::LoadPlan plan;
        std::string err;
        CHECK(tier->open(res, h_rows, plan, err));
        core::Loader loader;
        CHECK(loader.run(plan, err) && tier->attach(err));
        const std::vector<size_t> ram_totals = ram_place_totals(*tier, kLayers);
        std::vector<uint8_t> buf((size_t) l_xl.bytes);
        Lcg r3{13579};
        for (int step = 0; step < 30; ++step) {
            tier->begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                int32_t ids[4];
                for (int i = 0; i < 4; ++i) ids[i] = (int32_t) (r3.next() % (uint32_t) kExperts);
                run_step(*tier, l, ids, 4, layers[(size_t) l], data, buf);
            }
        }
        tier->settle();
        const int64_t slots_before = tier->slots();
        const int64_t saved_before = tier->saved_copies();
        g_saw_d2h = false;
        g_fail_sync_after_d2h = true;
        tier->shrink();
        CHECK(!g_fail_sync_after_d2h);   // prove the land_saves sync fault fired
        g_fail_sync_after_d2h = false;
        CHECK(tier->saved_copies() == saved_before);
        CHECK(tier->slots() == slots_before);
        core::ExpertTier::Lookup lk{};
        const int32_t probe[4] = {0, 1, 2, 3};
        CHECK(!tier->lookup(0, probe, 4, lk, err));
        verify_all_bytes(*tier, layers, data, l_xl.bytes, ram_totals);
    }
#endif

    platform::close_fd(fd);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;
    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) ==
          cudaSuccess);
    if (h_rows) {
        test_uniform_copies_only(h_rows);
        test_v8_homes_and_ext_reclaim(h_rows);
        cudaFreeHost(h_rows);
    }
    if (g_fail) return 1;
    std::printf("expert_tier_reclaim_test: ok\n");
    return 0;
}
