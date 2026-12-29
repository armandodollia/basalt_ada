// tests/core/expert_tier_reclaim_test.cpp - RAM duplicate reclamation (ExpertTierSpec::reclaim_copies) on real CUDA:
// uniform spilling copies-only tiers and mixed-size v8 ram_classes tiers with VRAM homes + ext_ copies, verifying
// size-class-safe reclamation, copy-back behind promotions, save/restore across shrink()/lend()/lend_all(), byte-exact
// payloads on every expert, and the reclaim_copies=false guard.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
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

void verify_all_bytes(const core::ExpertTier& tier, const std::vector<core::ExpertTierSpec::Layer>& layers,
                      const std::vector<uint8_t>& data, uint64_t max_blob) {
    std::vector<uint8_t> buf((size_t) max_blob);
    for (int l = 0; l < (int) layers.size(); ++l) {
        const auto& ly = layers[(size_t) l];
        for (int e = 0; e < kExperts; ++e) {
            const uint64_t sz = ly.has_per_expert() ? ly.expert_bytes[(size_t) e] : ly.blob_bytes;
            const uint64_t off = ly.offset + (ly.has_per_expert() ? ly.expert_offset[(size_t) e] : (uint64_t) e * ly.blob_bytes);
            const uint8_t* want = data.data() + off;
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (src.dev) {
                CHECK(cudaMemcpy(buf.data(), src.dev, (size_t) sz, cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(buf.data(), want, (size_t) sz) == 0);
            } else if (src.pinned) {
                CHECK(std::memcmp(src.pinned, want, (size_t) sz) == 0);
            }
        }
    }
}

void verify_lookup_bytes(int layer, const core::ExpertTier::Lookup& lk, const core::ExpertTierSpec::Layer& ly,
                         const std::vector<uint8_t>& data, std::vector<uint8_t>& buf) {
    for (int i = 0; i < lk.k; ++i) {
        const int e = lk.experts[i];
        const uint64_t sz = ly.has_per_expert() ? ly.expert_bytes[(size_t) e] : ly.blob_bytes;
        const uint64_t off = ly.offset + (ly.has_per_expert() ? ly.expert_offset[(size_t) e] : (uint64_t) e * ly.blob_bytes);
        const uint8_t* want = data.data() + off;
        if (lk.dev[i]) {
            CHECK(cudaMemcpy(buf.data(), lk.dev[i], (size_t) sz, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(buf.data(), want, (size_t) sz) == 0);
        } else {
            CHECK(lk.host[i] != nullptr);
            if (lk.host[i]) CHECK(std::memcmp(lk.host[i], want, (size_t) sz) == 0);
        }
    }
    (void) layer;
}

void run_step(core::ExpertTier& tier, int layer, const int32_t* ids, int k, const core::ExpertTierSpec::Layer& ly,
              const std::vector<uint8_t>& data, std::vector<uint8_t>& buf) {
    std::string err;
    core::ExpertTier::Lookup lk{};
    CHECK(tier.lookup(layer, ids, k, lk, err));
    if (!err.empty()) std::fprintf(stderr, "lookup err: %s\n", err.c_str());
    CHECK(tier.await_reads(err));
    verify_lookup_bytes(layer, lk, ly, data, buf);
    tier.promote(layer, lk);
    tier.pump(layer, 64);
}

// Case 1: Uniform spilling copies-only tier (homes_.main == 0): compares reclaim_copies=true vs false,
// tests promotion copy-back (demoted_copies) and lend_all()/reclaim() save+restore (saved_copies).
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

    auto make_spec = [&](bool reclaim) {
        core::ExpertTierSpec s;
        s.area = "basalt test";
        s.name = reclaim ? "reclaim-uniform-on" : "reclaim-uniform-off";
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
        return s;
    };

    uint64_t free_b = 0, total_b = 0;
    std::string why;
    CHECK(core::device_memory(-1, free_b, total_b, why));

    // Guard check: reclaim_copies=false never reclaims or demotes.
    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec(false));
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        res.homes = free_b;   // force copies-only (homes_.main == 0) with 6 VRAM copy slots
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

    // Active check: reclaim_copies=true reclaims card-held RAM places, copies back on promotion eviction, and saves on lend_all.
    {
        auto tier = std::make_unique<core::ExpertTier>(make_spec(true));
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        res.homes = free_b;   // force copies-only (homes_.main == 0) with 6 VRAM copy slots
        std::string err;
        CHECK(tier->open(res, h_rows, plan, err));
        core::Loader loader;
        CHECK(loader.run(plan, err) && tier->attach(err));
        CHECK(tier->main_card_homes() == 0);
        CHECK(tier->slots() == (int64_t) kLayers * 6);
        std::vector<uint8_t> buf((size_t) blob);

        // Warm RAM-only experts 6..11 slightly, then read 6 SSD experts 12..17.
        // All 6 SSD reads should reclaim RAM places from VRAM copies 0..5 without evicting 6..11.
        const int32_t ram_only[4] = {6, 7, 8, 9};
        tier->begin_token(1);
        run_step(*tier, 0, ram_only, 4, layers[0], data, buf);
        tier->settle();

        const int32_t ssd1[4] = {12, 13, 14, 15};
        tier->begin_token(1);
        run_step(*tier, 0, ssd1, 4, layers[0], data, buf);
        tier->settle();
        CHECK(tier->reclaimed_places() >= 4);

        const int32_t ssd2[4] = {16, 17, 18, 19};
        tier->begin_token(1);
        run_step(*tier, 0, ssd2, 4, layers[0], data, buf);
        tier->settle();
        CHECK(tier->reclaimed_places() >= 6);
        verify_all_bytes(*tier, layers, data, blob);

        // Now force promotions of RAM experts over card-only VRAM copies so copy-back (demoted_copies) fires.
        for (int round = 0; round < 6; ++round) {
            const int32_t hot[4] = {12 + (round % 2) * 4, 13 + (round % 2) * 4, 14 + (round % 2) * 4, 15 + (round % 2) * 4};
            tier->begin_token(1);
            run_step(*tier, 0, hot, 4, layers[0], data, buf);
            tier->settle();
        }
        CHECK(tier->demoted_copies() > 0);
        verify_all_bytes(*tier, layers, data, blob);

        // Reclaim again so VRAM holds card-only copies, then lend_all() + reclaim(restore=true) to exercise save_copies().
        const int32_t ssd3[4] = {20, 21, 22, 23};
        tier->begin_token(1);
        run_step(*tier, 0, ssd3, 4, layers[0], data, buf);
        tier->settle();
        const int64_t saved_before = tier->saved_copies();
        tier->lend_all();
        CHECK(tier->saved_copies() > saved_before);
        verify_all_bytes(*tier, layers, data, blob);
        CHECK(tier->reclaim(err, /*restore=*/true));
        tier->settle();
        verify_all_bytes(*tier, layers, data, blob);
    }

    platform::close_fd(fd);
    std::remove(path.c_str());
}

// Case 2: Mixed-size v8 spilling tier with ram_classes, homes_.main > 0, and ext_ copy slots
// (mirrors DeepSeek-V4.1-Flash auto placement on v0.12.0).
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

    // Reserve enough VRAM during open() so base homes take ~4 slots/layer (< 4 MiB kVmmHeadroom) and attach() grows ext_ copy slots up to 12.
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    CHECK(core::device_memory(-1, free_b, total_b, why));
    const uint64_t a_xl = (l_xl.bytes + 255) / 256 * 256;
    const uint64_t one_each = (uint64_t) kLayers * a_xl;
    const uint64_t base_budget = 4ull * one_each + one_each / 2;
    core::ExpertTier::Reserve res;
    res.homes = free_b > base_budget ? free_b - base_budget : 0;

    core::ExpertTierSpec s;
    s.area = "basalt test";
    s.name = "reclaim-v8-homes-ext";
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

    auto tier = std::make_unique<core::ExpertTier>(s);
    core::LoadPlan plan;
    std::string err;
    CHECK(tier->open(res, h_rows, plan, err));
    core::Loader loader;
    CHECK(loader.run(plan, err) && tier->attach(err));
    CHECK(tier->spill().experts > 0);
    CHECK(tier->main_card_homes() > 0 && tier->main_card_homes() < 12);
    CHECK(tier->slots() == (int64_t) kLayers * 12);   // base homes + ext_ copies both open

    std::vector<uint8_t> buf((size_t) l_xl.bytes);
    verify_all_bytes(*tier, layers, data, l_xl.bytes);

    // Run a mixed routing stream across all 3 sizes (SM/MD/XL) to trigger ram_classes reclamation, ext_ copy-back,
    // home swaps, and shrink()/grow() save+restore.
    Lcg r2{24680};
    for (int step = 0; step < 120; ++step) {
        tier->begin_token(1);
        for (int l = 0; l < kLayers; ++l) {
            int32_t ids[4];
            for (int i = 0; i < 4; ++i) {
                // Mix hot ext_ copies, RAM experts, and SSD experts of all 3 sizes.
                const int pool = (step % 3 == 0) ? kExperts : 24;
                ids[i] = (int32_t) (r2.next() % (uint32_t) pool);
            }
            run_step(*tier, l, ids, 4, layers[(size_t) l], data, buf);
        }
        if (step == 50 || step == 100) {
            tier->settle();
            verify_all_bytes(*tier, layers, data, l_xl.bytes);
            tier->shrink();
            verify_all_bytes(*tier, layers, data, l_xl.bytes);
            CHECK(tier->grow());
            tier->settle();
            verify_all_bytes(*tier, layers, data, l_xl.bytes);
        }
    }
    tier->settle();
    verify_all_bytes(*tier, layers, data, l_xl.bytes);
    CHECK(tier->reclaimed_places() > 0);
    CHECK(tier->demoted_copies() > 0);
    CHECK(tier->saved_copies() > 0);

    platform::close_fd(fd);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;
    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    if (h_rows) {
        test_uniform_copies_only(h_rows);
        test_v8_homes_and_ext_reclaim(h_rows);
        cudaFreeHost(h_rows);
    }
    if (g_fail) return 1;
    std::printf("expert_tier_reclaim_test: ok\n");
    return 0;
}
