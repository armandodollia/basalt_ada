// tests/core/expert_tier_reclaim_fixture.hpp - a pack of random experts and an expert tier over it that runs decode's
// lookups, for the tests of ExpertTierSpec::reclaim_copies: what the tier names is compared with the pack's bytes.
#pragma once

#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/peer_experts.hpp"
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

constexpr int kExperts = 72, kPicks = 4, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;
constexpr int kRam = 30, kBase = 20, kCard = 26;   // per layer: RAM places, slots of the base arena, slots with those beside it

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

struct Pack {
    std::string path;
    int fd = -1;
    std::vector<uint8_t> data;
    std::vector<core::ExpertTierSpec::Layer> layers;
    uint64_t largest = 0;
    int n_embd = 256, n_ff = 256;

    int n_layers() const { return (int) layers.size(); }
    uint64_t bytes(int l, int e) const {
        const auto& ly = layers[(size_t) l];
        return ly.has_per_expert() ? ly.expert_bytes[(size_t) e] : ly.blob_bytes;
    }
    const uint8_t* blob(int l, int e) const {
        const auto& ly = layers[(size_t) l];
        return data.data() + ly.offset + (ly.has_per_expert() ? ly.expert_offset[(size_t) e] : (uint64_t) e * ly.blob_bytes);
    }
};

// One size for every expert, three sizes a layer, or one size whose promotions take several pieces.
enum class Sizes { One, Mixed, Pieces };
const char* name_of(Sizes s) { return s == Sizes::One ? "one size" : s == Sizes::Mixed ? "three sizes" : "several pieces"; }

Pack make_pack(Sizes sizes, const std::string& file) {
    const bool mixed = sizes == Sizes::Mixed;
    Pack p;
    p.path = std::string(BASALT_TEST_TMPDIR) + "/" + file;
    if (sizes == Sizes::Pieces) p.n_embd = 1024, p.n_ff = 768;
    Lcg rng{mixed ? 24680ull : 13579ull};
    const auto size_of = [&](int type) { return kernels::native_expert_layout(type, type, p.n_embd, p.n_ff).bytes; };
    for (int l = 0; l < (sizes == Sizes::Pieces ? 2 : 3); ++l) {
        core::ExpertTierSpec::Layer ly;
        ly.gu_type = ly.d_type = mixed ? kQ8_0 : kQ4K;
        ly.offset = p.data.size();
        ly.blob_bytes = size_of(ly.gu_type);
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int type = !mixed ? kQ4K : e % 8 == 0 ? kQ8_0 : e % 3 == 0 ? kQ6K : kQ4K;
            const uint64_t bytes = size_of(type);
            if (mixed) {
                ly.expert_gu_type.push_back(type);
                ly.expert_up_type.push_back(type);
                ly.expert_d_type.push_back(type);
                ly.expert_offset.push_back(rel);
                ly.expert_bytes.push_back(bytes);
            }
            rel += bytes;
        }
        p.data.resize(p.data.size() + (size_t) rel);
        p.largest = std::max(p.largest, ly.blob_bytes);
        p.layers.push_back(ly);
    }
    for (uint8_t& b : p.data) b = (uint8_t) rng.next();
    std::ofstream(p.path, std::ios::binary | std::ios::trunc).write((const char*) p.data.data(), (std::streamsize) p.data.size());
    p.fd = platform::open_fd_utf8(p.path);
    return p;
}

// The rows a lookup's experts are computed from, as the tier's user maps them; null without the memory.
float* alloc_rows(const Pack& p) {
    float* rows = nullptr;
    const size_t bytes = 128 * (size_t) p.n_embd * sizeof(float);
    return cudaHostAlloc((void**) &rows, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess ? rows : nullptr;
}

struct Rig {
    const Pack& pack;
    std::unique_ptr<core::ExpertTier> tier{};
    Lcg rng{97531};
    std::string err{};
    bool fetches = false;   ///< a lookup's misses go over the bus, as with every expert in RAM
    int fetched = 0;        ///< the last lookup's misses that did
    int failed_fetches = 0;

    struct Setup {
        bool reclaim = true;
        bool homes = false;   ///< the base slots are the main card's own experts, else copies like the slots beside them
        int ram = kRam;       ///< RAM places per layer
        int fetch_scratch = 0;
        int route_tail_skip = 0;
        int peer_homes = 0;   ///< > 0: a second card, with about this many homes per layer
        int peer_device = 0;  ///< the second card: 0, the GPU is also its own
        bool share = false;   ///< the second card also takes a prompt share
    };
    // The second card's reserve that leaves its slots `homes` experts of each layer.
    bool peer_reserve(const Setup& u, const core::ExpertTierSpec& s, float* h_rows, int& mib) {
        core::PeerExperts probe;
        if (!probe.open_plain(u.peer_device, pack.n_layers(), kExperts, pack.n_embd, pack.n_ff, h_rows, err)) return false;
        prefill::PeerShare share;
        if (u.share && !share.open(0, u.peer_device, core::ExpertTier::share_dims(s), err)) return false;
        const uint64_t want = (uint64_t) u.peer_homes * pack.n_layers() * ((pack.largest + 255) / 256 * 256);
        mib = (int) ((probe.room() - want) >> 20);
        return true;
    }
    bool open(const Setup& u, float* h_rows) {
        core::ExpertTierSpec s;
        s.area = "basalt test";
        s.name = "test-reclaim";
        s.n_layers = pack.n_layers();
        s.n_expert = kExperts;
        s.top_k = kPicks;
        s.n_embd = pack.n_embd;
        s.n_ff = pack.n_ff;
        s.layers = pack.layers;
        s.path = pack.path;
        s.fd = pack.fd;
        s.range = core::FileRange(pack.path, 0, pack.data.size());
        s.diag_tier_ram = u.ram;
        s.diag_tier_vram = kCard;
        s.admit_uses = 2;
        s.claims_per_row = 8;
        s.victim_half_life = 64;
        s.lend_segment = 2ull << 20;
        s.reclaim_copies = u.reclaim;
        s.fetch_scratch = u.fetch_scratch;
        s.route_tail_skip = u.route_tail_skip;
        s.pool_workers = 1;
        if (u.peer_homes > 0) {
            s.gpus.mode = program::GpuMode::Peer;
            s.gpus.cards.resize(2);
            s.gpus.cards[1].device = u.peer_device;
            if (u.share) s.share_max_tokens = 16, s.share_stride = (pack.largest + 255) / 256 * 256;
            if (!peer_reserve(u, s, h_rows, s.peer_reserve_mib)) return false;
        }
        tier = std::make_unique<core::ExpertTier>(s);
        uint64_t free_b = 0, total_b = 0;
        if (!core::device_memory(-1, free_b, total_b, err)) return false;
        const uint64_t base_room = (uint64_t) kBase * pack.n_layers() * ((pack.largest + 255) / 256 * 256) + pack.largest;
        core::ExpertTier::Reserve res;
        res.copies = free_b - base_room;
        res.homes = u.homes ? res.copies : free_b;   // no room beside the prompt's: the card keeps copies only
        core::LoadPlan plan;
        core::Loader loader;
        const bool ok = tier->open(res, h_rows, plan, err) && loader.run(plan, err) && tier->attach(err);
        if (!ok) std::fprintf(stderr, "FAIL open: %s\n", err.c_str()), ++g_fail;
        return ok;
    }

    bool on_card(int l, int e) const { return tier->locate(l, e).dev != nullptr; }
    // In a slot beside the base arena, which a shrink closes.
    bool beside(int l, int e) const {
        return tier->residency_table()[(size_t) l * kExperts + e] >= kBase * pack.n_layers();
    }
    bool in_ram(int l, int e) const { return tier->pinned_blob(l, e) != nullptr; }
    int ram_count(int l) const {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) n += in_ram(l, e);
        return n;
    }

    // Every place the tier names for an expert holds the pack's bytes, and no two experts share one.
    bool bytes_right() const {
        std::vector<uint8_t> got((size_t) pack.largest);
        for (int l = 0; l < pack.n_layers(); ++l) {
            std::vector<const uint8_t*> places;
            for (int e = 0; e < kExperts; ++e) {
                const size_t n = (size_t) pack.bytes(l, e);
                if (const uint8_t* dev = tier->locate(l, e).dev) {
                    places.push_back(dev);
                    if (cudaMemcpy(got.data(), dev, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                    if (std::memcmp(got.data(), pack.blob(l, e), n) != 0) return false;
                }
                if (const uint8_t* ram = tier->pinned_blob(l, e)) {
                    places.push_back(ram);
                    if (std::memcmp(ram, pack.blob(l, e), n) != 0) return false;
                }
            }
            std::sort(places.begin(), places.end());
            if (std::adjacent_find(places.begin(), places.end()) != places.end()) return false;
        }
        return true;
    }

    // One token's lookup of `ids` in layer `l`, as decode runs it: what it names has the pack's bytes before the promotions.
    void look(int l, const int32_t* ids, int n) {
        core::ExpertTier::Lookup lk;
        CHECK(tier->lookup(l, ids, n, lk, err));
        CHECK(tier->await_reads(err));
        // a lost fetch ends the request, at the latest where the host waits for the main stream behind it
        fetched = fetches ? tier->fetch(l, lk) : 0;
        if (fetched > 0 &&
            (!tier->await_fetch(nullptr, err) || cudaStreamSynchronize(nullptr) != cudaSuccess)) {
            (void) cudaGetLastError();
            ++failed_fetches;
            tier->release_fetch(nullptr);
            return;
        }
        std::vector<uint8_t> got((size_t) pack.largest);
        for (int i = 0; i < n; ++i) {
            const size_t bytes = (size_t) pack.bytes(l, ids[i]);
            const uint8_t* at = lk.host[i];
            if (const uint8_t* const slot = lk.dev[i] ? lk.dev[i] : lk.peer[i]) {
                CHECK(cudaMemcpy(got.data(), slot, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                at = got.data();
            }
            CHECK(at && std::memcmp(at, pack.blob(l, ids[i]), bytes) == 0);
        }
        tier->release_fetch(nullptr);
        tier->promote(l, lk);
        tier->mark_gap(nullptr);
        tier->pump(l + 1 < pack.n_layers() ? l + 1 : 0, 1);
    }

    // Tokens whose experts come mostly from a window that moves over the layer's experts, so the card and RAM turn over.
    void decode(int tokens) {
        for (int t = 0; t < tokens; ++t) {
            tier->begin_token(1);
            for (int l = 0; l < pack.n_layers(); ++l) {
                int32_t ids[kPicks];
                for (int n = 0; n < kPicks;) {
                    const uint32_t r = rng.next();
                    const int32_t e = (int32_t) ((r % 8 ? (uint32_t) (t / 8) + (r >> 8) % 40 : r >> 8) % kExperts);
                    if (std::find(ids, ids + n, e) == ids + n) ids[n++] = e;
                }
                look(l, ids, kPicks);
            }
        }
    }
    void run(int tokens) {
        decode(tokens);
        tier->settle();
    }

    // Layer `l`'s expert `e` is its most recently used.
    void touch(int l, int32_t e) {
        tier->begin_token(1);
        look(l, &e, 1);
        tier->settle();
    }
};

}  // namespace
