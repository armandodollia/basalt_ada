// tests/core/expert_tier_reclaim_test.cpp - ExpertTierSpec::reclaim_copies: with experts in the file, RAM gives up the
// places of experts the main card also holds, a copy leaving the card goes back to RAM (behind a promotion, a shrink, a
// lend), every place the tier names holds the pack's bytes, and a failed copy leaves the expert to its other place.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

#if defined(BASALT_TEST_COPY_FAILURE)
// Refuses the next asynchronous copy in one direction, with nothing submitted and the CUDA context intact.
static std::atomic<int> refuse_kind = -1;
extern "C" cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    int want = (int) kind;
    if (refuse_kind.compare_exchange_strong(want, -1)) return cudaErrorUnknown;
    return __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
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

constexpr int kLayers = 3, kExperts = 72, kDim = 256, kPicks = 4, kQ8_0 = 8, kQ4K = 12, kQ6K = 14;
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

    uint64_t bytes(int l, int e) const {
        const auto& ly = layers[(size_t) l];
        return ly.has_per_expert() ? ly.expert_bytes[(size_t) e] : ly.blob_bytes;
    }
    const uint8_t* blob(int l, int e) const {
        const auto& ly = layers[(size_t) l];
        return data.data() + ly.offset + (ly.has_per_expert() ? ly.expert_offset[(size_t) e] : (uint64_t) e * ly.blob_bytes);
    }
};

// One size for every expert, or three sizes a layer.
Pack make_pack(bool mixed) {
    Pack p;
    p.path = std::string(BASALT_TEST_TMPDIR) + (mixed ? "/expert_tier_reclaim_mixed.bin" : "/expert_tier_reclaim.bin");
    Lcg rng{mixed ? 24680ull : 13579ull};
    const auto size_of = [](int type) { return kernels::native_expert_layout(type, type, kDim, kDim).bytes; };
    for (int l = 0; l < kLayers; ++l) {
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

struct Rig {
    const Pack& pack;
    std::unique_ptr<core::ExpertTier> tier;
    Lcg rng{97531};
    std::string err;

    // `homes`: the base slots are the main card's own experts, else copies like the slots beside them.
    bool open(bool reclaim, bool homes, float* h_rows) {
        core::ExpertTierSpec s;
        s.area = "basalt test";
        s.name = "test-reclaim";
        s.n_layers = kLayers;
        s.n_expert = kExperts;
        s.top_k = kPicks;
        s.n_embd = s.n_ff = kDim;
        s.layers = pack.layers;
        s.path = pack.path;
        s.fd = pack.fd;
        s.range = core::FileRange(pack.path, 0, pack.data.size());
        s.diag_tier_ram = kRam;
        s.diag_tier_vram = kCard;
        s.admit_uses = 2;
        s.claims_per_row = 8;
        s.victim_half_life = 64;
        s.lend_segment = 2ull << 20;
        s.reclaim_copies = reclaim;
        tier = std::make_unique<core::ExpertTier>(s);
        uint64_t free_b = 0, total_b = 0;
        if (!core::device_memory(-1, free_b, total_b, err)) return false;
        const uint64_t base_room = (uint64_t) kBase * kLayers * ((pack.largest + 255) / 256 * 256) + pack.largest;
        core::ExpertTier::Reserve res;
        res.copies = free_b - base_room;
        res.homes = homes ? res.copies : free_b;   // no room beside the prompt's: the card keeps copies only
        core::LoadPlan plan;
        core::Loader loader;
        return tier->open(res, h_rows, plan, err) && loader.run(plan, err) && tier->attach(err);
    }

    bool on_card(int l, int e) const { return tier->locate(l, e).dev != nullptr; }
    bool in_ram(int l, int e) const { return tier->pinned_blob(l, e) != nullptr; }
    int ram_count(int l) const {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) n += in_ram(l, e);
        return n;
    }

    // Every place the tier names for an expert holds the pack's bytes, and no two experts share one.
    bool bytes_right() const {
        std::vector<uint8_t> got((size_t) pack.largest);
        for (int l = 0; l < kLayers; ++l) {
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
        std::vector<uint8_t> got((size_t) pack.largest);
        for (int i = 0; i < n; ++i) {
            const size_t bytes = (size_t) pack.bytes(l, ids[i]);
            const uint8_t* at = lk.host[i];
            if (lk.dev[i]) {
                CHECK(cudaMemcpy(got.data(), lk.dev[i], bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                at = got.data();
            }
            CHECK(at && std::memcmp(at, pack.blob(l, ids[i]), bytes) == 0);
        }
        tier->promote(l, lk);
        tier->mark_gap(nullptr);
        tier->pump(l + 1 < kLayers ? l + 1 : 0, 1);
    }

    // Tokens whose experts come mostly from a window that moves over the layer's experts, so the card and RAM turn over.
    void run(int tokens) {
        for (int t = 0; t < tokens; ++t) {
            tier->begin_token(1);
            for (int l = 0; l < kLayers; ++l) {
                int32_t ids[kPicks];
                for (int n = 0; n < kPicks;) {
                    const uint32_t r = rng.next();
                    const int32_t e = (int32_t) ((r % 8 ? (uint32_t) (t / 8) + (r >> 8) % 40 : r >> 8) % kExperts);
                    if (std::find(ids, ids + n, e) == ids + n) ids[n++] = e;
                }
                look(l, ids, kPicks);
            }
        }
        tier->settle();
    }

    // An expert of layer `l` only the card and the file hold, made its most recently used; -1 when there is none.
    int touch_card_only(int l) {
        for (int32_t e = 0; e < kExperts; ++e) {
            if (!on_card(l, e) || in_ram(l, e)) continue;
            tier->begin_token(1);
            look(l, &e, 1);
            tier->settle();
            return e;
        }
        return -1;
    }
};

// The copies `give_up` takes off the card are in RAM when they were used after an expert there, and `take_back` returns them.
template <class GiveUp, class TakeBack> void check_backing(Rig& r, const char* what, GiveUp&& give_up, TakeBack&& take_back) {
    r.run(60);
    int touched[kLayers];
    std::vector<uint8_t> had((size_t) kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l) {
        touched[l] = r.touch_card_only(l);
        CHECK(touched[l] >= 0);
        for (int e = 0; e < kExperts; ++e) had[(size_t) l * kExperts + e] = r.on_card(l, e) && !r.in_ram(l, e);
    }
    const int64_t full = r.tier->slots();
    give_up();
    CHECK(r.tier->slots() < full);
    CHECK(r.bytes_right());
    int left = 0, backed = 0;
    for (int l = 0; l < kLayers; ++l) {
        CHECK(r.ram_count(l) == kRam);
        if (touched[l] >= 0) CHECK(r.on_card(l, touched[l]) || r.in_ram(l, touched[l]));
        for (int e = 0; e < kExperts; ++e)
            if (had[(size_t) l * kExperts + e] && !r.on_card(l, e)) {
                ++left;
                backed += r.in_ram(l, e);
            }
    }
    CHECK(backed > 0);
    take_back();
    CHECK(r.tier->slots() == full);
    for (int l = 0; l < kLayers; ++l)
        if (touched[l] >= 0) CHECK(r.on_card(l, touched[l]));
    CHECK(r.bytes_right());
    r.run(60);
    CHECK(r.bytes_right());
    std::printf("expert_tier_reclaim_test: %s: %d of %d copies only the card held went back to RAM\n", what, backed, left);
}

void check_tier(const Pack& pack, bool homes, float* h_rows) {
    int64_t apart[2] = {}, both[2] = {};   // [reclaim] card copies without and with a RAM place
    for (int reclaim = 0; reclaim < 2; ++reclaim) {
        Rig r{pack};
        const bool open = r.open(reclaim != 0, homes, h_rows);
        if (!open) std::fprintf(stderr, "open: %s\n", r.err.c_str());
        CHECK(open);
        if (!open) return;
        CHECK(r.tier->on_file() && r.tier->reads_open());
        CHECK((r.tier->main_card_homes() > 0) == homes);
        CHECK(r.tier->copy_count().card_only == 0);   // the card's copies start from RAM
        r.run(300);
        CHECK(r.bytes_right());
        for (int l = 0; l < kLayers; ++l) CHECK(r.ram_count(l) == kRam);
        apart[reclaim] = r.tier->copy_count().card_only;
        both[reclaim] = r.tier->copy_count().in_ram;
        if (!reclaim) continue;

        // a copy only the card holds is in RAM once a promotion takes its slot
        int went_back = 0;
        std::vector<uint8_t> only((size_t) kLayers * kExperts);
        for (int t = 0; t < 120; ++t) {
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) only[(size_t) l * kExperts + e] = r.on_card(l, e) && !r.in_ram(l, e);
            r.run(1);
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) went_back += only[(size_t) l * kExperts + e] && !r.on_card(l, e) && r.in_ram(l, e);
        }
        CHECK(went_back > 0);
        CHECK(r.bytes_right());

        check_backing(r, "shrink", [&] { r.tier->shrink(); }, [&] { r.tier->grow(); });
        if (!homes) {
            const auto back = [&] {
                CHECK(r.tier->reclaim(r.err, /*restore=*/true));
                r.tier->grow();
            };
            check_backing(r, "lend_all", [&] { r.tier->lend_all(); }, back);
            if (r.tier->partial_lend())
                check_backing(r, "lend", [&] {
                    uint64_t free_b = 0, total_b = 0;
                    CHECK(core::device_memory(-1, free_b, total_b, r.err));
                    const uint64_t slot = pack.largest, beside = (uint64_t) (kCard - kBase) * kLayers * slot;
                    CHECK(r.tier->lend(free_b - r.tier->free_floor() + beside + slot));
                    CHECK(r.tier->slots() > 0);
                }, back);
        }

#if defined(BASALT_TEST_COPY_FAILURE)
        // a refused copy out leaves the expert to the file, a refused copy in leaves it to RAM, and no place is lost
        for (const cudaMemcpyKind kind : {cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice}) {
            r.run(60);
            refuse_kind = (int) kind;
            for (int t = 0; t < 200 && refuse_kind >= 0; ++t) {
                r.run(1);
                CHECK(r.bytes_right());
            }
            CHECK(refuse_kind < 0);
            r.run(120);
            CHECK(r.bytes_right());
            for (int l = 0; l < kLayers; ++l) CHECK(r.ram_count(l) == kRam);
        }
        for (int l = 0; l < kLayers; ++l) CHECK(r.touch_card_only(l) >= 0);
        refuse_kind = (int) cudaMemcpyDeviceToHost;
        r.tier->shrink();
        CHECK(refuse_kind < 0);
        CHECK(r.bytes_right());
        r.tier->grow();
        r.run(120);
        CHECK(r.bytes_right());
        for (int l = 0; l < kLayers; ++l) CHECK(r.ram_count(l) == kRam);
#endif
    }
    CHECK(both[1] < both[0] && apart[1] > apart[0]);
    std::printf("expert_tier_reclaim_test: %s, %s: card copies also in RAM %lld -> %lld, without a RAM place %lld -> %lld\n",
                pack.layers[0].has_per_expert() ? "three sizes" : "one size", homes ? "homes" : "copies only",
                (long long) both[0], (long long) both[1], (long long) apart[0], (long long) apart[1]);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_reclaim_test: no GPU, skipped\n");
        return 77;
    }
    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 128 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    for (const bool mixed : {false, true}) {
        const Pack pack = make_pack(mixed);
        CHECK(pack.fd >= 0);
        if (pack.fd < 0) return 1;
        for (const bool homes : {false, true}) check_tier(pack, homes, h_rows);
        platform::close_fd(pack.fd);
    }
    cudaFreeHost(h_rows);
    std::printf("expert_tier_reclaim_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
