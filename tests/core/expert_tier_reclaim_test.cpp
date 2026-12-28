// tests/core/expert_tier_reclaim_test.cpp - ExpertTierSpec::reclaim_copies: with experts in the file, RAM gives up the
// places of experts the main card also holds, a copy leaving the card goes back to RAM (behind a promotion, a shrink, a
// lend) and returns from there, and every place the tier names holds the pack's bytes.
#include "expert_tier_reclaim_fixture.hpp"

namespace {

enum class Lend { Shrink, Part, All };

// Copies the RAM places of every layer to the card, as a prompt's stages do, on a stream the tier does not know.
struct PromptReads {
    const Rig& r;
    cudaStream_t stream = nullptr;
    uint8_t* dev = nullptr;
    std::vector<std::pair<int, int>> read;

    explicit PromptReads(const Rig& rig) : r(rig) {
        const size_t slot = (size_t) r.pack.largest;
        CHECK(cudaStreamCreate(&stream) == cudaSuccess);
        CHECK(cudaMalloc((void**) &dev, slot * kRam * (size_t) r.pack.n_layers()) == cudaSuccess);
        if (!dev) return;
        for (int l = 0; l < r.pack.n_layers(); ++l)
            for (int e = 0; e < kExperts; ++e)
                if (const uint8_t* at = r.tier->pinned_blob(l, e)) {
                    CHECK(cudaMemcpyAsync(dev + read.size() * slot, at, r.pack.bytes(l, e), cudaMemcpyHostToDevice, stream) == cudaSuccess);
                    read.emplace_back(l, e);
                }
    }
    bool right() const {
        std::vector<uint8_t> got((size_t) r.pack.largest);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        for (size_t i = 0; i < read.size(); ++i) {
            const auto [l, e] = read[i];
            const size_t n = (size_t) r.pack.bytes(l, e);
            if (cudaMemcpy(got.data(), dev + i * (size_t) r.pack.largest, n, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            if (std::memcmp(got.data(), r.pack.blob(l, e), n) != 0) return false;
        }
        return !read.empty();
    }
    ~PromptReads() {
        cudaFree(dev);
        cudaStreamDestroy(stream);
    }
};

// An expert of layer `l` that both the card, beside the base arena or in it, and RAM hold, used last; -1 when none is.
int promote_to(Rig& r, int l, bool beside) {
    for (int e = 0; e < kExperts; ++e) {
        if (r.on_card(l, e) || !r.in_ram(l, e)) continue;
        for (int use = 0; use < 4 && !r.on_card(l, e); ++use) r.touch(l, e);
        if (r.on_card(l, e) && r.in_ram(l, e) && r.beside(l, e) == beside) return e;
    }
    return -1;
}

// The most recently used copies a loan takes off the card are in RAM, though only the card held them, and come back.
void check_backing(Rig& r, const char* what, Lend how) {
    const Pack& pack = r.pack;
    const int layers = pack.n_layers();
    const bool homes = r.tier->main_card_homes() > 0;   // they fill the base arena, and RAM holds none of them
    r.run(60);
    std::vector<uint8_t> only((size_t) layers * kExperts);   // held by the card and the file alone
    std::vector<int> touched;                                // of each layer, one of those in a slot the loan takes
    std::vector<int> leaves, stays;                          // and one RAM has too in such a slot, and in one a shrink keeps
    for (int l = 0; l < layers; ++l) {
        leaves.push_back(promote_to(r, l, /*beside=*/true));
        stays.push_back(homes ? -1 : promote_to(r, l, /*beside=*/false));
        CHECK(leaves.back() >= 0 && (homes || stays.back() >= 0));
        if (leaves.back() < 0 || (!homes && stays.back() < 0)) return;
        int pick = -1;
        for (int e = 0; e < kExperts && pick < 0; ++e)
            if (r.on_card(l, e) && !r.in_ram(l, e) && (how != Lend::Shrink || r.beside(l, e))) pick = e;
        CHECK(pick >= 0);
        if (pick >= 0) r.touch(l, pick);
        touched.push_back(pick);
    }
    for (int l = 0; l < layers; ++l)
        for (int e = 0; e < kExperts; ++e) only[(size_t) l * kExperts + e] = r.on_card(l, e) && !r.in_ram(l, e);
    const int64_t full = r.tier->slots();
    auto reads = std::make_unique<PromptReads>(r);
    if (how == Lend::Shrink) {
        r.tier->shrink();
    } else if (how == Lend::All) {
        r.tier->lend_all();
    } else {
        uint64_t free_b = 0, total_b = 0;
        CHECK(core::device_memory(-1, free_b, total_b, r.err));
        const uint64_t slot = pack.largest, beside = (uint64_t) (kCard - kBase) * layers * slot;
        CHECK(r.tier->lend(free_b - r.tier->free_floor() + beside + slot));
        CHECK(r.tier->slots() > 0);
    }
    CHECK(reads->right());
    reads.reset();
    CHECK(r.tier->slots() < full);
    CHECK(r.bytes_right());
    int left = 0, gave_place = 0;
    std::vector<std::pair<int, int>> backed;
    for (int l = 0; l < layers; ++l) {
        CHECK(r.ram_count(l) == kRam);
        const int t = touched[(size_t) l];
        if (t >= 0 && how != Lend::Part) CHECK(!r.on_card(l, t));
        if (t >= 0) CHECK(r.on_card(l, t) || r.in_ram(l, t));
        // the copies that stay give their RAM places up, not those that leave
        const int gone = leaves[(size_t) l], kept = stays[(size_t) l];
        CHECK(r.on_card(l, gone) || r.in_ram(l, gone));
        if (how == Lend::Shrink && !homes) {
            CHECK(r.on_card(l, kept));
            gave_place += !r.in_ram(l, kept);
        }
        for (int e = 0; e < kExperts; ++e) {
            if (!only[(size_t) l * kExperts + e] || r.on_card(l, e)) continue;
            ++left;
            if (r.in_ram(l, e)) backed.emplace_back(l, e);
        }
    }
    CHECK(!backed.empty());
    if (how == Lend::Shrink && !homes) CHECK(gave_place > 0);
    if (how != Lend::Shrink) CHECK(r.tier->reclaim(r.err, /*restore=*/true));
    r.tier->grow();
    CHECK(r.tier->slots() == full);
    int back = 0;
    for (const auto& [l, e] : backed) back += r.on_card(l, e);
    CHECK(back > 0);
    for (int l = 0; l < layers; ++l)
        if (touched[(size_t) l] >= 0) CHECK(r.on_card(l, touched[(size_t) l]));
    CHECK(r.bytes_right());
    r.run(60);
    CHECK(r.bytes_right());
    std::printf("expert_tier_reclaim_test: %s: of %d copies only the card held %d went to RAM and %d came back\n", what, left,
                (int) backed.size(), back);
}

void check_tier(const Pack& pack, Sizes sizes, bool homes, float* h_rows) {
    int64_t apart[2] = {}, both[2] = {};   // [reclaim] card copies without and with a RAM place
    const int layers = pack.n_layers();
    for (int reclaim = 0; reclaim < 2; ++reclaim) {
        Rig r{pack};
        if (!r.open({.reclaim = reclaim != 0, .homes = homes}, h_rows)) return;
        CHECK(r.tier->on_file() && r.tier->reads_open());
        CHECK((r.tier->main_card_homes() > 0) == homes);
        CHECK(r.tier->copy_count().card_only == 0);   // the card's copies start from RAM
        r.run(300);
        CHECK(r.bytes_right());
        for (int l = 0; l < layers; ++l) CHECK(r.ram_count(l) == kRam);
        apart[reclaim] = r.tier->copy_count().card_only;
        both[reclaim] = r.tier->copy_count().in_ram;
        if (!reclaim) continue;

        // a copy only the card holds is in RAM once a promotion takes its slot
        int went_back = 0;
        std::vector<uint8_t> only((size_t) layers * kExperts);
        for (int t = 0; t < 120; ++t) {
            for (int l = 0; l < layers; ++l)
                for (int e = 0; e < kExperts; ++e) only[(size_t) l * kExperts + e] = r.on_card(l, e) && !r.in_ram(l, e);
            r.run(1);
            for (int l = 0; l < layers; ++l)
                for (int e = 0; e < kExperts; ++e) went_back += only[(size_t) l * kExperts + e] && !r.on_card(l, e) && r.in_ram(l, e);
        }
        CHECK(went_back > 0);
        CHECK(r.bytes_right());

        check_backing(r, "shrink", Lend::Shrink);
        if (homes) continue;   // they stay on the card
        check_backing(r, "lend_all", Lend::All);
        if (r.tier->partial_lend()) check_backing(r, "lend", Lend::Part);
    }
    CHECK(both[1] < both[0] && apart[1] > apart[0]);
    std::printf("expert_tier_reclaim_test: %s, %s: card copies also in RAM %lld -> %lld, without a RAM place %lld -> %lld\n",
                name_of(sizes), homes ? "homes" : "copies only", (long long) both[0], (long long) both[1], (long long) apart[0],
                (long long) apart[1]);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_reclaim_test: no GPU, skipped\n");
        return 77;
    }
    for (const Sizes sizes : {Sizes::One, Sizes::Mixed}) {
        const Pack pack = make_pack(sizes, sizes == Sizes::Mixed ? "expert_tier_reclaim_mixed.bin" : "expert_tier_reclaim.bin");
        CHECK(pack.fd >= 0);
        if (pack.fd < 0) return 1;
        float* h_rows = alloc_rows(pack);
        CHECK(h_rows != nullptr);
        for (const bool homes : {false, true}) check_tier(pack, sizes, homes, h_rows);
        cudaFreeHost(h_rows);
        platform::close_fd(pack.fd);
    }
    std::printf("expert_tier_reclaim_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
