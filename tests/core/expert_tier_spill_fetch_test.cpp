// tests/core/expert_tier_spill_fetch_test.cpp - RAM-to-GPU fetches beside the file reads of a spilled tier
// (ExpertTierSpec::spill_fetch_min): two tiers of one synthetic pack follow the same routing stream, one fetching and one
// not. The placement stays the same, the fetched blobs are the pack's bytes, no expert a read is filling is fetched, and
// the rows are the CPU's: bit for bit where the CPU still runs them, within the activation's rounding on the card. What a
// prompt or a cache took comes back slots first: the fetch scratch opens only in what they leave.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

// layer 0 has experts of two sizes (size-classed RAM places), layer 1 one size (a swap spare, so homes move too)
constexpr int kLayers = 2, kExperts = 48, kDim = 256, kQ8_0 = 8, kQ6K = 14;
constexpr int kPicks = 6, kMaxRows = 4, kLeast = 3;
constexpr uint64_t kMiB = 1ull << 20;

/// One tier's size: the slots a layer has on the card, `beside` of them outside the base arena, and its RAM places.
struct Shape {
    const char* name;
    int vram, beside, ram;
    bool homes;     ///< the base slots are homes, else copies, which a fetch could claim
    bool reclaim = false;   ///< reclaim RAM places of VRAM copies while fetching beside file reads
};

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

int type_of(int layer, int e) { return layer == 0 && e % 3 != 0 ? kQ6K : kQ8_0; }

// Random codes under a small fp16 scale, so the experts' rows are finite: Q8_0 has its scale before 32 codes, Q6_K after
// 16 group scales and 192 code bytes.
void fill_blob(uint8_t* p, uint64_t bytes, int type, Lcg& rng) {
    for (uint64_t i = 0; i < bytes; ++i) p[i] = (uint8_t) rng.next();
    const uint64_t block = type == kQ8_0 ? 34 : 210, at = type == kQ8_0 ? 0 : 208;
    const uint16_t scale = type == kQ8_0 ? 0x1000 : 0x0400;   // 2^-11, 2^-14
    for (uint64_t b = 0; b + block <= bytes; b += block) std::memcpy(p + b + at, &scale, 2);
}

/// The distinct experts of a window with their entries in row order, as a model's window hands them to the tier.
struct Window {
    int rows = 0, n = 0;
    int32_t ids[kMaxRows * kPicks];
    int start[kMaxRows * kPicks + 1], tok[kMaxRows * kPicks], row[kMaxRows * kPicks];
    int rows_of(int i) const { return start[i + 1] - start[i]; }
};

Window window_of(const std::vector<std::vector<int32_t>>& picks) {
    Window w;
    w.rows = (int) picks.size();
    int entry = 0;
    for (const auto& first : picks)
        for (const int32_t e : first) {
            if (std::find(w.ids, w.ids + w.n, e) != w.ids + w.n) continue;
            w.start[w.n] = entry;
            w.ids[w.n++] = e;
            for (int t = 0; t < w.rows; ++t)
                for (size_t k = 0; k < picks[(size_t) t].size(); ++k)
                    if (picks[(size_t) t][k] == e) {
                        w.tok[entry] = t;
                        w.row[entry++] = t * kPicks + (int) k;
                    }
        }
    w.start[w.n] = entry;
    return w;
}

// skewed picks whose hot set moves, so experts are read, promoted and replaced
Window draw(Lcg& rng, int rows, int at) {
    std::vector<std::vector<int32_t>> picks((size_t) rows);
    for (auto& p : picks)
        while (p.size() < kPicks) {
            const uint32_t a = rng.next() % kExperts, b = rng.next() % kExperts, c = rng.next() % kExperts;
            const auto e = (int32_t) ((std::min(a, std::min(b, c)) + (uint32_t) (at / 60) * 7) % kExperts);
            if (std::find(p.begin(), p.end(), e) == p.end()) p.push_back(e);
        }
    return window_of(picks);
}

struct Tier {
    std::unique_ptr<core::ExpertTier> tier;
    std::vector<float> rows = std::vector<float>((size_t) kMaxRows * kPicks * kDim);
    core::ExpertTier::Lookup lk;
    core::ExpertTier* operator->() const { return tier.get(); }
};

struct Pack {
    std::string path;
    int fd = -1;
    std::vector<uint8_t> data;
    std::vector<core::ExpertTierSpec::Layer> layers;
    const uint8_t* blob(int layer, int e) const { return data.data() + layers[(size_t) layer].offset + rel(layer, e); }
    uint64_t rel(int layer, int e) const {
        const auto& l = layers[(size_t) layer];
        return l.has_per_expert() ? l.expert_offset[(size_t) e] : (uint64_t) e * l.blob_bytes;
    }
    uint64_t bytes(int layer, int e) const {
        const auto& l = layers[(size_t) layer];
        return l.has_per_expert() ? l.expert_bytes[(size_t) e] : l.blob_bytes;
    }
};

bool write_pack(Pack& p) {
    Lcg rng{20261};
    const uint64_t most = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim).bytes;
    for (int l = 0; l < kLayers; ++l) {
        core::ExpertTierSpec::Layer ly;
        ly.gu_type = ly.d_type = kQ8_0;
        ly.offset = p.data.size();
        ly.blob_bytes = most;
        uint64_t rel = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int type = type_of(l, e);
            const uint64_t bytes = kernels::native_expert_layout(type, type, kDim, kDim).bytes;
            if (l == 0) {
                ly.expert_gu_type.push_back(type);
                ly.expert_up_type.push_back(type);
                ly.expert_d_type.push_back(type);
                ly.expert_offset.push_back(rel);
                ly.expert_bytes.push_back(bytes);
            }
            p.data.resize((size_t) (ly.offset + rel + bytes));
            fill_blob(p.data.data() + ly.offset + rel, bytes, type, rng);
            rel += bytes;
        }
        p.layers.push_back(ly);
    }
    p.path = std::string(BASALT_TEST_TMPDIR) + "/expert_tier_spill_fetch.bin";
    std::ofstream(p.path, std::ios::binary | std::ios::trunc).write((const char*) p.data.data(), (std::streamsize) p.data.size());
    p.fd = platform::open_fd_utf8(p.path);
    return p.fd >= 0;
}

uint64_t free_bytes() {
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    CHECK(core::device_memory(-1, free_b, total_b, why));
    return free_b;
}

bool open_tier(Tier& t, const Pack& p, int least, const Shape& shape, float* h_rows) {
    core::ExpertTier::Reserve reserve;
    reserve.beside_homes = reserve.modules = 0;   // the VRAM floor alone decides what comes back
    if (!shape.homes) reserve.homes = 1ull << 40;   // more than a card has
    constexpr int bank = kMaxRows * kPicks;
    if (shape.beside) {   // room for the base slots plus half of one more in every layer
        uint64_t one_each = 0, largest = 0;
        for (const auto& l : p.layers) {
            const uint64_t bytes = (l.blob_bytes + 255) / 256 * 256;
            one_each += bytes;
            largest = std::max(largest, bytes);
        }
        // Match the guard held by open() while measuring free VRAM, including the driver's page rounding.
        void* guard = nullptr;
        if constexpr (platform::kBoundHostRegistration) {
            if (cudaMalloc(&guard, bank * largest) != cudaSuccess) return false;
        }
        reserve.copies = free_bytes() - (uint64_t) (shape.vram - shape.beside) * one_each - one_each / 2;
        if (guard && cudaFree(guard) != cudaSuccess) return false;
    }
    core::ExpertTierSpec s;
    s.area = "basalt test";
    s.name = least ? "spill-fetch" : "spill-cpu";
    s.n_layers = kLayers;
    s.n_expert = kExperts;
    s.top_k = kPicks;
    s.n_embd = s.n_ff = kDim;
    s.layers = p.layers;
    s.path = p.path;
    s.fd = p.fd;
    s.range = core::FileRange(p.path, 0, p.data.size());
    s.diag_tier_vram = shape.vram;
    s.diag_tier_ram = shape.ram;
    s.pool_workers = 2;
    s.admit_margin = 2;
    s.victim_half_life = 64;
    s.reclaim_copies = shape.reclaim;
    s.fetch_scratch = bank;   // a bank holds every miss of a window
    s.spill_fetch_min = least;
    t.tier = std::make_unique<core::ExpertTier>(s);
    core::LoadPlan plan;
    core::Loader loader;
    std::string err;
    const bool ok = t->open(reserve, h_rows, plan, err) && loader.run(plan, err) && t->attach(err);
    if (!ok) std::fprintf(stderr, "%s: %s\n", s.name.c_str(), err.c_str());
    return ok;
}

/// What the card needs to run a fetched expert.
struct Card {
    cudaStream_t stream = nullptr;
    void *act = nullptr, *scratch = nullptr, *plan = nullptr;
    uint8_t* ref_blob = nullptr;   ///< permanent-VRAM reference copy for bitwise GPU parity
    float* rows = nullptr;
};

struct Counts {
    int64_t fetched = 0, beside_reads = 0, all_on_bus = 0;
};

// Expert i of the window on the card, from the blob the fetch brought: its rows into `out`, one row after another.
void run_on_card(const Card& c, int type, const uint8_t* blob, const float* x, const Window& w, int i, std::vector<float>& out) {
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(type, type, kDim, kDim);
    kernels::cpu::NativeFmt f;
    std::string err;
    CHECK(kernels::cpu::native_fmt(type, type, kDim, kDim, f, err));
    struct Plan {
        unsigned long long ptr[1];
        int32_t start[2], groups[2], dst[kMaxRows], tok[kMaxRows];
    } p{};
    const int n = w.rows_of(i);
    p.ptr[0] = (unsigned long long) blob;
    p.start[1] = n;
    p.groups[0] = 1;
    for (int j = 0; j < n; ++j) {
        p.dst[j] = j;
        p.tok[j] = w.tok[w.start[i] + j];
    }
    // both uploads on the kernels' stream: a copy off it is not ordered with them
    CHECK(cudaMemcpyAsync(c.rows, x, (size_t) w.rows * kDim * sizeof(float), cudaMemcpyHostToDevice, c.stream) == cudaSuccess);
    kernels::native_expert_act_rows(f, c.rows, w.rows, c.act, c.stream);
    CHECK(cudaMemcpyAsync(c.plan, &p, sizeof(p), cudaMemcpyHostToDevice, c.stream) == cudaSuccess);
    const Plan* d = static_cast<const Plan*>(c.plan);
    kernels::native_expert_grouped(L, d->ptr, d->start, d->groups, d->dst, d->tok, 1, n, c.act, c.scratch, c.rows, c.stream);
    CHECK(cudaStreamSynchronize(c.stream) == cudaSuccess);
    out.resize((size_t) n * kDim);
    CHECK(cudaMemcpy(out.data(), c.rows, out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
}

// The window's CPU share, then the experts being read, as a model's decode runs them.
void run_cpu(Tier& t, int layer, const float* x, const Window& w) {
    std::string err;
    std::fill(t.rows.begin(), t.rows.end(), 0.f);
    t->start_cpu_rows(layer, x, t.lk, w.start, w.tok, w.row, t.rows.data());
    t->finish_cpu();
    CHECK(t->run_reading_cpu(layer, x, t.lk, w.start, w.tok, w.row, t.rows.data(), err));
}

void check_fetched(const Pack& p, Tier& t, int layer, const Window& w, int n_fetched, bool scratch_open) {
    int on_cpu = 0, resident = 0, fetched = 0, fewest = kMaxRows + 1, most_left = 0;
    std::vector<uint8_t> back;
    for (int i = 0; i < w.n; ++i) {
        const auto& lk = t.lk;
        if (lk.reading[i]) CHECK(!lk.fetched[i] && !lk.dev[i] && lk.host[i]);
        const core::ExpertTier::Source at = t->locate(layer, w.ids[i]);
        if (at.dev || lk.reading[i]) continue;   // locate reads the permanent slots: a fetch leaves none
        ++on_cpu;
        if (!at.pinned) continue;   // no place was free for its read: only the CPU runs it, from the mapped file
        ++resident;
        if (!lk.fetched[i]) {
            most_left = std::max(most_left, w.rows_of(i));
            continue;
        }
        ++fetched;
        fewest = std::min(fewest, w.rows_of(i));
        CHECK(lk.dev[i] && !lk.host[i]);
        const uint64_t bytes = p.bytes(layer, w.ids[i]);
        back.assign((size_t) bytes, 0);
        CHECK(cudaMemcpy(back.data(), lk.dev[i], bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(std::memcmp(back.data(), p.blob(layer, w.ids[i]), bytes) == 0);
    }
    CHECK(fetched == n_fetched);
    CHECK((n_fetched > 0) == (scratch_open && resident > 0 && on_cpu >= kLeast));
    if (fetched) CHECK(fewest >= most_left);   // the experts of the most rows cross the bus
}

void check_rows(const Pack& pack, Tier& a, Tier& b, int layer, const float* x, const Window& w, const Card& card, double& worst) {
    std::vector<float> gpu, ref_gpu;
    for (int i = 0; i < w.n; ++i) {
        CHECK((b.lk.dev[i] != nullptr) == (a.lk.dev[i] != nullptr && !a.lk.fetched[i]));
        CHECK(a.lk.reading[i] == b.lk.reading[i]);
        if (b.lk.dev[i]) continue;
        if (a.lk.fetched[i]) {
            const int type = type_of(layer, w.ids[i]);
            run_on_card(card, type, a.lk.dev[i], x, w, i, gpu);
            CHECK(cudaMemcpyAsync(card.ref_blob, pack.blob(layer, w.ids[i]), (size_t) pack.bytes(layer, w.ids[i]),
                                  cudaMemcpyHostToDevice, card.stream) == cudaSuccess);
            run_on_card(card, type, card.ref_blob, x, w, i, ref_gpu);
            CHECK(gpu.size() == ref_gpu.size() && std::memcmp(gpu.data(), ref_gpu.data(), gpu.size() * sizeof(float)) == 0);
        }
        for (int j = 0; j < w.rows_of(i); ++j) {
            const size_t row = (size_t) w.row[w.start[i] + j] * kDim;
            const float *cpu = b.rows.data() + row, *got = a.lk.fetched[i] ? gpu.data() + (size_t) j * kDim : a.rows.data() + row;
            if (!a.lk.fetched[i]) {
                CHECK(std::memcmp(got, cpu, kDim * sizeof(float)) == 0);
                continue;
            }
            double diff = 0, sum = 0;
            for (int d = 0; d < kDim; ++d) {
                diff += std::fabs((double) got[d] - cpu[d]);
                sum += std::fabs((double) cpu[d]);
            }
            CHECK(sum > 0 && std::isfinite(sum) && std::isfinite(diff));
            worst = std::max(worst, diff / sum);
        }
    }
}

/// How a round takes the card from the tiers and gives it back.
struct Loan {
    bool all;       ///< lend_all, else shrink
    bool reclaim;   ///< reclaim before grow
    bool base_tight;   ///< the reserve leaves room for the base slots alone, else for every slot and not the scratch
};

// One routing stream through both tiers, a fetching and b not.
void compare(const Pack& pack, const Shape& shape, const Card& card, float* h_rows) {
    Counts seen;
    double worst = 0;
    Tier a, b;
    const bool open = open_tier(a, pack, kLeast, shape, h_rows) && open_tier(b, pack, 0, shape, h_rows);
    CHECK(open);
    if (!open) return;
    CHECK(a->reads_open() && b->reads_open());
    const int64_t planned = a->slots();
    CHECK(planned == kLayers * shape.vram && b->slots() == planned);

    Lcg rng{4711};
    std::vector<float> x((size_t) kMaxRows * kDim);
    std::string err;
    const std::vector<int32_t> placed = a->residency_table();
    const auto run_window = [&](int at, bool scratch_open) {
        const int rows = 1 + at % kMaxRows;
        a->begin_token(rows);
        b->begin_token(rows);
        for (int l = 0; l < kLayers; ++l) {
            const Window w = draw(rng, rows, at);
            for (float& v : x) v = (float) (rng.next() % 2001) / 1000.f - 1.f;
            for (Tier* t : {&a, &b}) {
                t->tier->pump(l, 0);
                CHECK(t->tier->lookup(l, w.ids, w.n, t->lk, err));
            }
            const int n = a->fetch_rows(l, a.lk, w.start);
            CHECK(b->fetch_rows(l, b.lk, w.start) == 0);
            if (n) {
                CHECK(a->await_fetch(card.stream, err));
                CHECK(cudaStreamSynchronize(card.stream) == cudaSuccess);
            }
            check_fetched(pack, a, l, w, n, scratch_open);
            run_cpu(a, l, x.data(), w);
            run_cpu(b, l, x.data(), w);
            check_rows(pack, a, b, l, x.data(), w, card, worst);
            if (n) a->release_fetch(card.stream);
            const bool reading = std::any_of(a.lk.reading, a.lk.reading + w.n, [](bool r) { return r; });
            bool on_cpu = false;
            for (int i = 0; i < w.n; ++i) on_cpu = on_cpu || (!a.lk.dev[i] && !a.lk.reading[i]);
            seen.fetched += n;
            seen.beside_reads += n > 0 && reading;
            seen.all_on_bus += n > 0 && !on_cpu;
            for (Tier* t : {&a, &b}) {
                t->tier->promote(l, t->lk);
                t->tier->mark_gap(card.stream);
                t->tier->pump(-1, 2 + rows);
            }
        }
        CHECK(a->residency_table() == b->residency_table() && a->ram_table() == b->ram_table());
    };
    int at = 0;
    for (; at < 400 && !g_fail; ++at) run_window(at, /*scratch_open=*/true);
    CHECK(seen.fetched > 0 && seen.beside_reads > 0 && seen.all_on_bus > 0);
    CHECK(a->residency_table() != placed);   // the stream promoted experts, so equal tables say something
    if (shape.reclaim) CHECK(a->copy_count().card_only > 0);

    // A prompt or a cache takes the card, and the scratch goes with the slots. With room for the slots alone they all come
    // back, whoever held it meanwhile, and take the same experts as b's; the scratch follows once it has room too.
    uint64_t beside_bytes = 0;
    constexpr Loan kLoans[] = {{false, false, false}, {false, true, false}, {true, true, false}, {true, true, true}};
    for (const Loan& loan : kLoans) {
        if (g_fail) break;
        for (Tier* t : {&a, &b}) loan.all ? t->tier->lend_all() : t->tier->shrink();
        CHECK(a->slots() == (shape.homes ? planned : loan.all ? 0 : planned - kLayers * shape.beside));
        for (int i = 0; i < 8 && !g_fail; ++i) run_window(at++, /*scratch_open=*/false);
        if (loan.reclaim) CHECK(b->reclaim(err));
        b->grow();
        CHECK(b->slots() == planned);

        const uint64_t wanted = a->closed_wanted(0), closed = a->closed_slot_bytes();
        CHECK((closed > 0) == (a->slots() < planned));
        if (!loan.all) beside_bytes = closed;
        // the scratch keeps 64 MiB free, and slots of several sizes are sized with 4 MiB to spare
        const uint64_t room = loan.base_tight ? closed - beside_bytes + 6 * kMiB : closed + 62 * kMiB;
        const auto tight = (int64_t) ((free_bytes() - room) / kMiB);
        CHECK(a->grow_finish());   // as after a grow whose slots did not fit: the scratch has their room
        CHECK(a->closed_slot_bytes() == closed);
        CHECK(closed == 0 || a->closed_wanted(0) < wanted);
        if (loan.all && !shape.homes) CHECK(closed > 0 && a->closed_wanted(0) == 0);
        const bool reclaim = loan.reclaim && a->closed_slot_bytes() > 0;
        a->set_free_floor(tight);
        if (reclaim) CHECK(a->reclaim(err));
        a->grow_start();
        CHECK(a->grow_finish());
        CHECK(a->slots() == planned && a->closed_wanted(0) == 0);
        // with no slot closed nothing gave the scratch's room back, so it stands
        for (int i = 0; i < 40 && !g_fail; ++i) run_window(at++, /*scratch_open=*/closed == 0);
        a->set_free_floor(-1);
        a->grow();   // no slot is closed: the scratch alone opens
        for (int i = 0; i < 40 && !g_fail; ++i) run_window(at++, /*scratch_open=*/true);
    }

    // A lookup that reads into the places a fetch is still copying from, before anything waited for the copies.
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int32_t> held, filed;
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source s = a->locate(l, e);
            if (s.pinned && held.size() < kPicks) held.push_back(e);
            else if (!s.dev && !s.pinned) filed.push_back(e);
        }
        CHECK(held.size() == kPicks && !filed.empty());
        if (g_fail) break;
        filed.resize(std::min(filed.size(), (size_t) shape.ram));
        a->settle();
        a->begin_token(1);
        const Window w = window_of({held});
        CHECK(a->lookup(l, w.ids, w.n, a.lk, err));
        const int n = a->fetch_rows(l, a.lk, w.start);
        CHECK(n > 0);
        const auto first = std::make_unique<core::ExpertTier::Lookup>(a.lk);
        CHECK(a->lookup(l, filed.data(), (int) filed.size(), a.lk, err) && a->await_reads(err));
        CHECK(a->await_fetch(card.stream, err) && cudaStreamSynchronize(card.stream) == cudaSuccess);
        for (int i = 0; i < w.n; ++i) {
            if (!first->fetched[i]) continue;
            std::vector<uint8_t> back((size_t) pack.bytes(l, w.ids[i]));
            CHECK(cudaMemcpy(back.data(), first->dev[i], back.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), pack.blob(l, w.ids[i]), back.size()) == 0);
        }
        a->release_fetch(card.stream);
    }
    // GPU vs CPU Q6_K/Q8_0 activation rounding stays within 5% relative L1 across 400+ random windows;
    // fetched-GPU vs permanent-VRAM GPU is checked bitwise above.
    CHECK(worst < 0.05);
    std::printf("expert_tier_spill_fetch_test: %s: %lld fetched, %lld layers beside reads, %lld all on the bus, "
                "card vs CPU rel %.2e\n",
                shape.name, (long long) seen.fetched, (long long) seen.beside_reads, (long long) seen.all_on_bus, worst);
}

// The bus's share follows the CPU's part of the resident misses. A CPU batch of read experts ends with the disk, so it
// moves nothing, as after a layer whose resident misses all crossed the bus.
void reads_train_nothing(const Pack& pack, const Shape& shape, const Card& card, float* h_rows) {
    Tier t;
    const bool open = open_tier(t, pack, kLeast, shape, h_rows);
    CHECK(open);
    std::vector<float> x(kDim, 0.5f);
    std::string err;
    constexpr int kHeld = kPicks - 1;
    const auto fetched = [&](int at, bool resident_cpu) {
        const int l = at % kLayers;
        t->settle();
        t->begin_token(1);
        std::vector<int32_t> ids;
        int32_t filed = -1;
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source s = t->locate(l, e);
            if (s.pinned && !s.dev && ids.size() < kHeld) ids.push_back(e);
            else if (!s.pinned && !s.dev) filed = e;
        }
        CHECK(ids.size() == kHeld && filed >= 0);
        ids.push_back(filed);
        const Window w = window_of({ids});
        CHECK(t->lookup(l, w.ids, w.n, t.lk, err) && t.lk.reading[kHeld]);
        const int n = t->fetch_rows(l, t.lk, w.start);
        CHECK(t->await_fetch(card.stream, err) && cudaStreamSynchronize(card.stream) == cudaSuccess);   // the bus is idle
        if (resident_cpu) run_cpu(t, l, x.data(), w);
        else if (at / kLayers % 2) CHECK(t->run_reading_cpu(l, x.data(), t.lk, w.start, w.tok, w.row, t.rows.data(), err));
        else CHECK(t->run_reading_cpu(l, x.data(), t.lk, nullptr, nullptr, nullptr, t.rows.data(), err));
        t->release_fetch(card.stream);
        return n;
    };
    using namespace core::policy;
    const int first = spill_bus_count(kHeld, 0, kBusShareInit, kLeast), most = spill_bus_count(kHeld, 0, kBusShareMax, kLeast);
    CHECK(first < most);
    int at = 0;
    for (; at < 2 * (int) kBusShareFastObs && !g_fail; ++at) CHECK(fetched(at, /*resident_cpu=*/false) == first);
    int last = 0;
    for (; at < 4 * (int) kBusShareFastObs && !g_fail; ++at) last = fetched(at, /*resident_cpu=*/true);
    CHECK(last >= most - 1);   // the same bus does train it (every 32nd whole layer keeps one miss for the CPU)
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return 77;
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0) == cudaSuccess && integrated) return 77;   // reads go straight to the card there

    Pack pack;
    CHECK(write_pack(pack));
    float* h_rows = nullptr;
    CHECK(cudaMallocHost((void**) &h_rows, (size_t) kMaxRows * kPicks * kDim * sizeof(float)) == cudaSuccess);
    Card card;
    CHECK(cudaStreamCreateWithFlags(&card.stream, cudaStreamNonBlocking) == cudaSuccess);
    const auto L = kernels::native_expert_layout(kQ8_0, kQ8_0, kDim, kDim);
    CHECK(cudaMalloc(&card.act, (size_t) kMaxRows * kernels::cpu::kNativeActBytes) == cudaSuccess);
    CHECK(cudaMalloc(&card.scratch, kernels::native_expert_scratch_bytes(L, kMaxRows)) == cudaSuccess);
    CHECK(cudaMalloc(&card.plan, 256) == cudaSuccess);
    CHECK(cudaMalloc(&card.ref_blob, L.bytes) == cudaSuccess);
    CHECK(cudaMalloc((void**) &card.rows, (size_t) kMaxRows * kDim * sizeof(float)) == cudaSuccess);

    const Shape homes{"homes", 6, 0, 16, true}, copies{"copies", 6, 0, 16, false};
    const Shape beside{"copies and slots beside them", 18, 12, 30, false};
    const Shape reclaim_beside{"copies, reclaim, and slots beside them", 18, 12, 24, false, true};
    for (const Shape& shape : {homes, copies, beside, reclaim_beside})
        if (!g_fail) compare(pack, shape, card, h_rows);
    if (!g_fail) reads_train_nothing(pack, copies, card, h_rows);

    cudaFree(card.act);
    cudaFree(card.scratch);
    cudaFree(card.plan);
    cudaFree(card.ref_blob);
    cudaFree(card.rows);
    cudaStreamDestroy(card.stream);
    cudaFreeHost(h_rows);
    platform::close_fd(pack.fd);
    std::printf("expert_tier_spill_fetch_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
