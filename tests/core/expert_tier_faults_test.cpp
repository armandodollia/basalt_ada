// tests/core/expert_tier_faults_test.cpp - the expert tier when CUDA calls fail: each call behind a promotion, a shrink, a
// lend, a refill or a layer's fetch in turn is refused, or accepted and lost. Every place the tier still names holds the
// pack's bytes, the next kernel launch does not meet the handled error, and slots and RAM places come back. When nothing can
// be waited for the tier gives nothing away.
#include "expert_tier_reclaim_fixture.hpp"

#include "basalt/core/region_copy.hpp"
#include "basalt/core/tier_policy.hpp"

#include <functional>
#include <map>
#include <set>

enum class Call { CopyOut, CopyIn, CopyIntoSlot, Memset, Record, WaitEvent, SyncEvent, SyncStream, SyncDevice };
enum class Fault {
    Refuse,   ///< the call returns an error, with nothing submitted
    Lose      ///< a copy is accepted and never happens, or an event is refused behind one that did not: every wait for it
              ///< fails, until the device was waited for
};

// The one fault armed at a time. The tier calls the runtime on the test's thread only.
static struct {
    bool armed = false;
    Call call{};
    Fault fault{};
    int skip = 0;         ///< the calls of its sort that still pass
    uint64_t bytes = 0;   ///< > 0: only copies of this size count
    bool no_wait = false; ///< every wait fails, the device's too
    std::set<cudaStream_t> lost_streams;
    std::set<cudaEvent_t> lost_events;
    std::map<cudaStream_t, void*> last_in;   ///< where the stream's last copy to the card goes
} g_fault;

extern "C" {
cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __real_cudaMemsetAsync(void*, int, size_t, cudaStream_t);
cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t __real_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);
cudaError_t __real_cudaEventSynchronize(cudaEvent_t);
cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
cudaError_t __real_cudaDeviceSynchronize();
}

// An error of the runtime's own, so it is also the thread's last one, as a real refusal's is.
static cudaError_t refuse() {
    char from = 0, to = 0;
    const cudaError_t e = __real_cudaMemcpyAsync(&to, &from, 1, (cudaMemcpyKind) 7, nullptr);   // no such direction
    if (e == cudaSuccess || cudaPeekAtLastError() != e) {
        std::fprintf(stderr, "expert_tier_faults_test: the runtime does not record a refused call\n");
        std::abort();
    }
    return e;
}

static bool hit(Call call, uint64_t bytes = 0) {
    if (!g_fault.armed || g_fault.call != call || (g_fault.bytes > 0 && g_fault.bytes != bytes) || g_fault.skip-- > 0) return false;
    g_fault.armed = false;
    return true;
}

extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t stream) {
    const Call call = kind == cudaMemcpyDeviceToHost   ? Call::CopyOut
                      : kind == cudaMemcpyHostToDevice ? Call::CopyIn
                                                       : Call::CopyIntoSlot;
    g_fault.last_in[stream] = call == Call::CopyOut ? nullptr : dst;
    if (!hit(call, n)) return __real_cudaMemcpyAsync(dst, src, n, kind, stream);
    if (g_fault.fault == Fault::Refuse) return refuse();
    g_fault.lost_streams.insert(stream);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemsetAsync(void* dst, int value, size_t n, cudaStream_t stream) {
    return hit(Call::Memset) ? refuse() : __real_cudaMemsetAsync(dst, value, n, stream);
}
extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t ev, cudaStream_t stream) {
    if (hit(Call::Record)) {
        if (g_fault.fault == Fault::Lose) {
            g_fault.lost_streams.insert(stream);
            if (void* const to = g_fault.last_in[stream]) (void) __real_cudaMemsetAsync(to, 0x5a, 64, stream);
        }
        return refuse();
    }
    if (g_fault.lost_streams.count(stream)) g_fault.lost_events.insert(ev);
    else g_fault.lost_events.erase(ev);
    return __real_cudaEventRecord(ev, stream);
}
extern "C" cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t ev, unsigned flags) {
    if (hit(Call::WaitEvent)) return refuse();
    if (g_fault.lost_events.count(ev)) g_fault.lost_streams.insert(stream);
    return __real_cudaStreamWaitEvent(stream, ev, flags);
}
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t ev) {
    if (g_fault.no_wait || hit(Call::SyncEvent) || g_fault.lost_events.count(ev)) return refuse();
    return __real_cudaEventSynchronize(ev);
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (g_fault.no_wait || hit(Call::SyncStream) || g_fault.lost_streams.erase(stream)) return refuse();
    return __real_cudaStreamSynchronize(stream);
}
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    if (g_fault.no_wait || hit(Call::SyncDevice)) return refuse();
    g_fault.lost_streams.clear();
    return __real_cudaDeviceSynchronize();
}

namespace {

struct Shot {
    const char* name;
    Call call;
    Fault fault = Fault::Refuse;
    uint64_t bytes = 0;
};

void arm(const Shot& s, int skip) {
    g_fault.call = s.call;
    g_fault.fault = s.fault;
    g_fault.skip = skip;
    g_fault.bytes = s.bytes;
    g_fault.armed = true;
}

/// True when the armed fault happened; none is armed afterwards.
bool disarm() {
    const bool happened = !g_fault.armed;
    g_fault.armed = false;
    return happened;
}

/// The next kernel launch of this thread, whose check reads the last error.
bool launch_works() {
    static uint8_t* dev = nullptr;
    if (!dev && cudaMalloc((void**) &dev, 512) != cudaSuccess) return false;
    const core::SpanCopy span{dev, dev + 256, 256};
    return core::copy_spans_sm(&span, 1, nullptr) == cudaSuccess && __real_cudaStreamSynchronize(nullptr) == cudaSuccess;
}

/// One way the tier's bytes move, as a model drives it. `stage` runs after each step.
struct Drive {
    const char* name;
    std::function<void(Rig&, const std::function<void()>& stage)> run;
};

// A refill that a refused copy ended is asked for again, as the next prompt does.
void take_back(Rig& r, bool restore) {
    if (r.tier->reclaim(r.err, restore)) return;
    CHECK(!r.tier->tier_failed());
    CHECK(r.tier->reclaim(r.err, restore));
}

uint64_t part_lend_bytes(const Rig& r) {
    uint64_t free_b = 0, total_b = 0;
    std::string err;
    CHECK(core::device_memory(-1, free_b, total_b, err));
    return free_b - r.tier->free_floor() + (uint64_t) (kCard - kBase + 6) * r.pack.n_layers() * r.pack.largest;
}

const Drive kPromotions{"promotions", [](Rig& r, const auto& stage) {
    r.run(2);
    stage();
}};
const Drive kShrink{"shrink", [](Rig& r, const auto& stage) {
    r.tier->shrink();
    stage();
    r.tier->grow();
    stage();
}};
const Drive kLendAll{"lend_all", [](Rig& r, const auto& stage) {
    r.tier->lend_all();
    stage();
    take_back(r, true);
    stage();
    r.tier->grow();
    stage();
}};
// DeepSeek 4.1's prompt end: the slots open empty and the two cards' refills overlap.
const Drive kLendAllEmpty{"lend_all, empty reclaim", [](Rig& r, const auto& stage) {
    r.tier->lend_all();
    stage();
    take_back(r, false);
    stage();
    r.tier->grow_start();
    (void) r.tier->grow_finish();
    stage();
}};
const Drive kLend{"lend", [](Rig& r, const auto& stage) {
    CHECK(r.tier->lend(part_lend_bytes(r)));
    stage();
    take_back(r, true);
    stage();
    r.tier->grow();
    stage();
}};
// The loan is scratch in place and its copies are read until they are used up; what follows takes every slot.
const Drive kLendScratch{"lend as scratch, then lend_all", [](Rig& r, const auto& stage) {
    const uint64_t kept = r.tier->slots() > 0 ? 8 * r.pack.largest : 0;
    CHECK(r.tier->lend(part_lend_bytes(r), /*scratch=*/true, kept, /*staged_layers=*/1));
    std::vector<uint8_t> got((size_t) r.pack.largest);
    for (int l = 0; l < r.pack.n_layers(); ++l)
        for (int e = 0; e < kExperts; ++e)
            if (const uint8_t* at = r.tier->lent_copy(l, e, kept)) {
                CHECK(cudaMemcpy(got.data(), at, r.pack.bytes(l, e), cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(got.data(), r.pack.blob(l, e), (size_t) r.pack.bytes(l, e)) == 0);
            }
    stage();
    r.tier->lend_all();
    stage();
    take_back(r, false);
    r.tier->grow_start();
    (void) r.tier->grow_finish();
    stage();
}};

// Every state a recovered fault may leave: right bytes, a clean thread and a working tier.
void check_sound(const Rig& r) {
    CHECK(!r.tier->tier_failed());
    CHECK(cudaPeekAtLastError() == cudaSuccess);
    CHECK(launch_works());
    CHECK(r.bytes_right());
}

/// Fails the n-th call of each sort during `drive`, for n up to the number of them. The faults that happened.
int sweep(Rig& r, const Drive& drive, const std::vector<Shot>& shots, int ram_places) {
    const int64_t full = r.tier->slots();
    int total = 0;
    for (const Shot& shot : shots) {
        int happened = 0;
        for (int n = 0;; n += 1 + n / 8) {
            const int before = g_fail, fetches = r.failed_fetches;
            r.run(6);
            arm(shot, n);
            drive.run(r, [&] { check_sound(r); });
            const bool hit_one = disarm();
            if (shot.call != Call::Record || shot.fault != Fault::Lose) CHECK(r.failed_fetches == fetches);
            // the tier fills up again
            r.tier->shrink();
            r.tier->grow();
            CHECK(r.tier->slots() == full);
            r.run(30);
            check_sound(r);
            for (int l = 0; l < r.pack.n_layers(); ++l) CHECK(r.ram_count(l) == ram_places);
            if (g_fail > before) std::fprintf(stderr, "  in %s, %s number %d\n", drive.name, shot.name, n);
            if (!hit_one || g_fail > before) break;
            ++happened;
        }
        if (happened > 0) std::printf("expert_tier_faults_test: %s: %s failed %d times\n", drive.name, shot.name, happened);
        total += happened;
    }
    return total;
}

// A refused copy between slots leaves its expert off the card; the lend_all behind it saves none of the wrong bytes.
void check_refused_relocation(Rig& r) {
    r.run(60);
    arm({"copy between slots", Call::CopyIntoSlot}, 0);
    CHECK(r.tier->lend(part_lend_bytes(r)));
    CHECK(disarm());
    check_sound(r);
    r.tier->lend_all();
    CHECK(r.tier->slots() == 0);
    check_sound(r);
    take_back(r, false);
    r.tier->grow_start();
    CHECK(r.tier->grow_finish());
    check_sound(r);
}

// A shrink's refused copy out leaves its expert to the file; the others go back to RAM.
void check_refused_save(Rig& r) {
    r.run(60);
    std::vector<std::pair<int, int>> only;   // held by a slot the shrink closes, and the file
    for (int l = 0; l < r.pack.n_layers(); ++l)
        for (int e = 0; e < kExperts; ++e)
            if (r.beside(l, e) && !r.in_ram(l, e)) only.emplace_back(l, e);
    CHECK(only.size() > 1);
    // the first save is of layer 0's most recently used one
    int32_t first = -1;
    for (const auto& [l, e] : only)
        if (l == 0) first = e;
    CHECK(first >= 0);
    if (first < 0) return;
    r.touch(0, first);
    CHECK(r.beside(0, first) && !r.in_ram(0, first));
    arm({"copy out", Call::CopyOut}, 0);
    r.tier->shrink();
    CHECK(disarm());
    CHECK(!r.on_card(0, first) && !r.in_ram(0, first));
    int backed = 0;
    for (const auto& [l, e] : only) backed += !r.on_card(l, e) && r.in_ram(l, e);
    CHECK(backed > 0);
    check_sound(r);
    r.tier->grow();
}

// Nothing can be waited for, with promotions on their way: no slot or RAM place is given away, and no place a copy may
// still write is named.
void check_no_wait(const Pack& pack, const Rig::Setup& setup, float* h_rows, const std::function<void(Rig&)>& give_up) {
    Rig r{pack};
    if (!r.open(setup, h_rows)) return;
    r.run(60);
    r.decode(4);
    const int64_t full = r.tier->slots();
    const std::vector<int32_t> ram = r.tier->ram_table();
    g_fault.no_wait = true;
    give_up(r);
    CHECK(r.tier->tier_failed());
    CHECK(r.tier->slots() == full);
    CHECK(r.tier->ram_table() == ram);
    r.tier->lend_all();
    CHECK(r.tier->slots() == full);
    CHECK(!r.tier->reclaim(r.err, true));
    core::ExpertTier::Lookup lk;
    const int32_t e = 0;
    CHECK(!r.tier->lookup(0, &e, 1, lk, r.err));
    g_fault.no_wait = false;
    CHECK(cudaPeekAtLastError() == cudaSuccess);
    for (int l = 0; l < pack.n_layers(); ++l)
        for (int x = 0; x < kExperts; ++x) CHECK(!r.on_card(l, x));
    CHECK(__real_cudaDeviceSynchronize() == cudaSuccess);
    CHECK(r.bytes_right());
}

void check_file_tier(const Pack& pack, Sizes sizes, float* h_rows) {
    const std::vector<Shot> moves = {{"copy out", Call::CopyOut},
                                     {"lost copy out", Call::CopyOut, Fault::Lose},
                                     {"copy in", Call::CopyIn},
                                     {"lost copy in", Call::CopyIn, Fault::Lose},
                                     {"copy between slots", Call::CopyIntoSlot},
                                     {"lost copy between slots", Call::CopyIntoSlot, Fault::Lose},
                                     {"memset", Call::Memset},
                                     {"event record", Call::Record},
                                     {"event record behind a lost copy", Call::Record, Fault::Lose},
                                     {"stream wait", Call::WaitEvent},
                                     {"event sync", Call::SyncEvent},
                                     {"stream sync", Call::SyncStream},
                                     {"device sync", Call::SyncDevice}};
    for (const bool homes : {false, true}) {
        std::printf("expert_tier_faults_test: %s, %s\n", name_of(sizes), homes ? "homes" : "copies only");
        const Rig::Setup setup{.homes = homes};
        Rig r{pack};
        if (!r.open(setup, h_rows)) return;
        r.run(120);
        CHECK(sweep(r, kPromotions, moves, kRam) > 0);
        if (sizes == Sizes::Pieces) {
            const Shot tail{"second piece in", Call::CopyIn, Fault::Refuse, pack.largest - core::policy::kPieceBytes};
            CHECK(sweep(r, kPromotions, {tail}, kRam) > 0);
        }
        CHECK(sweep(r, kShrink, moves, kRam) > 0);
        check_refused_save(r);
        check_no_wait(pack, setup, h_rows, [](Rig& t) { t.tier->shrink(); });
        if (homes) continue;   // they stay on the card
        CHECK(sweep(r, kLendAll, moves, kRam) > 0);
        CHECK(sweep(r, kLendAllEmpty, moves, kRam) > 0);
        check_no_wait(pack, setup, h_rows, [](Rig& t) { t.tier->lend_all(); });
        if (!r.tier->partial_lend()) continue;
        CHECK(sweep(r, kLend, moves, kRam) > 0);
        CHECK(sweep(r, kLendScratch, moves, kRam) > 0);
        check_no_wait(pack, setup, h_rows, [](Rig& t) { CHECK(!t.tier->lend(part_lend_bytes(t))); });
        check_refused_relocation(r);
    }
}

// With every expert in RAM a layer waits for the copies of its misses.
void check_fetches(const Pack& pack, float* h_rows) {
    const std::vector<Shot> moves = {{"copy in", Call::CopyIn},
                                     {"event record", Call::Record},
                                     {"event record behind a lost copy", Call::Record, Fault::Lose},
                                     {"stream wait", Call::WaitEvent},
                                     {"event sync", Call::SyncEvent},
                                     {"stream sync", Call::SyncStream}};
    for (const int scratch : {0, 4}) {
        Rig r{pack};
        r.fetches = true;
        if (!r.open({.reclaim = false, .ram = kExperts, .fetch_scratch = scratch}, h_rows)) return;
        CHECK(!r.tier->on_file());
        r.run(60);
        CHECK(r.tier->offloaded() > 0);
        CHECK(sweep(r, kPromotions, moves, kExperts) > 0);
        CHECK(r.failed_fetches > 0);
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_faults_test: no GPU, skipped\n");
        return 77;
    }
    for (const Sizes sizes : {Sizes::One, Sizes::Mixed, Sizes::Pieces}) {
        const Pack pack = make_pack(sizes, "expert_tier_faults.bin");
        CHECK(pack.fd >= 0);
        if (pack.fd < 0) return 1;
        float* h_rows = alloc_rows(pack);
        CHECK(h_rows != nullptr);
        check_file_tier(pack, sizes, h_rows);
        if (sizes == Sizes::One) check_fetches(pack, h_rows);
        cudaFreeHost(h_rows);
        platform::close_fd(pack.fd);
    }
    std::printf("expert_tier_faults_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
