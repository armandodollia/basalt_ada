// tests/core/expert_tier_faults_test.cpp - the expert tier when CUDA calls fail: each call behind a promotion, a shrink, a
// lend, a refill or a layer's fetch in turn is refused, or accepted and lost. Every place the tier still names holds the
// pack's bytes, the next kernel launch does not meet the handled error, and slots and RAM places come back. When nothing can
// be waited for the tier gives nothing away, and a tier that ends frees nothing a copy may still use.
#include "expert_tier_reclaim_fixture.hpp"

#include "basalt/core/region_copy.hpp"
#include "basalt/core/tier_policy.hpp"

#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <utility>

enum class Call { CopyOut, CopyIn, CopyIntoSlot, Memset, Record, WaitEvent, SyncEvent, SyncStream, SyncDevice, Switch };
enum class Fault {
    Refuse,   ///< the call returns an error, with nothing submitted
    Lose      ///< a copy is accepted and never happens, or an event is refused behind one that did not: every wait for it
              ///< fails, until the device was waited for
};

struct Shot {
    const char* name;
    Call call;
    Fault fault = Fault::Refuse;
    uint64_t bytes = 0;   ///< > 0: only copies of this size count
    int skip = 0;         ///< the calls of its sort that still pass
};

/// Work queues as a wait tells them apart: a stream and its card. The null stream is one queue on each card.
using Queue = std::pair<cudaStream_t, int>;

struct Faults {
    std::optional<Shot> armed;   ///< the one fault armed at a time
    std::optional<Shot> next;    ///< armed once `armed` happened
    bool happened = false;
    bool no_wait = false;     ///< every wait fails, the device's too
    bool no_switch = false;   ///< no card can be made current
    int waits_left = -1;      ///< >= 0: the waits that still pass before no_wait
    std::map<cudaStream_t, int> card;   ///< the card each stream was first used on
    std::set<Queue> copying;            ///< queues with work nobody has waited for
    int copies_started = 0;             ///< non-refused async copies queued
    int last_event_copies = 0;          ///< copies_started at the last non-refused event record
    int torn = 0;                       ///< events destroyed while there were some
    std::set<Queue> lost;
    std::set<cudaEvent_t> lost_events;
    std::map<Queue, void*> last_in;   ///< where the queue's last copy to the card goes

    Queue queue(cudaStream_t stream, int current) { return {stream, stream ? card.emplace(stream, current).first->second : current}; }
    /// The armed fault, when it is this call's.
    std::optional<Fault> hit(Call call, uint64_t bytes = 0) {
        if (!armed || armed->call != call || (armed->bytes > 0 && armed->bytes != bytes) || armed->skip-- > 0) return std::nullopt;
        const Fault fault = armed->fault;
        happened = true;
        armed = std::exchange(next, std::nullopt);
        return fault;
    }
    bool wait_fails() {
        if (waits_left >= 0 && waits_left-- == 0) no_wait = true;
        return no_wait;
    }
};
static Faults g_fault;
static std::mutex g_fault_mu;
static std::condition_variable g_fault_cv;

// The loader's, a prompt share's and a wake's threads call the runtime beside the test's: `g_fault` is reached under its lock
// alone, which nobody holds across a call into the runtime.
struct Locked {
    std::lock_guard<std::mutex> lock{g_fault_mu};
    Faults* operator->() const { return &g_fault; }
};

extern "C" {
cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
cudaError_t __real_cudaMemsetAsync(void*, int, size_t, cudaStream_t);
cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t __real_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);
cudaError_t __real_cudaEventDestroy(cudaEvent_t);
cudaError_t __real_cudaEventSynchronize(cudaEvent_t);
cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
cudaError_t __real_cudaDeviceSynchronize();
cudaError_t __real_cudaSetDevice(int);
cudaError_t __real_cudaGetDevice(int*);
}

// A card beside the machine's own for the thread that selects it. Nothing runs there, so every wait for it succeeds.
constexpr int kElsewhere = 1000;
static thread_local bool t_elsewhere = false;

static int current_card() {
    int card = -1;
    if (t_elsewhere) return kElsewhere;
    return __real_cudaGetDevice(&card) == cudaSuccess ? card : -1;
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

extern "C" cudaError_t __wrap_cudaSetDevice(int device) {
    if (device != kElsewhere) {
        const bool refused = [] { const Locked f; return f->no_switch || f->hit(Call::Switch); }();
        if (refused) return refuse();
    }
    t_elsewhere = device == kElsewhere;
    return t_elsewhere ? cudaSuccess : __real_cudaSetDevice(device);
}
extern "C" cudaError_t __wrap_cudaGetDevice(int* device) {
    if (!t_elsewhere) return __real_cudaGetDevice(device);
    *device = kElsewhere;
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t stream) {
    const Call call = kind == cudaMemcpyDeviceToHost   ? Call::CopyOut
                      : kind == cudaMemcpyHostToDevice ? Call::CopyIn
                                                       : Call::CopyIntoSlot;
    const int current = current_card();
    std::optional<Fault> fault;
    {
        const Locked f;
        fault = f->hit(call, n);
        if (fault != Fault::Refuse) {
            const Queue q = f->queue(stream, current);
            f->last_in[q] = call == Call::CopyOut ? nullptr : dst;
            f->copying.insert(q);
            ++f->copies_started;
            if (fault == Fault::Lose) f->lost.insert(q);
        }
    }
    if (!fault) return __real_cudaMemcpyAsync(dst, src, n, kind, stream);
    return fault == Fault::Refuse ? refuse() : cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemsetAsync(void* dst, int value, size_t n, cudaStream_t stream) {
    const bool refused = [] { const Locked f; return f->hit(Call::Memset).has_value(); }();
    return refused ? refuse() : __real_cudaMemsetAsync(dst, value, n, stream);
}
extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t ev, cudaStream_t stream) {
    const int current = current_card();
    std::optional<Fault> fault;
    void* torn_copy = nullptr;
    {
        const Locked f;
        const Queue q = f->queue(stream, current);
        fault = f->hit(Call::Record);
        if (fault == Fault::Lose) {
            f->lost.insert(q);
            torn_copy = f->last_in[q];
        } else if (!fault) {
            if (f->lost.count(q)) f->lost_events.insert(ev);
            else f->lost_events.erase(ev);
        }
    }
    if (torn_copy) (void) __real_cudaMemsetAsync(torn_copy, 0x5a, 64, stream);
    if (fault) return refuse();
    const cudaError_t rc = __real_cudaEventRecord(ev, stream);
    if (rc == cudaSuccess) {
        {
            const Locked f;
            f->last_event_copies = f->copies_started;
        }
        g_fault_cv.notify_all();
    }
    return rc;
}
extern "C" cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t ev, unsigned flags) {
    const int current = current_card();
    bool refused = false;
    {
        const Locked f;
        const Queue q = f->queue(stream, current);
        refused = f->hit(Call::WaitEvent).has_value();
        if (!refused && f->lost_events.count(ev)) f->lost.insert(q);
    }
    return refused ? refuse() : __real_cudaStreamWaitEvent(stream, ev, flags);
}
extern "C" cudaError_t __wrap_cudaEventDestroy(cudaEvent_t ev) {
    {
        const Locked f;
        f->torn += !f->copying.empty();
        f->lost_events.erase(ev);
    }
    return __real_cudaEventDestroy(ev);
}
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t ev) {
    const bool refused = [&] { const Locked f; return f->wait_fails() || f->hit(Call::SyncEvent) || f->lost_events.count(ev); }();
    return refused ? refuse() : __real_cudaEventSynchronize(ev);
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const int current = current_card();
    bool refused = false;
    {
        const Locked f;
        const Queue q = f->queue(stream, current);
        refused = f->wait_fails() || f->hit(Call::SyncStream) || f->lost.erase(q);
        if (!refused) f->copying.erase(q);
    }
    return refused ? refuse() : __real_cudaStreamSynchronize(stream);
}
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    const int current = current_card();
    bool refused = false;
    {
        const Locked f;
        refused = f->wait_fails() || f->hit(Call::SyncDevice);
        const auto here = [current](const Queue& q) { return q.second == current; };
        if (!refused) std::erase_if(f->lost, here), std::erase_if(f->copying, here);
    }
    if (refused) return refuse();
    return t_elsewhere ? cudaSuccess : __real_cudaDeviceSynchronize();
}

namespace {

void arm(Shot s, int skip, const std::optional<Shot>& next = std::nullopt) {
    s.skip = skip;
    const Locked f;
    f->armed = s;
    f->next = next;
    f->happened = false;
}

/// True when the armed fault happened; none is armed afterwards.
bool disarm() {
    const Locked f;
    f->armed = f->next = std::nullopt;
    return f->happened;
}

bool all_shots_happened() {
    const Locked f;
    return f->happened && !f->armed;
}

void set_no_wait(bool on) { Locked()->no_wait = on; }

/// The waits from the `n`-th on fail.
void end_waits_after(int n) { Locked()->waits_left = n; }

/// Every wait passes again: whether some had failed.
bool waits_ended() {
    const Locked f;
    f->waits_left = -1;
    return std::exchange(f->no_wait, false);
}

bool copies_unwaited() { return !Locked()->copying.empty(); }

/// Events destroyed while work was on its way, since the last call.
int take_torn() { return std::exchange(Locked()->torn, 0); }

/// Forgets the earlier faults and their queues: the runtime gives its streams and events out again.
void forget_faults() {
    CHECK(__real_cudaDeviceSynchronize() == cudaSuccess);
    const Locked f;
    *f.operator->() = {};
}

bool open_clean(Rig& r, const Rig::Setup& setup, float* h_rows) {
    forget_faults();
    return r.open(setup, h_rows);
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
const Drive kLongDecode{"longer decode", [](Rig& r, const auto& stage) {
    r.run(8);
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

/// Fails the n-th call of each sort during `drive`, for n up to the number of them, and `next` after it. The faults that
/// happened.
int sweep(Rig& r, const Drive& drive, const std::vector<Shot>& shots, int ram_places, const std::optional<Shot>& next = std::nullopt) {
    const int64_t full = r.tier->slots();
    int total = 0;
    for (const Shot& shot : shots) {
        int happened = 0;
        for (int n = 0;; n += 1 + n / 8) {
            const int before = g_fail, fetches = r.failed_fetches;
            r.run(6);
            arm(shot, n, next);
            drive.run(r, [&] { check_sound(r); });
            const bool hit_one = disarm();
            // the main stream's own wait may be the one refused
            const bool may_end = next || shot.call == Call::SyncStream || (shot.call == Call::Record && shot.fault == Fault::Lose);
            if (!may_end) CHECK(r.failed_fetches == fetches);
            // the tier fills up again
            r.tier->shrink();
            r.tier->grow();
            CHECK(r.tier->slots() == full);
            r.run(30);
            check_sound(r);
            for (int l = 0; l < r.pack.n_layers(); ++l) CHECK(r.ram_count(l) == ram_places);
            if (g_fail > before)
                std::fprintf(stderr, "  in %s, %s number %d%s%s\n", drive.name, shot.name, n, next ? ", then " : "", next ? next->name : "");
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
    if (!open_clean(r, setup, h_rows)) return;
    r.run(60);
    r.decode(4);
    const int64_t full = r.tier->slots();
    const std::vector<int32_t> ram = r.tier->ram_table();
    set_no_wait(true);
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
    set_no_wait(false);
    CHECK(cudaPeekAtLastError() == cudaSuccess);
    for (int l = 0; l < pack.n_layers(); ++l)
        for (int x = 0; x < kExperts; ++x) CHECK(!r.on_card(l, x));
    CHECK(__real_cudaDeviceSynchronize() == cudaSuccess);
    CHECK(r.bytes_right());
}

// The first piece of a promotion is lost and another copy's failed wait takes the error away before the rest is queued: what
// is queued behind it lands, and the expert is not published.
void check_lost_piece(Rig& r) {
    const Shot lost{"lost first piece in", Call::CopyIn, Fault::Lose, core::policy::kPieceBytes};
    int both = 0;
    for (int n = 0; n < 40; ++n) {
        r.run(3);
        arm(lost, n % 20, Shot{"event sync", Call::SyncEvent, Fault::Refuse, 0, n % 3});
        r.run(8);
        both += all_shots_happened();
        disarm();
        check_sound(r);
        r.tier->shrink();
        r.tier->grow();
        r.run(20);
    }
    CHECK(both > 0);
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
        if (!open_clean(r, setup, h_rows)) return;
        r.run(120);
        CHECK(sweep(r, kPromotions, moves, kRam) > 0);
        if (sizes == Sizes::Pieces) {
            const Shot tail{"second piece in", Call::CopyIn, Fault::Refuse, pack.largest - core::policy::kPieceBytes};
            CHECK(sweep(r, kPromotions, {tail}, kRam) > 0);
            check_lost_piece(r);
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

// The first of a layer's fetches is lost; the event of the next one is refused, so the wait there shows it: the layer fails.
void check_earlier_fetch(const Pack& pack, float* h_rows) {
    Rig r{pack};
    r.fetches = true;
    if (!open_clean(r, {.reclaim = false, .ram = kExperts}, h_rows)) return;
    for (int l = 0; l < pack.n_layers(); ++l) {
        int32_t ids[kPicks];
        int n = 0;
        for (int32_t e = 0; e < kExperts && n < kPicks; ++e)
            if (!r.on_card(l, e)) ids[n++] = e;
        CHECK(n == kPicks);
        r.tier->begin_token(1);
        r.look(l, ids, n);
        r.tier->begin_token(1);
        arm({"lost copy in", Call::CopyIn, Fault::Lose}, 0, Shot{"the next event record", Call::Record, Fault::Refuse, 0, 1});
        r.look(l, ids, n);   // repeat misses go over the bus
        CHECK(r.fetched > 1);
        CHECK(all_shots_happened());
        disarm();
        CHECK(r.failed_fetches == l + 1);
        r.tier->settle();
        check_sound(r);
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
        if (!open_clean(r, {.reclaim = false, .ram = kExperts, .fetch_scratch = scratch}, h_rows)) return;
        CHECK(!r.tier->on_file());
        r.run(60);
        CHECK(r.tier->offloaded() > 0);
        CHECK(sweep(r, kPromotions, moves, kExperts) > 0);
        CHECK(r.failed_fetches > 0);
        const Shot lost{"lost copy in", Call::CopyIn, Fault::Lose}, later{"a later event record", Call::Record, Fault::Refuse, 0, 1};
        CHECK(sweep(r, kLongDecode, {lost}, kExperts, later) > 0);
    }
}

// Every wait fails from the n-th on: a tier that cannot be waited for has given nothing away, whichever wait showed it.
void check_waits_end(const Pack& pack, const Rig::Setup& setup, float* h_rows) {
    const auto lend_all = [](Rig& r) {
        r.tier->lend_all();
        return r.tier->slots() == 0;
    };
    const auto lend = [](Rig& r) { return r.tier->lend(part_lend_bytes(r)); };
    const auto lend_scratch = [](Rig& r) { return r.tier->lend(part_lend_bytes(r), /*scratch=*/true, 8 * r.pack.largest, 1); };
    for (const std::function<bool(Rig&)>& give : {std::function<bool(Rig&)>(lend_all), std::function<bool(Rig&)>(lend),
                                                  std::function<bool(Rig&)>(lend_scratch)}) {
        bool ended = true;
        for (int n = 0; ended && n < 200; ++n) {
            Rig r{pack};
            if (!open_clean(r, setup, h_rows)) return;
            r.run(30);
            r.decode(2);
            end_waits_after(n);
            const bool given = give(r);
            CHECK(!given || !r.tier->tier_failed());
            ended = waits_ended();
        }
        CHECK(!ended);
    }
}

// The main stream's work may read the fetch scratch: lend_all gives nothing away before it has waited for that, whichever
// wait is the last to pass.
void check_scratch_readers(const Pack& pack, float* h_rows) {
    cudaStream_t main = nullptr;
    uint8_t* dev = nullptr;
    CHECK(cudaStreamCreate(&main) == cudaSuccess && cudaMalloc((void**) &dev, 256) == cudaSuccess);
    bool ended = true;
    for (int n = 0; ended && n < 200; ++n) {
        Rig r{pack};
        r.fetches = true;
        if (!open_clean(r, {.reclaim = false, .ram = kExperts, .fetch_scratch = 4}, h_rows)) break;
        r.run(10);
        CHECK(cudaMemcpyAsync(dev, h_rows, 256, cudaMemcpyHostToDevice, main) == cudaSuccess);
        end_waits_after(n);
        r.tier->lend_all();
        const int card = current_card();
        const bool read = Locked()->copying.count({main, card}) > 0;
        CHECK(r.tier->slots() > 0 || !read);
        ended = waits_ended();
    }
    CHECK(!ended);
    cudaFree(dev);
    cudaStreamDestroy(main);
}

// The lossy routing's table on the card is what the tier holds once a later window publishes, whatever the last one lost.
void check_held_table(const Pack& pack, float* h_rows) {
    Rig r{pack};
    if (!open_clean(r, {.route_tail_skip = 1}, h_rows)) return;
    cudaStream_t main = nullptr;
    CHECK(cudaStreamCreate(&main) == cudaSuccess);
    r.run(30);
    const auto right = [&] {
        std::vector<int32_t> got((size_t) kExperts);
        for (int l = 0; l < pack.n_layers(); ++l) {
            CHECK(cudaMemcpy(got.data(), r.tier->held_tabs(l).t[0], got.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            for (int e = 0; e < kExperts; ++e)
                if ((got[(size_t) e] == 0) != r.on_card(l, e)) return false;
        }
        return true;
    };
    for (const Shot& shot : {Shot{"refused table", Call::CopyIn}, Shot{"lost table", Call::CopyIn, Fault::Lose},
                             Shot{"table event", Call::Record}, Shot{"table event behind a lost copy", Call::Record, Fault::Lose}}) {
        r.run(8);
        arm(shot, 0);
        r.tier->publish_held(main);
        CHECK(disarm());
        r.tier->publish_held(main);
        CHECK(cudaStreamSynchronize(main) == cudaSuccess);
        CHECK(right());
        check_sound(r);
    }
    cudaStreamDestroy(main);
}

using RamPlaces = std::vector<std::pair<const uint8_t*, std::pair<int, int>>>;

RamPlaces ram_places(const Rig& r) {
    RamPlaces ram;
    for (int l = 0; l < r.pack.n_layers(); ++l)
        for (int e = 0; e < kExperts; ++e)
            if (const uint8_t* at = r.tier->pinned_blob(l, e)) ram.push_back({at, {l, e}});
    CHECK(!ram.empty());
    return ram;
}

/// Ends the tier: whether it said that every card was idle. When it did not, its RAM is as it was, and nothing it copies to
/// or from is gone.
bool end_tier(Rig& r) {
    const RamPlaces ram = ram_places(r);
    (void) take_torn();
    const bool idle = core::close_tier(r.tier);
    CHECK(take_torn() == 0);
    if (idle) {
        CHECK(!copies_unwaited());
        return true;
    }
    for (const auto& [at, id] : ram)
        CHECK(std::memcmp(at, r.pack.blob(id.first, id.second), (size_t) r.pack.bytes(id.first, id.second)) == 0);
    return false;
}

/// What the cards still had to do is done, wherever the last tier left it.
void finish_cards(const Rig::Setup& setup) {
    (void) cudaGetLastError();
    for (const int card : {setup.peer_device, 0})
        CHECK(cudaSetDevice(card) == cudaSuccess && __real_cudaDeviceSynchronize() == cudaSuccess);
}

/// Starts a share's copies of `blobs`, each `bytes` long, and waits until the worker has queued them on its stream.
void start_staging(prefill::PeerShare& share, const std::vector<const uint8_t*>& blobs, uint64_t bytes) {
    prefill::PeerShare::Layer layer;
    layer.blob_bytes = (size_t) bytes;
    layer.stride = (layer.blob_bytes + 255) / 256 * 256;
    std::vector<prefill::PeerShare::Expert> experts;
    for (const uint8_t* at : blobs) experts.push_back({.blob = at});
    const int want = Locked()->copies_started + (int) blobs.size();
    share.prepare(layer, experts);
    std::unique_lock<std::mutex> lk(g_fault_mu);
    CHECK(g_fault_cv.wait_for(lk, std::chrono::seconds(10), [&] { return g_fault.last_event_copies >= want; }));
}

/// Copies on their way when the tier ends: promotions, and a prompt share's experts out of the RAM tier.
bool open_busy(Rig& r, const Rig::Setup& setup, float* h_rows) {
    if (!open_clean(r, setup, h_rows)) return false;
    r.run(60);
    r.decode(4);
    if (!setup.share) return true;
    prefill::PeerShare* const share = r.tier->share_for(0);
    CHECK(share != nullptr);
    if (!share) return false;
    std::vector<const uint8_t*> blobs;
    for (int e = 0; e < kExperts && (int) blobs.size() < share->stage_capacity(); ++e)
        if (const uint8_t* at = r.tier->pinned_blob(0, e)) blobs.push_back(at);
    CHECK(!blobs.empty());
    start_staging(*share, blobs, r.pack.bytes(0, 0));
    return true;
}

// A tier ends while no card can be waited for.
void check_teardown_no_wait(const Pack& pack, const Rig::Setup& setup, float* h_rows) {
    Rig r{pack};
    if (!open_busy(r, setup, h_rows)) return;
    set_no_wait(true);
    CHECK(!end_tier(r));
    set_no_wait(false);
    CHECK(cudaPeekAtLastError() == cudaSuccess);
    finish_cards(setup);
}

// The thread that ends a tier is on another card, and a card of the tier cannot be made current: each time, or the n-th time
// only. The other card's idleness says nothing about the tier's.
void check_teardown_no_switch(const Pack& pack, const Rig::Setup& setup, float* h_rows) {
    bool refused = true;
    for (int n = -1; refused && n < 100; ++n) {
        Rig r{pack};
        if (!open_busy(r, setup, h_rows)) return;
        CHECK(cudaSetDevice(kElsewhere) == cudaSuccess);
        if (n < 0) Locked()->no_switch = true;
        else arm({"device switch", Call::Switch}, n);
        const bool idle = end_tier(r);
        if (n < 0) {
            CHECK(!idle);
            CHECK(cudaPeekAtLastError() == cudaSuccess);
            Locked()->no_switch = false;
        } else {   // a card left behind by the n-th refusal is the thread's last error
            refused = disarm();
        }
        finish_cards(setup);
    }
    CHECK(!refused);
}

// Only the prompt share's copies cannot be waited for: they read the RAM tier, which stays.
void check_share_no_wait(const Pack& pack, const Rig::Setup& setup, float* h_rows) {
    Rig r{pack};
    if (!open_busy(r, setup, h_rows)) return;
    arm({"stream sync", Call::SyncStream}, 0, Shot{"stream sync again", Call::SyncStream});
    CHECK(!end_tier(r));
    CHECK(all_shots_happened());
    CHECK(cudaPeekAtLastError() == cudaSuccess);
    disarm();
    finish_cards(setup);
}

// A prompt share of a model's own ends with its copies on their way: it frees nothing while a card cannot be waited for.
void check_share_alone(const Pack& pack, const Rig::Setup& setup, float* h_rows) {
    core::ExpertTierSpec spec;
    spec.n_expert = kExperts;
    spec.top_k = kPicks;
    spec.n_embd = pack.n_embd;
    spec.n_ff = pack.n_ff;
    spec.share_stride = (pack.largest + 255) / 256 * 256;
    spec.share_max_tokens = 16;
    const std::function<void()> no_fault = [] {}, no_wait = [] { set_no_wait(true); }, no_switch = [] { Locked()->no_switch = true; },
                                one_stream = [] { arm({"stream sync", Call::SyncStream}, 0, Shot{"stream sync again", Call::SyncStream}); };
    for (const std::function<void()>* fail : {&no_fault, &no_wait, &no_switch, &one_stream}) {
        forget_faults();
        auto share = std::make_unique<prefill::PeerShare>();
        std::string err;
        CHECK(share->open(0, setup.peer_device, core::ExpertTier::share_dims(spec), err));
        start_staging(*share, std::vector<const uint8_t*>((size_t) share->stage_capacity(), (const uint8_t*) h_rows), pack.bytes(0, 0));
        (void) take_torn();
        CHECK(cudaSetDevice(kElsewhere) == cudaSuccess);
        (*fail)();
        share.reset();
        CHECK(take_torn() == 0);
        CHECK(copies_unwaited() == (fail != &no_fault));
        CHECK(cudaPeekAtLastError() == cudaSuccess);
        disarm();
        Locked()->no_switch = false;
        set_no_wait(false);
        finish_cards(setup);
    }
}

// A second card's failed wait ends the tier with that card's copies on their way: it is waited for before anything goes.
void check_peer_teardown(const Pack& pack, const Rig::Setup& setup, float* h_rows) {
    for (const bool one_layer : {true, false}) {
        Rig r{pack};
        if (!open_clean(r, setup, h_rows)) return;
        // the second card's experts go unused, so promotions replace them
        int32_t ids[kPicks];
        const auto pick = [&](int l) {
            for (int n = 0; n < kPicks;) {
                const int32_t e = (int32_t) (r.rng.next() % kExperts);
                if (!r.tier->locate(l, e).peer && std::find(ids, ids + n, e) == ids + n) ids[n++] = e;
            }
        };
        for (int t = 0; t < 4000 && !r.tier->tier_failed(); ++t) {
            r.tier->begin_token(1);
            for (int l = 0; l < pack.n_layers(); ++l) {
                pick(l);
                r.look(l, ids, kPicks);
            }
            if (one_layer) {   // the main card recovers from a wait refused for its copies, until one is the second card's
                arm({"event sync", Call::SyncEvent}, t % 5);
                core::ExpertTier::Lookup lk;
                for (int l = 0; l < pack.n_layers() && !r.tier->tier_failed(); ++l) {
                    pick(l);
                    const bool found = r.tier->lookup(l, ids, kPicks, lk, r.err);
                    CHECK(found != r.tier->tier_failed());
                }
            } else {
                arm({"stream sync", Call::SyncStream}, 0);
                r.tier->settle();
            }
            disarm();
        }
        CHECK(r.tier->tier_failed());
        CHECK(copies_unwaited());
        CHECK(end_tier(r));
        CHECK(cudaPeekAtLastError() == cudaSuccess);
    }
}

// A layer whose fetch is lost ends before it joins its CPU share: core::CpuJoin does, so the pool takes the next layer's.
void check_cpu_join(const Pack& pack, float* h_rows) {
    Rig r{pack};
    if (!open_clean(r, {.reclaim = false, .ram = kExperts}, h_rows)) return;
    const std::vector<float> x((size_t) pack.n_embd, 0.0f);
    std::vector<int32_t> off;
    for (int32_t e = 0; e < kExperts; ++e)
        if (!r.on_card(0, e)) off.push_back(e);
    CHECK(off.size() >= 8);
    if (off.size() < 8) return;
    // two misses again, which go over the bus, and two the CPU computes
    const auto layer = [&](const int32_t* ids, bool lost) {
        r.tier->begin_token(1);
        r.look(0, ids, 2);
        r.tier->begin_token(1);
        core::ExpertTier::Lookup lk;
        CHECK(r.tier->lookup(0, ids, kPicks, lk, r.err));
        const int fetched = r.tier->fetch(0, lk);
        CHECK(fetched > 0 && fetched < kPicks);
        core::CpuJoin join;
        r.tier->start_cpu(0, x.data(), lk, h_rows);
        join.tier = r.tier.get();
        if (lost) arm({"stream wait", Call::WaitEvent}, 0, Shot{"event sync", Call::SyncEvent});
        if (!r.tier->await_fetch(nullptr, r.err)) return false;
        join.now();
        return true;
    };
    CHECK(!layer(off.data(), /*lost=*/true));
    CHECK(all_shots_happened());
    disarm();
    CHECK(layer(off.data() + kPicks, /*lost=*/false));
    r.tier->settle();
    check_sound(r);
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
        if (sizes == Sizes::One) {
            check_fetches(pack, h_rows);
            check_earlier_fetch(pack, h_rows);
            check_waits_end(pack, {}, h_rows);
            check_waits_end(pack, {.reclaim = false, .ram = kExperts, .fetch_scratch = 4}, h_rows);
            check_scratch_readers(pack, h_rows);
            check_held_table(pack, h_rows);
            check_cpu_join(pack, h_rows);
            check_teardown_no_wait(pack, {}, h_rows);
            check_teardown_no_switch(pack, {}, h_rows);
            for (int peer = 0; peer < std::min(n_dev, 2); ++peer) {
                std::printf("expert_tier_faults_test: GPU %d is the second card\n", peer);
                Rig::Setup setup{.reclaim = false, .ram = kExperts, .peer_homes = 12, .peer_device = peer};
                check_peer_teardown(pack, setup, h_rows);
                setup.share = true;
                check_teardown_no_wait(pack, setup, h_rows);
                check_teardown_no_switch(pack, setup, h_rows);
                check_share_no_wait(pack, setup, h_rows);
                check_share_alone(pack, setup, h_rows);
            }
        }
        cudaFreeHost(h_rows);
        platform::close_fd(pack.fd);
    }
    std::printf("expert_tier_faults_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
