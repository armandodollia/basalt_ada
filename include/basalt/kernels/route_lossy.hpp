// include/basalt/kernels/route_lossy.hpp - the opt-in routing changes that trade accuracy for fewer missed experts
// (--route-tail-skip, --route-prior; basalt/model/route_flags.hpp): which experts the GPUs hold, and the tail skip's rule.
//
// Both change the output, so a model applies them to its decode windows only.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define ROUTE_LOSSY_HD __host__ __device__
#else
#define ROUTE_LOSSY_HD
#endif

namespace basalt::kernels {

/// Sentinel values inside a residency table (non-negative = GPU slot).
constexpr int32_t kResidentDisk = -1;
constexpr int32_t kResidentRam = -2;

/// One layer's residency tables, one per GPU tier ([n_expert]: the expert's slot >= 0, kResidentRam in host RAM,
/// or kResidentDisk when only the file holds it). A GPU holds an expert when any table has a non-negative slot.
struct ResidentTabs {
    static constexpr int kMax = 4;
    const int32_t* t[kMax] = {};
    int n = 0;
    bool has_ram = false;   ///< true when tables distinguish kResidentRam from kResidentDisk
    void add(const int32_t* tab) { if (tab != nullptr && n < kMax) t[n++] = tab; }
    ROUTE_LOSSY_HD bool held(int32_t e) const {
        bool in = false;
        for (int q = 0; q < n; ++q) in |= t[q][e] >= 0;
        return in;
    }
    ROUTE_LOSSY_HD bool in_ram(int32_t e) const {
        if (!has_ram || held(e)) return false;
        bool in = false;
        for (int q = 0; q < n; ++q) in |= t[q][e] == kResidentRam;
        return in;
    }
    ROUTE_LOSSY_HD bool on_disk(int32_t e) const {
        return n > 0 && has_ram && !held(e) && !in_ram(e);
    }
};

/// Negative expert IDs written by route_tail_skip / route_skip_tiered:
/// -1 is a plain dropped entry; -(e + 2) drops expert `e` for this window while telling the tier to consider warming `e`
/// into RAM asynchronously on repeat misses. Only -1 and in-range encoded warm drops (when ssd_warm is on) are valid
/// drops; any other negative value (such as a pending-ID sentinel) remains an error.
ROUTE_LOSSY_HD inline int32_t encode_ssd_warm_drop(int32_t e) { return -(e + 2); }
ROUTE_LOSSY_HD inline int32_t decode_ssd_warm_drop(int32_t id, int32_t n_expert) {
    if (id > -2) return -1;
    const int64_t e = -(int64_t) id - 2;
    return e >= 0 && e < (int64_t) n_expert ? (int32_t) e : -1;
}
ROUTE_LOSSY_HD inline bool is_dropped_id(int32_t id, int32_t n_expert, bool ssd_warm) {
    return id == -1 || (ssd_warm && decode_ssd_warm_drop(id, n_expert) >= 0);
}

struct RouteSkipArgs {
    int rank = 0;             ///< --route-tail-skip R (0 = off; 1..k-1)
    float ssd_thresh = 0.0f;  ///< --route-ssd-skip (0 = off; (0, 1): drop SSD entries with rank >= 1 and norm weight < thresh)
    float ram_thresh = 0.0f;  ///< --route-ram-skip (0 = off; (0, 1): drop RAM entries with rank >= 1 and norm weight < thresh)
    bool ssd_warm = false;    ///< --route-ssd-warm: encode dropped SSD expert id as -(e + 2)
    bool active() const { return rank > 0 || ssd_thresh > 0.0f || ram_thresh > 0.0f; }
};

/// The most window entries (tokens x k) one route_tail_skip call takes by default.
constexpr int kRouteTailSkipMax = 128;
/// The widest batch window a caller may ask for with max_entries (up to 64 rows x 8 experts, or 32 x 16).
constexpr int kRouteTailSkipWide = 512;

/// The rank (0-based) of entry i by router weight among its token's k entries: the heavier first, a tie to the lower slot.
ROUTE_LOSSY_HD inline int route_weight_rank(const float* w, int i, int k) {
    const float wi = w[i];
    const int base = i - i % k;
    int rank = 0;
    for (int j = 0; j < k; ++j) {
        const float wj = w[base + j];
        rank += wj > wi || (wj == wi && base + j < i);
    }
    return rank;
}

/// The normalized weight share of entry i within its token's k entries, in [0, 1].
ROUTE_LOSSY_HD inline float route_weight_share(const float* w, int i, int k) {
    const int base = i - i % k;
    float sum = 0.0f;
    for (int j = 0; j < k; ++j) sum += w[base + j];
    return sum > 0.0f ? w[i] / sum : 0.0f;
}

/// Whether entry i is dropped: its expert `miss`es every GPU and every entry of the window naming that expert is
/// eligible to drop (`droppable[j]`).
ROUTE_LOSSY_HD inline bool route_tail_drop(const int32_t* ids, const uint8_t* tail, int n, int i, bool miss) {
    bool drop = miss;
    for (int j = 0; drop && j < n; ++j)
        if (ids[j] == ids[i] && !tail[j]) drop = false;
    return drop;
}

/// --route-tail-skip: an entry whose expert no GPU holds and that every entry naming that expert ranks `rank` or lower by
/// router weight in its token (0-based, of k) gets id -1 and weight 0; the other weights are kept. n_entries <= max_entries;
/// rank outside 1..k-1 leaves the window as it is.
/// counts (device, optional, 3 elements): [0] entries, [1] entries no GPU holds, [2] entries dropped (added to).
void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream, int max_entries = kRouteTailSkipMax);

/// Tier-aware skip combining --route-tail-skip, --route-ssd-skip, --route-ram-skip and --route-ssd-warm.
/// Never drops rank 0 (a token's heaviest expert) or GPU-held experts. Keeps an expert for all window entries naming it
/// if any entry naming it is not droppable.
/// counts (device, optional, 8 elements): [0..2] as route_tail_skip; [6] SSD entries seen, [7] SSD entries dropped.
void route_skip_tiered(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k,
                       const RouteSkipArgs& args, int n_expert, unsigned long long* counts, void* stream,
                       int max_entries = kRouteTailSkipMax);

}  // namespace basalt::kernels
