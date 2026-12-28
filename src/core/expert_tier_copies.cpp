// src/core/expert_tier_copies.cpp - the expert copies on their way to and from the cards: the slot each one claims, its
// pieces on the bus, and its landing, which publishes it.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::took(cudaError_t e, const char* what) const {
    if (cuda_took(e)) return true;
    basalt::log::error(s_.area.c_str(), "tier %s: %s", what, cudaGetErrorString(e));
    return false;
}

cudaError_t ExpertTier::synchronize_card() const {
    const OnDevice on(device_);
    return on.status != cudaSuccess ? on.status : cudaDeviceSynchronize();
}

bool ExpertTier::landed(cudaError_t synced, const char* what) {
    if (took(synced, what)) return true;
    distrust_unlanded();
    if (!took(synchronize_card(), what)) tier_failed_ = true;
    return false;
}

// A failed wait says that something queued on the card did not land, not what, and the wait for the device behind it takes the
// error away from the later waits.
void ExpertTier::distrust_unlanded() {
    for (Pending& p : pending_) p.in_ok = p.out_ok = false;
    for (Queued& q : queue_) {
        if (q.off > 0) q.p.in_ok = false;
        if (q.off > 0 || q.home_off > 0) q.p.out_ok = false;
    }
    if (!bulk_pending_.empty() || !d2d_pending_.empty() || ext_zero_pending_) bulk_submit_failed_ = true;
    fetch_lost_ = true;
    std::fill(held_pub_.begin(), held_pub_.end(), kUnpublished);
    for (const bool staged : stage_in_flight_) tier_failed_ = tier_failed_ || staged;   // published as they were queued
}

bool ExpertTier::behind(cudaStream_t stream, cudaEvent_t ev, const char* what) {
    return took(cudaStreamWaitEvent(stream, ev, 0), what) || landed(cudaEventSynchronize(ev), what);
}

void ExpertTier::submit(cudaStream_t stream) const {
    if (const cudaError_t e = cudaStreamQuery(stream); e != cudaErrorNotReady) (void) took(e, "submit");
}

void ExpertTier::land_copy(Pending p) {
    // its event stands behind every copy issued for it, on whichever stream; what has none the host waited for
    if (!tier_failed_ && !landed(cudaEventSynchronize(events_[(size_t) p.event]), "land")) p.in_ok = p.out_ok = false;
    apply(p);
}

// A copy that failed is not published: the expert that came stays in RAM or the file, the one that left is in its slot
// still, or in the file.
void ExpertTier::apply(const Pending& p) {
    if (tier_failed_) return;
    const size_t base = (size_t) p.layer * n_expert_, in = base + p.expert;
    const bool home = home_slot(p.slot);
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
    if (p.kept) {
        owner_[(size_t) p.slot] = p.out;
        res_[base + p.out] = p.slot;
        if (home) spare_[(size_t) p.layer] = p.place;
        else vacate_ram(p.layer, p.place);
        return;
    }
    if (p.out >= 0 && p.out_ok) {
        ram_idx_[base + p.out] = p.place;
        demoted_ += !home;
    } else if (p.out >= 0 && on_file()) {
        vacate_ram(p.layer, p.place);
    } else if (p.out >= 0) {   // no other place holds it
        tier_failed_ = true;
        return;
    }
    if (p.in_ok) res_[in] = p.slot;
    else owner_[(size_t) p.slot] = -1;
    if (!home || (!p.in_ok && !on_file())) return;   // without the file RAM stays the place of a home that did not come
    if (p.out >= 0) {   // the home that came gives its RAM place up for the next one that leaves
        spare_[(size_t) p.layer] = ram_idx_[in];
        ram_idx_[in] = -1;
    } else if (p.in_ok) {
        vacate_ram(p.layer, ram_idx_[in]);
        ram_idx_[in] = -1;
    }
}

void ExpertTier::apply(const PeerMove& m) {
    if (tier_failed_) return;
    const size_t base = (size_t) m.layer * n_expert_;
    if (m.kept) {
        const auto lo = peer_owner_.begin() + (int64_t) m.layer * homes_.peer;
        *std::find(lo, lo + homes_.peer, m.in) = m.out;
        spare_[(size_t) m.layer] = m.place;
        return;
    }
    core::PeerExperts* p = peers_[(size_t) m.card].get();   // m.slot is that card's local slot
    p->admit(m.layer, m.out, -1);
    p->admit(m.layer, m.in, m.slot);
    ram_idx_[base + m.out] = m.place;
    spare_[(size_t) m.layer] = ram_idx_[base + m.in];
    ram_idx_[base + m.in] = -1;
}

// A layer's copies were claimed after its last lookup and before anything else reads its places: they land together,
// in the order they were claimed, before its next lookup.
void ExpertTier::land(int layer) {
    finish_bulk();
    if (tier_failed_) return;
    issue(layer, 0);
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
        if (const Pending p = pending_[i]; p.layer != layer) pending_[keep++] = p;
        else land_copy(p);
    }
    pending_.resize(keep);
    if (peer_moves_.empty()) return;
    std::string err;
    keep = 0;
    for (size_t i = 0; i < peer_moves_.size(); ++i) {
        const PeerMove m = peer_moves_[i];
        if (m.layer != layer) {
            peer_moves_[keep++] = m;
            continue;
        }
        if (!peers_[(size_t) m.card]->read_until(m.in_mark, err)) fail_peer(err);
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    finish_bulk();
    issue(-1, kAllPieces);
    for (const Pending& p : pending_) land_copy(p);
    pending_.clear();
    claims_ = 0;
    if (peer_moves_.empty()) return;
    std::string err;
    for (const auto& p : peers_)
        if (!p->read_wait(err)) fail_peer(err);
    for (const PeerMove& m : peer_moves_) apply(m);
    peer_moves_.clear();
}

void ExpertTier::settle() {
    drain_direct_pending();
    std::string err;
    if (!await_reads(err)) basalt::log::error(s_.area.c_str(), "%s", err.c_str());
    wait_stage_all();
    land_all();
    for (const auto& [name, st] : std::array<std::pair<const char*, cudaStream_t>, 3>{
             {{"settle copy", copy_stream_}, {"settle out", out_stream_}, {"settle fetch", fetch_stream_}}})
        (void) landed(cudaStreamSynchronize(st), name);
    if (!tier_failed_) fetch_reads_ram_ = false;
}

int32_t ExpertTier::oldest_slot(int layer, bool homes_too, uint64_t& best, uint64_t need_bytes) const {
    int32_t slot = -1;
    best = ~0ull;
    uint16_t best_looks = 0;
    uint64_t best_cap = ~0ull;
    bool best_empty = false;
    const size_t base = (size_t) layer * n_expert_;
    auto scan = [&](int64_t lo, int64_t n) {
        for (int64_t s = lo; s < lo + n; ++s) {
            if (busy_[(size_t) s]) continue;
            const uint64_t cap = slot_cap(layer, (int32_t) s);
            if (need_bytes > 0 && cap < need_bytes) continue;
            const int32_t o = owner_[(size_t) s];
            const bool empty = o < 0;
            const uint64_t st = empty ? 0 : stamp_[base + o];
            if (!looks_.empty()) {   // by use: an empty slot first (tightest fit), and an expert this very lookup uses stays
                if (!empty && st == tick_) continue;
                const uint16_t lk = empty ? 0 : looks_[base + o];
                bool take = false;
                if (slot < 0) take = true;
                else if (empty != best_empty) take = empty;
                else if (empty) take = cap < best_cap;
                else if (lk != best_looks) take = lk < best_looks;
                else if (lk == 0 && cap != best_cap) take = cap < best_cap;
                else if (st != best) take = st < best;
                else take = cap < best_cap;
                if (take) {
                    best = st;
                    best_looks = lk;
                    best_cap = cap;
                    best_empty = empty;
                    slot = (int32_t) s;
                }
                continue;
            }
            bool take = false;
            if (slot < 0) take = true;
            else if (empty != best_empty) take = empty;
            else if (empty) take = cap < best_cap;
            else if (st != best) take = st < best;
            else take = cap < best_cap;
            if (take) {
                best = st;
                best_cap = cap;
                best_empty = empty;
                slot = (int32_t) s;
            }
        }
    };
    if (homes_.main == 0 || (homes_too && (spare_[(size_t) layer] >= 0 || direct_vram_ssd_)))
        scan(base_lo_[(size_t) layer], live_n(layer));
    if (ext_per_layer_) scan(base_slots() + (int64_t) layer * ext_per_layer_, ext_per_layer_);
    if (slot < 0 && !looks_.empty()) best = tick_;
    return slot;
}

bool ExpertTier::move_to_peer(int layer, int e, const uint8_t* src) {
    if (homes_.peer == 0 || spare_[(size_t) layer] < 0) return false;
    const size_t base = (size_t) layer * n_expert_;
    int32_t slot = -1;
    uint64_t oldest = ~0ull;
    for (int64_t s = (int64_t) layer * homes_.peer; s < (int64_t) (layer + 1) * homes_.peer; ++s) {
        const uint64_t st = stamp_[base + peer_owner_[(size_t) s]];
        if (st != tick_ && st < oldest) {   // not in use by this very lookup
            oldest = st;
            slot = (int32_t) s;
        }
    }
    uint64_t on_main = ~0ull;
    oldest_slot(layer, /*homes_too=*/true, on_main);
    // the second card computes an expert ~3.6x slower than the main card: a promotion goes there only when what it
    // replaces has gone unused well longer than the main card's oldest
    if (slot < 0 || oldest + core::policy::kPeerMoveAge >= on_main) return false;
    const int32_t place = spare_[(size_t) layer];
    spare_[(size_t) layer] = -1;
    const uint64_t slot_stride = s_.layers[(size_t) layer].blob_bytes;
    const int32_t out_e = peer_owner_[(size_t) slot];
    const uint64_t in_bytes = blob_bytes_at(layer, e);
    const uint64_t out_bytes = out_e >= 0 ? blob_bytes_at(layer, out_e) : slot_stride;
    // `slot` is global (peer_owner_'s); the card is told its own number for it
    const int rank = (int) (slot - (int64_t) layer * homes_.peer);
    const int32_t local = peer_local_of(layer, rank);
    peer_moves_.push_back({layer, e, out_e, local, place, ram_[(size_t) layer] + (size_t) place * slot_stride, src,
                           in_bytes, out_bytes});
    peer_moves_.back().card = peer_card_of(layer, rank);
    peer_owner_[(size_t) slot] = e;
    ++promoted_;
    return true;
}

int32_t ExpertTier::claimable(int layer, int e, bool homes_too) {
    if (claims_ >= claim_cap_ || free_events_.empty()) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const int32_t slot = oldest_slot(layer, homes_too, best, blob_bytes_at(layer, e));
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    if (home_slot(slot) && spare_[(size_t) layer] < 0) return -1;   // compact RAM has no swap spare; homes stay pinned
    return slot;
}

void ExpertTier::take_slot(int layer, int e, int32_t slot) {
    const size_t base = (size_t) layer * n_expert_;
    if (const int32_t o = owner_[(size_t) slot]; o >= 0) res_[base + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[base + e] = tick_;
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
}

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, bool homes_too, const Lookup* lk) {
    const int32_t slot = claimable(layer, e, homes_too);
    if (slot < 0) return -1;
    const bool home = home_slot(slot);
    const int32_t o = owner_[(size_t) slot];
    const uint64_t out_bytes = o >= 0 ? blob_bytes_at(layer, o) : s_.layers[(size_t) layer].blob_bytes;
    const int ev = free_events_.back();
    take_slot(layer, e, slot);
    int32_t place = -1;
    if (home && o >= 0) {
        place = spare_[(size_t) layer];
        spare_[(size_t) layer] = -1;
    } else if (!home && lk && reclaim_ && o >= 0 && !pinned(layer, o)) {   // nothing but the file would have it
        place = take_ram_place(layer, out_bytes, lk->experts, lk->k, stamp_[(size_t) layer * n_expert_ + o]);
    }
    uint8_t* const out_to = place >= 0 ? ram_slot_ptr(layer, place) : nullptr;
    queue_.push_back({{layer, e, slot, ev, out_to ? o : -1, place}, const_cast<uint8_t*>(slot_ptr(slot)), src, out_to,
                      blob_bytes_at(layer, e), out_bytes});
    return slot;
}

int32_t ExpertTier::claim_now(int layer, int e, const uint8_t* src) {
    const int32_t slot = claimable(layer, e, /*homes_too=*/false);
    if (slot < 0) return -1;
    if (!took(cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(slot)), src, blob_bytes_at(layer, e), cudaMemcpyHostToDevice, fetch_stream_),
              "fetch copy"))
        return -1;   // nothing was written: the slot keeps its expert
    const int ev = free_events_.back();
    take_slot(layer, e, slot);
    pending_.push_back({layer, e, slot, ev});
    if (!took(cudaEventRecord(events_[(size_t) ev], fetch_stream_), "fetch event"))
        (void) landed(cudaStreamSynchronize(fetch_stream_), "fetch copy");
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = left && took(cudaEventRecord(gap_ev_, main), "gap event");
    if (left && !gap_marked_) (void) landed(cudaStreamSynchronize(main), "gap");
}

void ExpertTier::fail_peer(const std::string& why) {
    (void) cudaGetLastError();
    basalt::log::error(s_.area.c_str(), "tier second card: %s", why.c_str());
    tier_failed_ = true;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    const uint64_t P = core::policy::kPieceBytes;
    // the slot's bytes out first, then the incoming expert's in: the stream keeps the order
    const auto piece = [&](PeerMove& m) {
        if (m.out_off < m.out_bytes) {
            if (peers_[(size_t) m.card]->slot_out(m.slot, m.to, m.out_off, std::min(P, m.out_bytes - m.out_off))) {
                m.out_off += P;
            } else {
                m.kept = true;
                m.in_off = m.in_bytes;
            }
            return;
        }
        if (!peers_[(size_t) m.card]->slot_in(m.slot, m.from, m.in_off, std::min(P, m.in_bytes - m.in_off)))
            fail_peer("a copy in was refused behind the copy out of its slot");
        m.in_off += P;
        if (m.in_off >= m.in_bytes) m.in_mark = peers_[(size_t) m.card]->mark_in();   // that card's own mark
    };
    for (PeerMove& m : peer_moves_)
        if (m.layer == layer)
            while (m.in_off < m.in_bytes) piece(m);
    for (size_t i = 0; i < peer_moves_.size() && pieces > 0; ++i)
        for (PeerMove& m = peer_moves_[i]; m.in_off < m.in_bytes && pieces > 0; --pieces) piece(m);
}

void ExpertTier::issue(int layer, int pieces) {
    if (tier_failed_) return;
    if (gap_marked_) {
        (void) behind(copy_stream_, gap_ev_, "gap");
        (void) behind(out_stream_, gap_ev_, "gap");
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (m.card == (int) c) {
                    if (!peers_[c]->copies_after(gap_ev_)) fail_peer("the main card's work could not be waited for");
                    break;
                }
    }
    gap_marked_ = false;
    if (tier_failed_) return;
    // the second card's own bus: what one head leaves it (the rest at the window's end)
    if (!peer_moves_.empty()) issue_peer(layer, pieces == kAllPieces ? pieces : std::min(pieces, core::policy::kPeerGapPieces));
    if (queue_.empty()) return;
    const uint64_t P = core::policy::kPieceBytes;
    // A copy engine takes copies in the order they were queued, whatever their stream: a copy queued later (a layer's
    // bus fetch, a window's rows, the drafter's result) would wait for every piece queued before it. A small operation
    // between two pieces lets it go first, after one piece at most. What a promotion replaces goes out on a stream of its own, so
    // the pieces in do not wait for them, nor they for the copies in.
    const auto out = [&](Queued& q) {   // the expert q replaces, out to RAM, and the event behind it
        if (!q.home_to || q.home_off >= q.home_bytes) return;
        q.p.kept = !took(cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, q.home_bytes - q.home_off,
                                         cudaMemcpyDeviceToHost, out_stream_), "copy out");
        q.home_off = q.home_bytes;
        if (q.p.kept) return;
        (void) took(cudaMemsetAsync(q.dst, 0, 4, out_stream_), "copy spacer");   // out already; the pieces in overwrite it
        q.out_marked = took(cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_), "copy out event");
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0 || tier_failed_) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            // what reads and clears the slot is done before the copy in writes it
            if (!q.p.kept)
                q.p.out_ok = (q.out_marked ? behind(copy_stream_, out_events_[(size_t) q.p.event], "copy out")
                                           : landed(cudaStreamSynchronize(out_stream_), "copy out")) && q.p.out_ok;
            if (q.p.kept || tier_failed_) {
                q.off = q.bytes;
                pending_.push_back(q.p);
                return 0;
            }
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0) (void) took(cudaMemsetAsync(q.dst, 0, 4, copy_stream_), "copy spacer");   // the copy overwrites it
        q.p.in_ok = took(cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_), "copy in") &&
                    q.p.in_ok;
        q.off += len;
        if (q.off >= q.bytes) {
            if (!took(cudaEventRecord(events_[(size_t) q.p.event], copy_stream_), "copy in event") &&
                !landed(cudaStreamSynchronize(copy_stream_), "copy in"))
                q.p.in_ok = q.p.out_ok = false;
            pending_.push_back(q.p);
        }
        return n;
    };
    // the layer's own copies whole: its lookup is next
    for (Queued& q : queue_)
        if (q.p.layer == layer) drain(q, std::numeric_limits<int>::max());
    for (size_t i = 0; i < queue_.size() && pieces > 0; ++i) {
        if (queue_[i].off < queue_[i].bytes)   // the next home goes out while this promotion comes in
            for (size_t j = i + 1; j < queue_.size(); ++j)
                if (queue_[j].home_to && queue_[j].off == 0) {
                    out(queue_[j]);
                    break;
                }
        pieces -= drain(queue_[i], pieces);
    }
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const Queued& q) { return q.off >= q.bytes; }), queue_.end());
    submit(out_stream_);
    submit(copy_stream_);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.p.layer == layer;
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.in_bytes);
    if (!main && !far) return;
    if (far) {
        // A peer refill waiting for this merge can block the doorbell's input copy on the same copy engine.
        // Wait on the host so the peer can finish the visits the merge needs.
        (void) landed(cudaEventSynchronize(ev), "peer merge");
    } else {
        (void) behind(copy_stream_, ev, "layer end");
        (void) behind(out_stream_, ev, "layer end");
    }
    gap_marked_ = false;
    if (tier_failed_) return;
    if (far) issue_peer(layer, 0);
    if (!main) return;
    issue(layer, 0);
}

void ExpertTier::pump(int layer, int pieces) {
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

}  // namespace basalt::core
