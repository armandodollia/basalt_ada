// src/core/expert_tier_copies.cpp - the expert copies on their way to and from the cards: the slot each one claims, its
// pieces on the bus, and its landing, which publishes it.
#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::apply(const Pending& p) {
    const size_t base = (size_t) p.layer * n_expert_, in = base + p.expert;
    const bool home = home_slot(p.slot);
    busy_[(size_t) p.slot] = 0;
    free_events_.push_back(p.event);
    // A copy that failed is not published: the expert that came is in RAM or the file, the one that left in the file.
    if (p.in_ok || (home && !on_file())) {
        res_[in] = p.slot;
    } else {
        cudaStreamSynchronize(copy_stream_);
        owner_[(size_t) p.slot] = -1;
    }
    if (home && p.out >= 0) {   // the home that came gives its RAM place up for the next one that leaves
        spare_[(size_t) p.layer] = ram_idx_[in];
        ram_idx_[in] = -1;
    } else if (home && res_[in] >= 0) {
        vacate_ram(p.layer, ram_idx_[in]);
        ram_idx_[in] = -1;
    }
    if (p.out < 0) return;
    if (p.out_ok || !on_file()) {
        ram_idx_[base + p.out] = p.place;
        demoted_ += !home;
    } else {
        cudaStreamSynchronize(out_stream_);
        vacate_ram(p.layer, p.place);
    }
}

void ExpertTier::apply(const PeerMove& m) {
    const size_t base = (size_t) m.layer * n_expert_;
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
        Pending p = pending_[i];
        if (p.layer != layer) {
            pending_[keep++] = p;
            continue;
        }
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier land layer %d sync: %s", layer, cudaGetErrorString(ce));
            p.in_ok = p.out_ok = false;
        }
        apply(p);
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
        peers_[(size_t) m.card]->read_until(m.in_mark, err);
        apply(m);
    }
    peer_moves_.resize(keep);
}

void ExpertTier::land_all() {
    finish_bulk();
    issue(-1, kAllPieces);
    for (Pending& p : pending_) {
        if (const cudaError_t ce = cudaEventSynchronize(events_[(size_t) p.event]); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier land_all layer %d sync: %s", p.layer, cudaGetErrorString(ce));
            p.in_ok = p.out_ok = false;
        }
        apply(p);
    }
    pending_.clear();
    claims_ = 0;
    if (peer_moves_.empty()) return;
    std::string err;
    for (const auto& p : peers_) p->read_wait(err);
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
             {{"copy", copy_stream_}, {"out", out_stream_}, {"fetch", fetch_stream_}}}) {
        if (const cudaError_t ce = cudaStreamSynchronize(st); ce != cudaSuccess)
            basalt::log::error(s_.area.c_str(), "tier settle %s sync: %s", name, cudaGetErrorString(ce));
    }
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

int32_t ExpertTier::claim(int layer, int e, const uint8_t* src, cudaStream_t stream, bool homes_too, bool whole, bool later,
                          const Lookup* lk) {
    if (claims_ >= claim_cap_ || free_events_.empty()) {
        ++dropped_;
        return -1;
    }
    uint64_t best = ~0ull;
    const uint64_t bytes = blob_bytes_at(layer, e);
    const int32_t slot = oldest_slot(layer, homes_too, best, bytes);
    if (slot < 0 || best == tick_) return -1;   // every fitting slot is in use by this very lookup
    const bool home = home_slot(slot);
    if (home && spare_[(size_t) layer] < 0) return -1;   // compact RAM has no swap spare; homes stay pinned
    const int32_t o = owner_[(size_t) slot];
    if (o >= 0) res_[(size_t) layer * n_expert_ + o] = -1;
    owner_[(size_t) slot] = e;
    busy_[(size_t) slot] = 1;
    stamp_[(size_t) layer * n_expert_ + e] = tick_;
    const uint64_t home_bytes = o >= 0 ? blob_bytes_at(layer, o) : s_.layers[(size_t) layer].blob_bytes;
    uint8_t* dst = const_cast<uint8_t*>(slot_ptr(slot));
    int32_t place = -1;
    const auto pieces = [&](uint8_t* to, const uint8_t* from, uint64_t len, cudaMemcpyKind kind) {
        const uint64_t piece = whole ? len : core::policy::kPieceBytes;
        for (uint64_t off = 0; off < len; off += piece)
            cudaMemcpyAsync(to + off, from + off, std::min(piece, len - off), kind, stream);
    };
    if (home && o >= 0) {   // the home's bytes first: the stream keeps the order
        place = spare_[(size_t) layer];
        spare_[(size_t) layer] = -1;
    } else if (!home && lk && reclaim_ && o >= 0 && !pinned(layer, o)) {   // nothing but the file would have it
        place = take_ram_place(layer, home_bytes, lk->experts, lk->k, stamp_[(size_t) layer * n_expert_ + o], /*copies=*/true);
    }
    uint8_t* const out_to = place >= 0 ? ram_slot_ptr(layer, place) : nullptr;
    const int ev = free_events_.back();
    free_events_.pop_back();
    ++promoted_;
    ++claims_;
    if (later) {
        queue_.push_back({{layer, e, slot, ev, out_to ? o : -1, place}, dst, src, out_to, bytes, home_bytes});
        return slot;
    }
    if (out_to) pieces(out_to, dst, home_bytes, cudaMemcpyDeviceToHost);
    pieces(dst, src, bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(events_[(size_t) ev], stream);
    pending_.push_back({layer, e, slot, ev, out_to ? o : -1, place});
    return slot;
}

void ExpertTier::mark_gap(cudaStream_t main) {
    bool left = !queue_.empty();
    for (const PeerMove& m : peer_moves_) left = left || m.in_off < m.in_bytes;
    gap_marked_ = left && cudaEventRecord(gap_ev_, main) == cudaSuccess;
}

void ExpertTier::issue_peer(int layer, int pieces) {
    const uint64_t P = core::policy::kPieceBytes;
    // the slot's bytes out first, then the incoming expert's in: the stream keeps the order
    const auto piece = [&](PeerMove& m) {
        if (m.out_off < m.out_bytes) {
            peers_[(size_t) m.card]->slot_out(m.slot, m.to, m.out_off, std::min(P, m.out_bytes - m.out_off));
            m.out_off += P;
            return;
        }
        peers_[(size_t) m.card]->slot_in(m.slot, m.from, m.in_off, std::min(P, m.in_bytes - m.in_off));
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
    if (gap_marked_) {
        cudaStreamWaitEvent(copy_stream_, gap_ev_, 0);
        cudaStreamWaitEvent(out_stream_, gap_ev_, 0);
        for (size_t c = 0; c < peers_.size(); ++c)   // every card with work queued waits for the gap (an event of any card is legal)
            for (const PeerMove& m : peer_moves_)
                if (m.card == (int) c) {
                    peers_[c]->copies_after(gap_ev_);
                    break;
                }
    }
    gap_marked_ = false;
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
        q.p.out_ok = cudaMemcpyAsync(q.home_to + q.home_off, q.dst + q.home_off, q.home_bytes - q.home_off, cudaMemcpyDeviceToHost,
                                     out_stream_) == cudaSuccess;
        cudaMemsetAsync(q.dst + q.home_off, 0, 4, out_stream_);   // out already; the pieces in overwrite it
        q.home_off = q.home_bytes;
        q.p.out_ok = cudaEventRecord(out_events_[(size_t) q.p.event], out_stream_) == cudaSuccess && q.p.out_ok;
    };
    // One copy per run of a promotion's pieces, so the bytes reach the slot in the same order and the same total, in one
    // transfer: a whole 12.58 MB expert goes over the bus faster than thirteen 1 MB pieces, and each piece was a call
    // and a 4-byte memset of its own. `budget` is the pieces this call may issue (the window's gap or all of them).
    const auto drain = [&](Queued& q, int budget) {
        if (q.off >= q.bytes || budget <= 0) return 0;
        if (q.home_to && q.off == 0) {
            out(q);
            q.p.out_ok = cudaStreamWaitEvent(copy_stream_, out_events_[(size_t) q.p.event], 0) == cudaSuccess && q.p.out_ok;
        }
        const uint64_t left = q.bytes - q.off;
        const int n = (int) std::min<uint64_t>((left + P - 1) / P, (uint64_t) budget);
        const uint64_t len = std::min<uint64_t>((uint64_t) n * P, left);
        if (q.off == 0) cudaMemsetAsync(q.dst, 0, 4, copy_stream_);   // the copy overwrites it
        q.p.in_ok = cudaMemcpyAsync(q.dst + q.off, q.src + q.off, len, cudaMemcpyHostToDevice, copy_stream_) == cudaSuccess &&
                    q.p.in_ok;
        q.off += len;
        if (q.off >= q.bytes) {
            q.p.in_ok = cudaEventRecord(events_[(size_t) q.p.event], copy_stream_) == cudaSuccess && q.p.in_ok;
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
    (void) cudaStreamQuery(out_stream_);   // submit the promotions' copies now, not at the next query
    (void) cudaStreamQuery(copy_stream_);
}

void ExpertTier::issue_after(int layer, cudaEvent_t ev) {
    bool main = false, far = false;
    for (const Queued& q : queue_) main = main || q.p.layer == layer;
    for (const PeerMove& m : peer_moves_) far = far || (m.layer == layer && m.in_off < m.in_bytes);
    if (!main && !far) return;
    if (far) {
        // A peer refill waiting for this merge can block the doorbell's input copy on the same copy engine.
        // Wait on the host so the peer can finish the visits the merge needs.
        if (const cudaError_t ce = cudaEventSynchronize(ev); ce != cudaSuccess) {
            basalt::log::error(s_.area.c_str(), "tier peer merge layer %d sync: %s", layer, cudaGetErrorString(ce));
            tier_failed_ = true;
            return;
        }
    } else {
        cudaStreamWaitEvent(copy_stream_, ev, 0);
        cudaStreamWaitEvent(out_stream_, ev, 0);
    }
    gap_marked_ = false;
    if (far) issue_peer(layer, 0);
    if (!main) return;
    issue(layer, 0);
}

void ExpertTier::pump(int layer, int pieces) {
    issue(layer, pieces);
    if (layer >= 0) land(layer);
}

}  // namespace basalt::core
