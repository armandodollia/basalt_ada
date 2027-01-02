// src/models/qwen4exp/load/late_bytes.cpp - the late allocations of a serve start (late_bytes.hpp).
#include "late_bytes.hpp"
#include "pin_plan.hpp"
#include "split_budget.hpp"
#include "tensor_budget.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "models/qwen4exp/serve/pool_floor_room.hpp"
#include "models/qwen4exp/serve/runtime_figures.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp::generate {

namespace {
/// The most a count of batch-window rows may take of the budget the start sets aside for their graphs.
constexpr int64_t kGraphBytesPerCount = 22ll << 20;

uint64_t solo_graphs(const LateAsk& a, int rows) {
    if (!a.serve || !a.one_card) return 0;
    return serve::solo_graph_bytes(std::min(rows, a.solo_rows)) +
           (a.slot0_is_solo ? serve::solo_graph_bytes(std::min(rows, serve::home_graph_rows(a.slots, a.solo_rows))) : 0);
}
}  // namespace

LateAsk::LateAsk(const Options& o, bool block_drafter) : solo_rows(cli::solo_graph_rows(o, block_drafter)), slots(o.batch) {}

uint64_t window_bytes(const LateAsk& a, int rows) {
    if (!a.serve) return 0;
    return basalt::core::Verifier::arena_bytes(*a.g, a.head, a.n_vocab, a.k, a.max_cells, rows) +
           basalt::core::Verifier::slots_arena_bytes(*a.g, a.k, a.window_slots, rows, a.gdn_fold);
}

uint64_t window_room(const LateAsk& a, int rows) { return window_bytes(a, rows) + solo_graphs(a, rows) - solo_graphs(a, 0); }

int64_t room_after_rows(const Options& o, uint64_t kv_unbacked, bool batch_kernels, uint64_t expert_bytes, uint64_t checkpoint,
                        uint64_t paged) {
    if (o.spec_given) return 0;
    const uint64_t grow = kv_unbacked > 0 ? kv_unbacked + serve::pool_graph_headroom(true, batch_kernels) : 0;
    const uint64_t copy = o.resident_cpu_experts && o.resident_pin ? expert_bytes : 0;
    // the start locks the pool in two parts, which may hold one checkpoint more than its count (checkpoint_topup)
    const uint64_t limit = (uint64_t) o.checkpoint_pool_mib << 20;
    const uint64_t pool = o.prompt_cache > 0 ? checkpoint_topup(0, checkpoint, limit, o.prompt_cache, o.batch) + checkpoint : 0;
    return (int64_t) (grow + basalt::core::pin_mapping_bytes(copy + pool) + paged + serve::kHomeSetPast);
}

uint64_t batch_graph_budget(int rows, int64_t left, bool batch_windows) {
    if (!batch_windows) return 0;
    const int64_t counts = basalt::core::Verifier::batch_graph_count(rows);
    return (uint64_t) std::max<int64_t>(0, std::min<int64_t>(left, counts * kGraphBytesPerCount));
}

LateBytes late_bytes(const LateAsk& a, int rows, uint64_t graph_budget, bool taken) {
    LateBytes b;
    b.pin_map = basalt::core::pin_mapping_bytes(a.pinned);
    if (!a.serve) return b;
    b.windows = rows > 0 ? window_bytes(a, rows) : 0;
    b.draft_bind = a.draft_bind;
    b.runtime = serve::kStartRuntimeBytes + a.peer_prompt;
    if (a.prompt_reads) b.first += serve::kPromptLateBytes;
    if (a.one_card) {
        b.hist = serve::kHistSlots * sizeof(int32_t);
        b.solo_graphs = solo_graphs(a, rows);
        b.first += basalt::kernels::sampler_wide_bytes((int) a.n_vocab);
    }
    if (a.mtp) b.draft_graphs = serve::kDraftGraphBytes;
    if (a.checkpoint_layers > 0)
        b.checkpoint = basalt::core::conversation_checkpoint_bytes(*a.g, 0, a.checkpoint_layers) + basalt::core::kRunningHeadBytes;
    b.batch_graphs = taken ? std::min<uint64_t>(graph_budget, (uint64_t) basalt::core::Verifier::batch_graph_count(rows) *
                                                                  serve::kBatchGraphBytes)
                           : graph_budget;
    return b;
}

uint64_t batch_first_bytes(bool slot_windows, int rows, uint64_t graph_budget, int batch, uint64_t ring_set, uint64_t gran) {
    if (batch < 2) return 0;
    uint64_t b = 0;
    const uint64_t graphs = (uint64_t) basalt::core::Verifier::batch_graph_count(rows) * (uint64_t) kBatchGraphReservePerCount;
    if (slot_windows && graphs > graph_budget) b += graphs - graph_budget;
    if (ring_set > 0) {
        gran = std::max<uint64_t>(gran, 1);
        b += (ring_set + gran - 1) / gran * gran * (uint64_t) (batch - 1);
    }
    return b;
}

uint64_t tensor_runtime_bytes(const LateAsk& a, int rows, uint64_t graphs, int batch, uint64_t ring_set,
                              uint64_t gran, int64_t room) {
    const auto late = late_bytes(a, rows, graphs, false);
    const bool windows = a.window_slots > 0;
    const uint64_t first = batch_first_bytes(windows, rows, graphs, batch, ring_set, gran);
    const uint64_t runtime = late.held() + late.first + first;
    const int64_t floor = (int64_t) batch_first_bytes(windows, rows, 0, batch, 0, 1);
    return runtime - tensor_graph_refund((int64_t) graphs, floor, (int64_t) runtime - room);
}

}  // namespace basalt::models::qwen4exp::generate
