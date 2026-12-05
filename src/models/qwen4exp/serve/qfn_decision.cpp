#include "qfn_request.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include <numeric>

namespace basalt::models::qwen4exp::serve {
namespace {

constexpr int64_t kDecisionContext = 4096;
constexpr int64_t kCompactContext = 2048;
constexpr uint64_t kDecisionHeadroom = 384ull << 20;
constexpr int kDecisionSlots = 4;
constexpr int kWindowRows = basalt::kernels::kVerifyMaxT;

using basalt::program::serve::DecisionPoint;

struct ScorePath {
    std::vector<int32_t> tokens;
    std::vector<size_t> points;
};

// An ancestor's logits are already available in a descendant's window.
std::vector<ScorePath> score_paths(int32_t anchor, const std::vector<DecisionPoint>& points) {
    std::vector<size_t> order(points.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return points[a].suffix.size() > points[b].suffix.size();
    });
    std::vector<ScorePath> paths;
    for (size_t point : order) {
        const auto& suffix = points[point].suffix;
        auto path = std::find_if(paths.begin(), paths.end(), [&](const ScorePath& candidate) {
            return std::equal(suffix.begin(), suffix.end(), candidate.tokens.begin() + 1);
        });
        if (path == paths.end()) {
            ScorePath next{{anchor}, {point}};
            next.tokens.insert(next.tokens.end(), suffix.begin(), suffix.end());
            paths.push_back(std::move(next));
        } else {
            path->points.push_back(point);
        }
    }
    return paths;
}

struct PathCursor {
    const ScorePath* path = nullptr;
    int row = 0;
};

struct DecisionWindow {
    int32_t tokens[kWindowRows] = {};
    int slots[kWindowRows] = {}, lengths[kWindowRows] = {};
    int64_t positions[kWindowRows] = {};
    int segments = 0, rows = 0;
    bool continues = false;
    std::vector<std::pair<int, size_t>> scores;

    void add(int slot, PathCursor& cursor, int64_t start, int capacity,
             const std::vector<DecisionPoint>& points) {
        const auto& path = *cursor.path;
        const int length = std::min(capacity - rows, (int) path.tokens.size() - cursor.row);
        slots[segments] = slot;
        lengths[segments] = length;
        positions[segments++] = start + cursor.row;
        std::copy_n(path.tokens.begin() + cursor.row, length, tokens + rows);
        for (size_t point : path.points) {
            const int row = (int) points[point].suffix.size() - cursor.row;
            if (row >= 0 && row < length) scores.emplace_back(rows + row, point);
        }
        rows += length;
        cursor.row += length;
        if (cursor.row == (int) path.tokens.size()) cursor = {};
        else continues = true;
    }
};
}  // namespace

QfnRuntime::DecisionSlot::~DecisionSlot() {
    basalt::core::session_release(session);
    delete[] session.qsa_states;
    if (arena != nullptr) cudaFree(arena);
}

int64_t QfnRuntime::decision_context() const {
    if (!decision_slots.empty()) return decision_slots.front()->session.max_cells;
    if (o.batch > 0 || !stages.empty() || g.n_qsa_layers() == 0 || basalt::kernels::cvec().loaded()) return 0;
    const auto& qsa = ss.qsa_states[ss.qsa_primary()];
    if (qsa.kv_rot || qsa.kv_hybrid || qsa.kv_q4 || qsa.kv_mode > 1) return 0;
    return std::min(o.max_context, kDecisionContext);
}

bool QfnRuntime::init_decision_slots() {
    if (!decision_slots.empty()) return true;
    int64_t context = decision_context();
    size_t free = 0, total = 0;
    if (basalt::core::gpu_mem_info(&free, &total) != cudaSuccess || free <= kDecisionHeadroom)
        return false;
    const uint64_t budget = free - kDecisionHeadroom;
    auto slot_bytes = [&](int64_t cells) { return basalt::core::prompt_session_bytes(g, cells, ss.layer_lo, ss.layer_hi); };
    uint64_t bytes = slot_bytes(context);
    if (budget / bytes < 2 && context > kCompactContext) {
        context = kCompactContext;
        bytes = slot_bytes(context);
    }
    // Each segment can hold multiple forced rows. More sessions mostly spend VRAM which chat and the head need.
    const int count = (int) std::min<uint64_t>(std::min(ver.max_t(), kDecisionSlots), budget / bytes);
    if (count == 0) {
        basalt::log::warn("basalt decision", "branch state needs %.1f MiB, %.1f MiB available",
                         (double) bytes / 1048576.0, (double) budget / 1048576.0);
        return false;
    }

    std::vector<basalt::core::SessionState*> sessions;
    for (int i = 0; i < count; ++i) {
        auto slot = std::make_unique<DecisionSlot>();
        if (cudaMalloc(&slot->arena, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        // The verifier owns the layer scratch. Only the branch's persistent state needs its own allocation.
        basalt::core::prompt_session_carve(g, context, ss.k, slot->arena, slot->session, ss.layer_lo, ss.layer_hi);
        basalt::core::prompt_session_clear(slot->session, g, ver.stream());
        sessions.push_back(&slot->session);
        decision_slots.push_back(std::move(slot));
    }
    if (!sessions.empty() && cudaStreamSynchronize(ver.stream()) == cudaSuccess && ver.init_slots(sessions, err)) {
        basalt::log::info("basalt decision", "%zu branch sessions at %lld tokens, %.1f MiB of state",
                          sessions.size(), (long long) context, (double) (sessions.size() * bytes) / 1048576.0);
        return true;
    }
    if (!err.empty()) basalt::log::warn("basalt decision", "%s", err.c_str());
    decision_slots.clear();
    return false;
}

bool QfnRuntime::fork_decision_slot(DecisionSlot& slot, const std::vector<int32_t>& prompt) {
    const auto end = prompt.end() - 1;
    const int64_t start = (int64_t) (end - prompt.begin());
    const auto stream = ver.stream();
    if (start == 0) {
        basalt::core::prompt_session_clear(slot.session, g, stream);
    } else {
        const auto common = std::mismatch(prompt.begin(), end, slot.prefix.begin(), slot.prefix.end()).first;
        // Copy at least the last cell to refresh the indexer's mutable tail even when all prefix tokens match.
        const int64_t from = std::min<int64_t>(common - prompt.begin(), start - 1);
        const auto copy = [stream](void* to, const void* source, uint64_t bytes) {
            return cudaMemcpyAsync(to, source, (size_t) bytes, cudaMemcpyDefault, stream) == cudaSuccess;
        };
        if (!basalt::core::session_copy_state(slot.session, *rsp, g, ss.layer_lo, ss.layer_hi, from, start, copy, err)) {
            slot.prefix.clear();
            return false;
        }
    }
    slot.session.ple_prev[0] = start >= 2 ? prompt[(size_t) start - 2] : -1;
    slot.session.ple_prev[1] = start >= 1 ? prompt[(size_t) start - 1] : -1;
    slot.prefix.assign(prompt.begin(), end);
    return true;
}

Flow QfnRequest::decode_decision() {
    if (const Flow flow = decode_begin(); flow != Flow::proceed) return flow;
    d0 = Clock::now();
    seed_tiers();
    decode_stats_begin();
    finish = "length";
    if (cancelled || runtime_.halted()) {
        cancelled = true;
        finish = "cancel";
        return Flow::proceed;
    }
    consumed.assign(ids32.begin(), ids32.end() - 1);
    const bool initializing = runtime_.decision_slots.empty();
    const int64_t context = runtime_.init_decision_slots() ? runtime_.decision_context() : 0;
    if (initializing) std::printf("INFO decision_context=%lld\n", (long long) context);
    if (!decision_paths_fit(context)) {
        std::printf("SCORE_UNAVAILABLE\n");
        return Flow::proceed;
    }

    const auto paths = score_paths(ids32.back(), req_score_paths);
    std::vector<std::vector<float>> scores(req_score_paths.size());
    std::vector<float> logits((size_t) runtime_.n_vocab);
    PathCursor cursors[kWindowRows] = {};
    size_t next = 0;
    auto& ver = runtime_.ver;
    ver.set_batch_history(nullptr, 0);

    while (!runtime_.halted()) {
        DecisionWindow window;
        for (int slot = 0; slot < (int) runtime_.decision_slots.size() && window.rows < ver.max_t(); ++slot) {
            auto& cursor = cursors[slot];
            if (!cursor.path && next < paths.size()) {
                if (!runtime_.fork_decision_slot(*runtime_.decision_slots[slot], ids32)) break;
                cursor = {&paths[next++], 0};
            }
            if (cursor.path) window.add(slot, cursor, n - 1, ver.max_t(), req_score_paths);
        }
        if (!runtime_.err.empty()) break;
        if (window.rows == 0) {
            for (const auto& row : scores) {
                std::printf("SCORE");
                for (float logit : row) std::printf(" %.9g", (double) logit);
                std::printf("\n");
            }
            return Flow::proceed;
        }
        if (cudaStreamSynchronize(ver.stream()) != cudaSuccess) {
            runtime_.err = "decision: synchronizing the copied prefix failed";
            break;
        }
        runtime_.drive.d.layers = 0;
        runtime_.drive.d.experts = 0;
        runtime_.drive.d.failed = false;
        if (!ver.run_slot_segs(window.slots, window.lengths, window.segments, window.tokens, window.positions,
                              runtime_.win_pool_fn, runtime_.win_pool_user, nullptr, runtime_.err) ||
            runtime_.drive.d.failed)
            break;
        ++windows;
        for (const auto& [row, point] : window.scores) {
            if (!ver.copy_logits(row, logits.data())) {
                runtime_.err = "decision: the head logits read failed";
                break;
            }
            for (int64_t candidate : req_score_paths[point].candidates)
                scores[point].push_back(logits[(size_t) candidate]);
        }
        if (!runtime_.err.empty() || (window.continues && !ver.commit_slots(nullptr, runtime_.err))) break;
    }
    if (runtime_.halted() && runtime_.err.empty() && !runtime_.drive.d.failed) {
        cancelled = true;
        finish = "cancel";
        return Flow::proceed;
    }
    std::printf("ERR %s\n", runtime_.err.empty() ? "decision: the scoring window failed" : runtime_.err.c_str());
    return Flow::error;
}

}  // namespace basalt::models::qwen4exp::serve
