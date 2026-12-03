// src/models/qwen4exp/plan/plan_main.cpp - the `basalt-plan` CLI: print the memory plan, or say why it does not close.
//
// The engine must adapt to the GPU it is running on, so the plan is computed from measured free VRAM and the
// requested context rather than configured by hand.  This tool is that computation on its own, which is what
// makes it testable without a GPU.
#include "basalt/models/qwen4exp/plan/plan.hpp"
#include "basalt/models/qwen4exp/loop/checkpoint.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "basalt/log.hpp"

int main(int argc, char** argv) {
    using namespace basalt::plan;
    using namespace basalt::loop;
    uint64_t ctx = 20480;
    uint64_t free_vram = 12ull * 1000 * 1000 * 1000; // a small card; overridden by --vram
    basalt::plan::Costs costs;
    bool state_given = false;
    std::string loop_adapter;
    int loop_passes = kDefaultLoopPasses;
    bool loop_passes_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](uint64_t& out) {
            if (i + 1 >= argc) {
                basalt::log::error("basalt", "%s needs a value", a.c_str());
                std::exit(2);
            }
            out = std::strtoull(argv[++i], nullptr, 10);
        };
        if (a == "--max-context")
            next(ctx);
        else if (a == "--vram")
            next(free_vram);
        else if (a == "--dense")
            next(costs.dense_bytes);
        else if (a == "--embd")
            next(costs.embd_bytes);
        else if (a == "--workspace")
            next(costs.workspace_bytes);
        else if (a == "--state") {
            next(costs.state_bytes);
            state_given = true;
        } else if (a == "--pool") {
            uint64_t v = 0;
            next(v);
            free_vram = v;
        } else if (a == kLoopAdapterOption) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                basalt::log::error("basalt-plan", "%s needs a checkpoint path", kLoopAdapterOption);
                return 2;
            }
            loop_adapter = argv[++i];
        } else if (a == kLoopPassesOption && i + 1 < argc) {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, loop_passes);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                basalt::log::error("basalt-plan", "%s needs an integer", kLoopPassesOption);
                return 2;
            }
            loop_passes_given = true;
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: basalt-plan [--max-context N] [--vram BYTES] [--dense B] [--embd B]\n"
                        "                   [--workspace B] [--state B] [--pool B]\n"
                        "                   [%s FILE [%s N]]\n"
                        "  estimates extra loop state for a v3 checkpoint and adjacent JSON sidecar.\n"
                        "  --state defaults to the geometry's own GDN recurrence + conv history, NOT to 0:\n"
                        "  a planner fed zero would silently plan without 117.7 MB (85 expert slots) of\n"
                        "  non-evictable state.\n", kLoopAdapterOption, kLoopPassesOption);
            return 0;
        } else {
            basalt::log::error("basalt", "unknown argument: %s", a.c_str());
            return 2;
        }
    }
    // DEFAULT THE STATE FROM THE GEOMETRY.  A `--state` that defaults to 0 and is never passed is not a
    // default, it is an omission - and this one was worth 85 cache slots of overcommit.
    Geometry geometry;
    const uint64_t base_state_bytes = state_bytes(geometry);
    if (!state_given) costs.state_bytes = base_state_bytes;
    if (loop_passes_given && loop_adapter.empty()) {
        basalt::log::error("basalt-plan", "%s requires %s", kLoopPassesOption, kLoopAdapterOption);
        return 2;
    }
    if (!loop_adapter.empty()) {
        Checkpoint checkpoint;
        std::string err;
        if (!read_checkpoint(loop_adapter, loop_passes, checkpoint, err)) {
            basalt::log::error("basalt-plan", "%s", err.c_str());
            return 1;
        }
        const auto& loop = checkpoint.memory;
        geometry.n_layers += loop.extra_gdn_layers + loop.extra_qsa_layers;
        geometry.n_qsa_layers += loop.extra_qsa_layers;
        costs.state_bytes += state_bytes(geometry) - base_state_bytes;
        std::printf("loop estimate, %d passes: %d extra GDN states, %d extra QSA caches\n"
                    "  checkpoint payload: %llu bytes (adapter GPU allocations and scratch excluded)\n",
                    loop_passes, loop.extra_gdn_layers, loop.extra_qsa_layers,
                    static_cast<unsigned long long>(loop.checkpoint_payload_bytes));
    }
    // The pool is what the KV cache and the expert cache share.  Derived from the card's free VRAM less the
    // resident dense weights; `--pool` overrides it for reproducing the standard-tier numbers exactly.
    const uint64_t pool = free_vram > costs.dense_bytes + costs.embd_bytes
                              ? free_vram - costs.dense_bytes - costs.embd_bytes
                              : 0;
    try {
        const basalt::plan::Plan p = basalt::plan::make_plan(ctx, geometry, costs,
                                                             pool ? pool : basalt::plan::vram_pool_bytes());
        std::printf("%s", basalt::plan::to_string(p).c_str());
        return 0;
    } catch (const basalt::plan::DoesNotClose& e) {
        basalt::log::error("basalt-plan", "%s", e.what());
        return 1;
    }
}
