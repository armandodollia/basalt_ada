#pragma once

#include <cstdint>
#include <string>

namespace basalt::plan {

struct LoopAdapterPlan {
    int extra_gdn_layers = 0;
    int extra_qsa_layers = 0;
    uint64_t checkpoint_payload_bytes = 0;
};

inline constexpr char kLoopAdapterOption[] = "--loop-adapter";
inline constexpr char kLoopPassesOption[] = "--loop-passes";
inline constexpr int kDefaultLoopPasses = 2;

// Reads the v3 checkpoint index and sidecar without allocating tensor payloads.
bool plan_loop_adapter(const std::string& path, int passes, LoopAdapterPlan& plan, std::string& err);

}  // namespace basalt::plan
