#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::loop {

struct LoopAdapterPlan {
    int extra_gdn_layers = 0;
    int extra_qsa_layers = 0;
    uint64_t checkpoint_payload_bytes = 0;
};

inline constexpr char kLoopAdapterOption[] = "--loop-adapter";
inline constexpr char kLoopPassesOption[] = "--loop-passes";
inline constexpr int kDefaultLoopPasses = 2;

struct Tensor {
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct Checkpoint {
    std::string path;
    std::string config_path;
    int core_start = 0;
    int core_end = 0;
    int coda_layers = 0;
    int passes = 0;
    float lora_alpha = 0;
    bool per_pass_conditioning = false;
    std::map<std::string, Tensor> tensors;
    LoopAdapterPlan memory;

    bool read_tensor(const Tensor& tensor, std::vector<float>& values, std::string& err) const;
};

// Reads the v3 checkpoint index and sidecar without allocating tensor payloads.
bool read_checkpoint(const std::string& path, int passes, Checkpoint& checkpoint, std::string& err);

}  // namespace basalt::loop
