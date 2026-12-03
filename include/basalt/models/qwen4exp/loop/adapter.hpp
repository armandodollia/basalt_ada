#pragma once

#include "basalt/models/qwen4exp/loop/checkpoint.hpp"

#include <memory>

namespace basalt::core { struct ModelGeometry; }

namespace basalt::loop {

enum class Target {
    GdnQkv, GdnZ, GdnAlpha, GdnBeta, GdnOut, QsaQ, QsaK, QsaV, QsaOut,
    Router, SharedGate, SharedUp, SharedDown
};

class Adapter {
public:
    Adapter();
    ~Adapter();
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;

    bool load(const Checkpoint& checkpoint, const core::ModelGeometry& geometry, std::string& err);
    void save_anchor(const float* residual, void* stream) const;
    void save_previous(const float* residual, void* stream) const;
    void enter_pass(float* residual, int pass, void* stream) const;
    void mix(float* residual, int pass, int step, void* stream) const;
    void add(Target target, int layer, int pass, const float* input, float* output, void* stream) const;

private:
    class Weights;
    std::unique_ptr<Weights> weights_;
};

struct Layer {
    const Adapter* adapter = nullptr;
    int layer = 0;
    int pass = 0;

    void add(Target target, const float* input, float* output, void* stream) const {
        if (adapter) adapter->add(target, layer, pass, input, output, stream);
    }
};

}  // namespace basalt::loop
