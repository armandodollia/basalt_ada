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
    bool reserve_rows(int rows, std::string& err);
    void save_anchor(const float* residual, void* stream, int rows = 1) const;
    void save_previous(const float* residual, void* stream, int rows = 1) const;
    void enter_pass(float* residual, int pass, void* stream, int rows = 1) const;
    void mix(float* residual, int pass, int step, void* stream, int rows = 1) const;
    void add(Target target, int layer, int pass, const float* input, float* output, void* stream) const;
    void add_rows(Target target, int layer, int pass, const float* input, float* output, int rows,
                  int output_stride, void* stream) const;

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

    void add_rows(Target target, const float* input, float* output, int rows, void* stream,
                  int stride = 0) const {
        if (adapter) adapter->add_rows(target, layer, pass, input, output, rows, stride, stream);
    }
};

struct Visit { int layer; int state_layer; int pass; };
std::vector<Visit> visits(int layers, const Checkpoint& checkpoint);
Layer layer_adapter(const Checkpoint& checkpoint, const Adapter* adapter, const Visit& visit);
void enter_layer(const Checkpoint& checkpoint, const Adapter* adapter, const Visit& visit,
                 float* residual, void* stream, int rows = 1);
void leave_layer(const Checkpoint& checkpoint, const Adapter* adapter, const Visit& visit,
                 const float* residual, void* stream, int rows = 1);

}  // namespace basalt::loop
