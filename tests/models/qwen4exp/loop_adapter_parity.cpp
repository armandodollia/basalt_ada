#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/loop/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using basalt::loop::Checkpoint;
using Row = std::vector<float>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

Row read(const Checkpoint& checkpoint, const std::string& name) {
    Row values;
    std::string err;
    if (!checkpoint.read_tensor(checkpoint.tensors.at(name), values, err)) throw std::runtime_error(err);
    return values;
}

Row project(const Row& input, const Row& weights) {
    Row result(weights.size() / input.size());
    for (size_t row = 0; row < result.size(); ++row) {
        double sum = 0;
        for (size_t column = 0; column < input.size(); ++column)
            sum += static_cast<double>(input[column]) * weights[row * input.size() + column];
        result[row] = static_cast<float>(sum);
    }
    return result;
}

Row conditioned(const Checkpoint& checkpoint, const std::string& base, const std::string& delta_prefix) {
    Row values = read(checkpoint, base);
    const Row pass = read(checkpoint, delta_prefix + "_pass");
    const Row remaining = read(checkpoint, delta_prefix + "_rem");
    for (size_t index = 0; index < values.size(); ++index) values[index] += pass[index] + remaining[index];
    return values;
}

Row normalized(const Row& input, const Row& gamma, int width, Row& scales) {
    Row result(input.size());
    for (size_t offset = 0; offset < input.size(); offset += width) {
        double squares = 0;
        for (int index = 0; index < width; ++index)
            squares += static_cast<double>(input[offset + index]) * input[offset + index];
        const double rms = std::sqrt(squares / width + 1e-6);
        scales.push_back(static_cast<float>(rms));
        for (int index = 0; index < width; ++index)
            result[offset + index] = static_cast<float>(input[offset + index] / rms * gamma[offset + index]);
    }
    return result;
}

Row workspace_reference(const Checkpoint& checkpoint, const Row& anchor, const Row& previous, int width) {
    const std::string key = "workspace_entry.";
    Row ignored, scales;
    Row input = normalized(previous, read(checkpoint, key + "norm_s.weight"), width, ignored);
    const Row second = normalized(anchor, read(checkpoint, key + "norm_a.weight"), width, scales);
    input.insert(input.end(), second.begin(), second.end());
    const Row delta = project(project(input, read(checkpoint, key + "entry_a")), read(checkpoint, key + "entry_b"));
    const Row state = conditioned(checkpoint, key + "g_state_base", key + "g_state");
    const Row mix = conditioned(checkpoint, key + "g_mix_base", key + "g_mix");
    Row output(anchor);
    for (size_t index = 0; index < anchor.size(); ++index)
        output[index] += std::tanh(state[index]) * (input[index] * scales[index / width] - anchor[index]) +
                         mix[index] * delta[index];
    return output;
}

Row mix_reference(const Checkpoint& checkpoint, Row residual, const Row& previous, int width) {
    const std::string key = "core_steps.0.mixer.";
    Row ignored;
    const Row input = normalized(previous, read(checkpoint, key + "norm.weight"), width, ignored);
    const Row delta = project(project(input, read(checkpoint, key + "mix_a")), read(checkpoint, key + "mix_b"));
    const Row gamma = conditioned(checkpoint, key + "gamma", key + "gamma");
    const Row kappa = conditioned(checkpoint, key + "delta_kappa", key + "dkappa");
    for (size_t index = 0; index < residual.size(); ++index)
        residual[index] += kappa[index] * residual[index] + gamma[index] * delta[index];
    return residual;
}

Row router_reference(const Checkpoint& checkpoint, const Row& input) {
    const std::string key = "core_steps.0.layer.mlp.gate.";
    Row low = project(input, read(checkpoint, key + "lora_a"));
    const Row pass = read(checkpoint, key + "pass_delta");
    const Row remaining = read(checkpoint, key + "rem_delta");
    for (size_t i = 0; i < low.size(); ++i)
        low[i] *= (1 + pass[i] + remaining[i]) * checkpoint.lora_alpha / low.size();
    return project(low, read(checkpoint, key + "lora_b"));
}

class DeviceRow {
public:
    explicit DeviceRow(const Row& input) : size_(input.size()) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), size_ * sizeof(float)));
        check(cudaMemcpy(data, input.data(), size_ * sizeof(float), cudaMemcpyHostToDevice));
    }
    ~DeviceRow() { cudaFree(data); }
    DeviceRow(const DeviceRow&) = delete;
    DeviceRow& operator=(const DeviceRow&) = delete;

    Row readback() const {
        Row copy(size_);
        check(cudaMemcpy(copy.data(), data, size_ * sizeof(float), cudaMemcpyDeviceToHost));
        return copy;
    }

    float* data = nullptr;
private:
    size_t size_;
};

void compare(const char* operation, const Row& expected, const Row& actual) {
    float absolute = 0, relative = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        if (!std::isfinite(actual[index])) throw std::runtime_error(std::string(operation) + " produced a nonfinite value");
        const float difference = std::abs(actual[index] - expected[index]);
        absolute = std::max(absolute, difference);
        relative = std::max(relative, difference / std::max(1e-3f, std::abs(expected[index])));
    }
    std::printf("%s absolute %.7g relative %.7g\n", operation, absolute, relative);
    if (absolute > 0.0005f || relative > 0.005f) throw std::runtime_error(std::string(operation) + " diverged");
}

void compare_rows(const Checkpoint& checkpoint, const basalt::core::ModelGeometry& geometry,
                  const basalt::loop::Adapter& adapter, int rows) {
    const int width = static_cast<int>(geometry.hc_dim());
    const int router_stride = static_cast<int>(geometry.n_expert + 3);
    Row anchor(rows * width), previous(rows * width);
    for (size_t index = 0; index < anchor.size(); ++index) {
        anchor[index] = std::sin(index * 0.5f);
        previous[index] = 2 * std::cos(index * 0.3f);
    }
    Row entered, mixed, router_inputs, router_expected;
    for (int row = 0; row < rows; ++row) {
        const Row a(anchor.begin() + row * width, anchor.begin() + (row + 1) * width);
        const Row p(previous.begin() + row * width, previous.begin() + (row + 1) * width);
        const Row e = workspace_reference(checkpoint, a, p, geometry.n_embd);
        const Row m = mix_reference(checkpoint, e, p, geometry.n_embd);
        entered.insert(entered.end(), e.begin(), e.end());
        mixed.insert(mixed.end(), m.begin(), m.end());
        const Row router_input(p.begin(), p.begin() + geometry.n_embd);
        const Row r = router_reference(checkpoint, router_input);
        router_inputs.insert(router_inputs.end(), router_input.begin(), router_input.end());
        router_expected.insert(router_expected.end(), r.begin(), r.end());
        router_expected.resize((row + 1) * router_stride);
    }
    DeviceRow residual(anchor), input(previous);
    adapter.save_anchor(residual.data, nullptr, rows);
    adapter.save_previous(input.data, nullptr, rows);
    adapter.enter_pass(residual.data, 1, nullptr, rows);
    compare("workspace entry", entered, residual.readback());
    adapter.mix(residual.data, 1, 0, nullptr, rows);
    compare("cross-pass mixer", mixed, residual.readback());
    DeviceRow router_input(router_inputs), router_result(Row(router_expected.size(), 0));
    adapter.add_rows(basalt::loop::Target::Router, checkpoint.core_start, 1, router_input.data,
                     router_result.data, rows, router_stride, nullptr);
    compare("strided router LoRA", router_expected, router_result.readback());
}

int run(const char* path) {
    const basalt::core::ModelGeometry geometry;
    Checkpoint checkpoint;
    std::string err;
    basalt::loop::Adapter adapter;
    constexpr int kBatchRows = 3;
    if (!basalt::loop::read_checkpoint(path, 2, checkpoint, err) || !adapter.load(checkpoint, geometry, err) ||
        !adapter.reserve_rows(kBatchRows, err)) throw std::runtime_error(err);
    for (int rows : {1, kBatchRows}) {
        std::printf("%d rows\n", rows);
        compare_rows(checkpoint, geometry, adapter, rows);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        return run(argv[1]);
    } catch (const std::exception& error) {
        std::printf("%s\n", error.what());
        return 1;
    }
}
