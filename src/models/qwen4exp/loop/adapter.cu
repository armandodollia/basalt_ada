#include "basalt/models/qwen4exp/loop/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

namespace basalt::loop {
namespace {

constexpr int kThreads = 256;
constexpr float kEpsilon = 1e-6f;

__global__ void normalize_streams(const float* input, const float* weights, float* output, float* rms, int width) {
    __shared__ float partial[kThreads];
    const int offset = blockIdx.x * width;
    float squares = 0;
    for (int i = threadIdx.x; i < width; i += kThreads) squares += input[offset + i] * input[offset + i];
    partial[threadIdx.x] = squares;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    const float mean = partial[0] / width + kEpsilon;
    if (rms && threadIdx.x == 0) rms[blockIdx.x] = sqrtf(mean);
    const float inverse = rsqrtf(mean);
    for (int i = threadIdx.x; i < width; i += kThreads)
        output[offset + i] = input[offset + i] * inverse * weights[offset + i];
}

__global__ void enter_workspace(const float* anchor, const float* normalized, const float* rms, const float* delta,
                                const float* state_gate, const float* mix_gate, float* residual, int size, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    residual[i] = anchor[i] + state_gate[i] * (normalized[i] * rms[i / width] - anchor[i]) + mix_gate[i] * delta[i];
}

__global__ void mix_workspace(float* residual, const float* delta, const float* gamma, const float* kappa, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    residual[i] = residual[i] + kappa[i] * residual[i] + gamma[i] * delta[i];
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("loop adapter cuBLAS status " + std::to_string(status));
}

struct Projection {
    float* a = nullptr;
    float* b = nullptr;
    int input = 0;
    int rank = 0;
    int output = 0;
};

struct Conditioning {
    float* first = nullptr;
    float* second = nullptr;
};

struct Workspace {
    Projection projection;
    float* norm = nullptr;
    std::vector<Conditioning> gates;
};

struct ProjectionShape {
    const char* name;
    int64_t input;
    int64_t output;
};

auto projection_shapes(const core::ModelGeometry& g) {
    return std::array{
        ProjectionShape{"linear_attn.in_proj_qkv", g.n_embd, g.ssm_conv_channels},
        ProjectionShape{"linear_attn.in_proj_z", g.n_embd, g.ssm_value_dim},
        ProjectionShape{"linear_attn.in_proj_a", g.n_embd, g.ssm_v_heads},
        ProjectionShape{"linear_attn.in_proj_b", g.n_embd, g.ssm_v_heads},
        ProjectionShape{"linear_attn.out_proj", g.ssm_value_dim, g.n_embd},
        ProjectionShape{"self_attn.q_proj", g.n_embd, g.n_head * 2 * g.head_dim},
        ProjectionShape{"self_attn.k_proj", g.n_embd, g.n_head_kv * g.head_dim},
        ProjectionShape{"self_attn.v_proj", g.n_embd, g.n_head_kv * g.head_dim},
        ProjectionShape{"self_attn.o_proj", g.n_head * g.head_dim, g.n_embd},
        ProjectionShape{"mlp.gate", g.n_embd, g.n_expert},
        ProjectionShape{"mlp.shared_expert.gate_proj", g.n_embd, g.n_ff},
        ProjectionShape{"mlp.shared_expert.up_proj", g.n_embd, g.n_ff},
        ProjectionShape{"mlp.shared_expert.down_proj", g.n_ff, g.n_embd},
    };
}

using LayerWeights = std::array<Projection, static_cast<size_t>(Target::SharedDown) + 1>;

const Tensor& tensor(const Checkpoint& checkpoint, const std::string& name) {
    auto found = checkpoint.tensors.find(name);
    if (found == checkpoint.tensors.end()) throw std::runtime_error("missing adapter tensor " + name);
    return found->second;
}

std::vector<float> read(const Checkpoint& checkpoint, const std::string& name, const std::vector<int64_t>& shape) {
    const Tensor& entry = tensor(checkpoint, name);
    if (entry.shape != shape) throw std::runtime_error("adapter tensor shape mismatch: " + name);
    std::vector<float> values;
    std::string err;
    if (!checkpoint.read_tensor(entry, values, err)) throw std::runtime_error(err);
    return values;
}

void condition(const Checkpoint& checkpoint, const std::string& name, int index, std::vector<float>& gate) {
    const auto& entry = tensor(checkpoint, name);
    const int64_t width = static_cast<int64_t>(gate.size());
    if (entry.shape.size() != 2 || entry.shape[1] != width || index >= entry.shape[0])
        throw std::runtime_error("adapter conditioning shape mismatch: " + name);
    const auto deltas = read(checkpoint, name, entry.shape);
    std::transform(gate.begin(), gate.end(), deltas.begin() + index * width, gate.begin(), std::plus<float>{});
}

}  // namespace

class Adapter::Weights {
public:
    ~Weights() {
        if (blas) cublasDestroy(blas);
        for (float* pointer : allocations) cudaFree(pointer);
    }

    float* allocate(size_t count) {
        float* pointer = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(float)));
        allocations.push_back(pointer);
        return pointer;
    }

    float* upload(const std::vector<float>& values) {
        float* pointer = allocate(values.size());
        check(cudaMemcpy(pointer, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
        return pointer;
    }

    Projection low_rank(const Checkpoint& checkpoint, const ProjectionShape& shape,
                        const std::string& first, const std::string& second, const std::vector<float>& scale) {
        const int rank = static_cast<int>(tensor(checkpoint, first).shape.at(0));
        auto a = read(checkpoint, first, {rank, shape.input});
        auto b = read(checkpoint, second, {shape.output, rank});
        if (!scale.empty()) {
            for (size_t i = 0; i < b.size(); ++i) b[i] *= scale[i % rank];
        }
        max_rank = std::max(max_rank, rank);
        return {upload(a), upload(b), static_cast<int>(shape.input), rank, static_cast<int>(shape.output)};
    }

    void projection_add(const Projection& projection, const float* input, float* output,
                        float accumulate, cudaStream_t stream) const {
        check(cublasSetStream(blas, stream));
        constexpr float one = 1;
        constexpr float zero = 0;
        check(cublasSgemv(blas, CUBLAS_OP_T, projection.input, projection.rank, &one,
                          projection.a, projection.input, input, 1, &zero, projected, 1));
        check(cublasSgemv(blas, CUBLAS_OP_T, projection.rank, projection.output, &one,
                          projection.b, projection.rank, projected, 1, &accumulate, output, 1));
    }

    Workspace workspace(const Checkpoint& checkpoint, const std::string& prefix) {
        Workspace block;
        if (prefix.empty()) {
            block.projection = low_rank(checkpoint, {"workspace_entry", 2 * size, size},
                                        "workspace_entry.entry_a", "workspace_entry.entry_b", {});
            block.norm = upload(read(checkpoint, "workspace_entry.norm_s.weight", {size}));
            anchor_norm = upload(read(checkpoint, "workspace_entry.norm_a.weight", {size}));
        } else {
            block.projection = low_rank(checkpoint, {"mixer", size, size}, prefix + "mix_a", prefix + "mix_b", {});
            block.norm = upload(read(checkpoint, prefix + "norm.weight", {size}));
        }
        for (int pass = 1; pass < checkpoint.passes; ++pass) {
            const int remaining = checkpoint.passes - pass - 1;
            auto first = read(checkpoint, prefix.empty() ? "workspace_entry.g_state_base" : prefix + "gamma", {size});
            auto second = read(checkpoint, prefix.empty() ? "workspace_entry.g_mix_base" : prefix + "delta_kappa", {size});
            if (checkpoint.per_pass_conditioning) {
                const std::string first_name = prefix.empty() ? "workspace_entry.g_state" : prefix + "gamma";
                const std::string second_name = prefix.empty() ? "workspace_entry.g_mix" : prefix + "dkappa";
                condition(checkpoint, first_name + "_pass", pass - 1, first);
                condition(checkpoint, first_name + "_rem", remaining, first);
                condition(checkpoint, second_name + "_pass", pass - 1, second);
                condition(checkpoint, second_name + "_rem", remaining, second);
            }
            if (prefix.empty())
                for (float& value : first) value = std::tanh(value);
            block.gates.push_back({upload(first), upload(second)});
        }
        return block;
    }

    void load_layer(const Checkpoint& checkpoint, const core::ModelGeometry& geometry, const std::string& prefix,
                    int layer, int pass, LayerWeights& output) {
        const auto shapes = projection_shapes(geometry);
        const bool attention = core::is_qsa_layer(geometry, layer);
        for (size_t index = 0; index < shapes.size(); ++index) {
            if (index < static_cast<size_t>(Target::Router) &&
                attention != (index >= static_cast<size_t>(Target::QsaQ))) continue;
            const auto& shape = shapes[index];
            const std::string name = prefix + shape.name;
            const auto& low = tensor(checkpoint, name + ".lora_a");
            if (low.shape.size() != 2 || low.shape[0] < 1 || low.shape[0] > shape.input)
                throw std::runtime_error("invalid adapter LoRA rank: " + name);
            const int rank = static_cast<int>(low.shape[0]);
            std::vector<float> scale(rank, 1.0f);
            if (pass && checkpoint.per_pass_conditioning) {
                condition(checkpoint, name + ".pass_delta", pass - 1, scale);
                condition(checkpoint, name + ".rem_delta", checkpoint.passes - pass - 1, scale);
            }
            for (float& value : scale) value *= checkpoint.lora_alpha / rank;
            output[index] = low_rank(checkpoint, shape, name + ".lora_a", name + ".lora_b", scale);
        }
    }

    void load(const Checkpoint& checkpoint, const core::ModelGeometry& geometry) {
        width = static_cast<int>(geometry.n_embd);
        streams = static_cast<int>(geometry.hc);
        size = width * streams;
        first = checkpoint.core_start;
        end = checkpoint.core_end;
        entry = workspace(checkpoint, {});
        for (int layer = first; layer < end; ++layer)
            mixers.push_back(workspace(checkpoint, "core_steps." + std::to_string(layer - first) + ".mixer."));
        core.resize(checkpoint.passes - 1, std::vector<LayerWeights>(end - first));
        for (int pass = 1; pass < checkpoint.passes; ++pass)
            for (int layer = first; layer < end; ++layer)
                load_layer(checkpoint, geometry, "core_steps." + std::to_string(layer - first) + ".layer.",
                           layer, pass, core[pass - 1][layer - first]);
        coda.resize(checkpoint.coda_layers);
        for (int index = 0; index < checkpoint.coda_layers; ++index)
            load_layer(checkpoint, geometry, "coda." + std::to_string(index) + ".", end + index, 0, coda[index]);
        anchor = allocate(size);
        previous = allocate(size);
        normalized = allocate(2 * size);
        rms = allocate(streams);
        delta = allocate(size);
        projected = allocate(max_rank);
        check(cublasCreate(&blas));
    }

    const LayerWeights* layer_at(int layer, int pass) const {
        if (pass && layer >= first && layer < end) return &core.at(pass - 1).at(layer - first);
        if (!pass && layer >= end && static_cast<size_t>(layer - end) < coda.size()) return &coda[layer - end];
        return nullptr;
    }

    std::vector<float*> allocations;
    cublasHandle_t blas = nullptr;
    Workspace entry;
    std::vector<Workspace> mixers;
    std::vector<std::vector<LayerWeights>> core;
    std::vector<LayerWeights> coda;
    float *anchor = nullptr, *previous = nullptr, *normalized = nullptr, *anchor_norm = nullptr;
    float *rms = nullptr, *delta = nullptr, *projected = nullptr;
    int size = 0, width = 0, streams = 0, max_rank = 0, first = 0, end = 0;
};

Adapter::Adapter() = default;
Adapter::~Adapter() = default;

bool Adapter::load(const Checkpoint& checkpoint, const core::ModelGeometry& geometry, std::string& err) {
    try {
        auto weights = std::make_unique<Weights>();
        weights->load(checkpoint, geometry);
        weights_ = std::move(weights);
        return true;
    } catch (const std::exception& failure) {
        err = failure.what();
        return false;
    }
}

void Adapter::save_anchor(const float* residual, void* stream) const {
    check(cudaMemcpyAsync(weights_->anchor, residual, weights_->size * sizeof(float),
                          cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

void Adapter::save_previous(const float* residual, void* stream) const {
    check(cudaMemcpyAsync(weights_->previous, residual, weights_->size * sizeof(float),
                          cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
}

void Adapter::enter_pass(float* residual, int pass, void* stream) const {
    const auto& weights = *weights_;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const Conditioning& gates = weights.entry.gates.at(pass - 1);
    normalize_streams<<<weights.streams, kThreads, 0, cuda_stream>>>(
        weights.previous, weights.entry.norm, weights.normalized, nullptr, weights.width);
    normalize_streams<<<weights.streams, kThreads, 0, cuda_stream>>>(
        weights.anchor, weights.anchor_norm, weights.normalized + weights.size, weights.rms, weights.width);
    weights.projection_add(weights.entry.projection, weights.normalized, weights.delta, 0, cuda_stream);
    enter_workspace<<<(weights.size + kThreads - 1) / kThreads, kThreads, 0, cuda_stream>>>(
        weights.anchor, weights.normalized, weights.rms, weights.delta, gates.first, gates.second,
        residual, weights.size, weights.width);
    check(cudaPeekAtLastError());
}

void Adapter::mix(float* residual, int pass, int step, void* stream) const {
    const auto& weights = *weights_;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const Workspace& mixer = weights.mixers.at(step);
    const Conditioning& gates = mixer.gates.at(pass - 1);
    normalize_streams<<<weights.streams, kThreads, 0, cuda_stream>>>(
        weights.previous, mixer.norm, weights.normalized, nullptr, weights.width);
    weights.projection_add(mixer.projection, weights.normalized, weights.delta, 0, cuda_stream);
    mix_workspace<<<(weights.size + kThreads - 1) / kThreads, kThreads, 0, cuda_stream>>>(
        residual, weights.delta, gates.first, gates.second, weights.size);
    check(cudaPeekAtLastError());
}

void Adapter::add(Target target, int layer, int pass, const float* input, float* output, void* stream) const {
    const auto* weights = weights_->layer_at(layer, pass);
    if (!weights) return;
    const auto& projection = (*weights)[static_cast<size_t>(target)];
    if (projection.rank)
        weights_->projection_add(projection, input, output, 1, static_cast<cudaStream_t>(stream));
}

}  // namespace basalt::loop
