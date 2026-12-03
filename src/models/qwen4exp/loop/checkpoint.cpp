#include "basalt/models/qwen4exp/loop/checkpoint.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::loop {
namespace {

using core::FileRange;
using core::Json;

constexpr uint64_t kMaxHeaderBytes = 100'000'000;
constexpr uint64_t kMaxConfigBytes = 64 * 1024;
constexpr std::string_view kCheckpointExtension = ".safetensors";

bool read_json(const FileRange& file, Json& object, std::string& err) {
    std::vector<uint8_t> bytes;
    return core::read_range(file, bytes, err) &&
           core::parse_json(reinterpret_cast<const char*>(bytes.data()), bytes.size(), object, err);
}

bool is_integer(const Json* value, uint64_t low, uint64_t high) {
    return value && value->type == Json::Type::Int && !value->neg && value->u >= low && value->u <= high;
}

bool is_string(const Json* value, std::string_view expected) {
    return value && value->is_string() && value->s == expected;
}

bool read_loop_config(const FileRange& sidecar, Json& config, std::string& err) {
    const uint64_t size = sidecar.size();
    if (size == 0 || size > kMaxConfigBytes) {
        err = "missing or invalid adapter sidecar: " + sidecar.path;
        return false;
    }
    return read_json(FileRange(sidecar.path, 0, size), config, err);
}

bool read_checkpoint_header(const FileRange& file, Json& header, FileRange& payload, std::string& err) {
    std::array<uint8_t, sizeof(uint64_t)> length{};
    if (!core::read_range_at(file, 0, length.data(), length.size(), err)) return false;
    uint64_t header_bytes = 0;
    for (auto byte = length.rbegin(); byte != length.rend(); ++byte)
        header_bytes = (header_bytes << 8) | *byte;

    const uint64_t size = file.size();
    if (header_bytes == 0 || header_bytes > kMaxHeaderBytes || size < length.size() + header_bytes) {
        err = "invalid safetensors header length";
        return false;
    }
    payload = FileRange(file.path, length.size() + header_bytes, size - length.size() - header_bytes);
    return read_json(FileRange(file.path, length.size(), header_bytes), header, err);
}

bool read_tensor_range(const Json& tensor, uint64_t payload_bytes, std::pair<uint64_t, uint64_t>& range) {
    const Json* offsets = tensor.get("data_offsets");
    const Json* shape = tensor.get("shape");
    if (!is_string(tensor.get("dtype"), "F32") || !shape || !shape->is_array() ||
        shape->count != shape->items.size() || !offsets || !offsets->is_array() || offsets->count != 2 ||
        !is_integer(&offsets->items[0], 0, payload_bytes) ||
        !is_integer(&offsets->items[1], offsets->items[0].u, payload_bytes)) return false;

    range = {offsets->items[0].u, offsets->items[1].u};
    const uint64_t bytes = range.second - range.first;
    uint64_t elements = 1;
    for (const Json& extent : shape->items) {
        if (!is_integer(&extent, 1, bytes / sizeof(float) / elements)) return false;
        elements *= extent.u;
    }
    return bytes % sizeof(float) == 0 && elements == bytes / sizeof(float);
}

bool index_tensors(const Json& header, const FileRange& payload, std::map<std::string, Tensor>& tensors,
                   std::string& err) {
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& [name, tensor] : header.members) {
        if (name == "__metadata__") continue;  // The published checkpoint stores null here.
        std::pair<uint64_t, uint64_t> range;
        if (!read_tensor_range(tensor, payload.bytes, range)) {
            err = "invalid FP32 tensor range or shape: " + name;
            return false;
        }
        ranges.push_back(range);
        Tensor index;
        index.offset = payload.offset + range.first;
        index.bytes = range.second - range.first;
        for (const Json& dim : tensor.get("shape")->items) index.shape.push_back(dim.i64());
        tensors.emplace(name, std::move(index));
    }
    std::sort(ranges.begin(), ranges.end());
    uint64_t next = 0;
    for (const auto& [first, last] : ranges) {
        if (first != next) {
            err = "gap or overlap in adapter tensor ranges";
            return false;
        }
        next = last;
    }
    if (!ranges.empty() && next == payload.bytes) return true;
    err = "adapter tensor ranges do not cover the checkpoint payload";
    return false;
}

bool has_matrix(const Json& header, const std::string& name, uint64_t rows, uint64_t columns) {
    const Json* tensor = header.get(name);
    const Json* shape = tensor ? tensor->get("shape") : nullptr;
    return shape && shape->is_array() && shape->count == 2 &&
           is_integer(&shape->items[0], rows, rows) && is_integer(&shape->items[1], columns, columns);
}

bool validate_workspace(const Json& header, const Json& loop, uint64_t width, int core_layers, std::string& err) {
    const Json* entry_rank = loop.get("entry_rank");
    const Json* mixer_rank = loop.get("mixer_rank");
    if (!is_integer(entry_rank, 1, width) || !is_integer(mixer_rank, 1, width) ||
        !has_matrix(header, "workspace_entry.entry_a", entry_rank->u, 2 * width) ||
        !has_matrix(header, "workspace_entry.entry_b", width, entry_rank->u)) {
        err = "adapter workspace does not match the Flash-Next residual width";
        return false;
    }
    for (int step = 0; step < core_layers; ++step) {
        const std::string mixer = "core_steps." + std::to_string(step) + ".mixer.";
        if (!has_matrix(header, mixer + "mix_a", mixer_rank->u, width) ||
            !has_matrix(header, mixer + "mix_b", width, mixer_rank->u)) {
            err = "missing or incompatible cross-pass mixer at core step " + std::to_string(step);
            return false;
        }
    }
    return true;
}

}  // namespace

bool read_checkpoint(const std::string& path, int passes, Checkpoint& checkpoint, std::string& err) {
    if (!std::string_view(path).ends_with(kCheckpointExtension)) {
        err = "expected a .safetensors checkpoint";
        return false;
    }
    const std::string config_path = path.substr(0, path.size() - kCheckpointExtension.size()) + ".json";
    Json config;
    if (!read_loop_config(FileRange(config_path), config, err)) return false;
    const Json* loop = config.get("loop_config");
    if (!is_integer(config.get("version"), 3, 3) || !is_string(config.get("arch"), "qwen4_exp") ||
        !loop || !is_string(loop->get("mode"), "gated_workspace")) {
        err = "expected a v3 Flash-Next gated_workspace adapter";
        return false;
    }
    const core::ModelGeometry geometry;
    const Json* first = loop->get("core_start");
    const Json* end = loop->get("core_end");
    if (!is_integer(first, 0, geometry.n_layers - 1) || !is_integer(end, first->u + 1, geometry.n_layers)) {
        err = "adapter core range is outside the Flash-Next layers";
        return false;
    }
    const Json* maximum = loop->get("max_passes");
    if (!is_integer(maximum, 2, 8) || passes < 1 || static_cast<uint64_t>(passes) > maximum->u) {
        err = "loop passes are outside the checkpoint's supported range";
        return false;
    }

    const Json* coda = loop->get("coda_lora_layers");
    const Json* alpha = loop->get("lora_alpha");
    const Json* per_pass = loop->get("per_pass_conditioning");
    if (!is_integer(coda, 0, geometry.n_layers - end->u) || !alpha || !alpha->is_number() ||
        !std::isfinite(static_cast<float>(alpha->num())) || alpha->num() <= 0 ||
        !per_pass || per_pass->type != Json::Type::Bool) {
        err = "invalid adapter LoRA configuration";
        return false;
    }

    Checkpoint result;
    result.path = path;
    result.config_path = config_path;
    result.core_start = static_cast<int>(first->u);
    result.core_end = static_cast<int>(end->u);
    result.coda_layers = static_cast<int>(coda->u);
    result.passes = passes;
    result.lora_alpha = static_cast<float>(alpha->num());
    result.per_pass_conditioning = per_pass->b;
    Json header;
    FileRange payload;
    if (!read_checkpoint_header(FileRange(path), header, payload, err) ||
        !index_tensors(header, payload, result.tensors, err) ||
        !validate_workspace(header, *loop, geometry.hc_dim(), static_cast<int>(end->u - first->u), err)) return false;

    result.memory.checkpoint_payload_bytes = payload.bytes;
    for (uint64_t layer = first->u; layer < end->u; ++layer) {
        if (core::is_qsa_layer(geometry, static_cast<int64_t>(layer))) result.memory.extra_qsa_layers += passes - 1;
        else result.memory.extra_gdn_layers += passes - 1;
    }
    checkpoint = std::move(result);
    return true;
}

bool Checkpoint::read_tensor(const Tensor& tensor, std::vector<float>& values, std::string& err) const {
    values.resize(tensor.bytes / sizeof(float));
    return core::read_range_at(FileRange(path), tensor.offset, values.data(), tensor.bytes, err);
}

}  // namespace basalt::loop
