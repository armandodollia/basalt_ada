#pragma once
// src/models/qwen4exp/load/lora.hpp - --lora: merge a PEFT-style LoRA safetensors file into the pack's int8-row
// dense projections at start.  The conventions it reproduces are the converter's (tools/convert i8_quantize and
// model_sections gdn_index); see lora.cpp for which and why, and lora_internal.hpp for the arithmetic this header's
// function is built from.
#include <string>

namespace basalt::core {
struct ModelGeometry;
class WeightTable;
}  // namespace basalt::core

namespace basalt::models::qwen4exp {

/// Merge `path` into the weight table's int8 projections in place, on the device the copies were placed on.
/// False with a named reason in `err`: an unreadable file, metadata without rank/alpha (in the safetensors header or
/// an adapter_config.json beside it), a module v1 does not merge, a shape or GDN geometry that disagrees with the
/// pack, or a target the pack does not serve from an int8 copy.
///
/// The check runs per tensor BEFORE any bytes move for THAT tensor, but the writes are per tensor too: a failure on
/// a later pair leaves the earlier ones merged.  Nothing is silently half-applied to inference - the caller aborts
/// the start when this returns false (weights.cpp) - so the partial state never serves a request; it only means the
/// error names the first refusal, not an untouched table.
bool apply_lora(const std::string& path, basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g,
                std::string& err);

}  // namespace basalt::models::qwen4exp