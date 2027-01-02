#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/program/options.hpp"
#include <optional>
#include <string>
#include <vector>

namespace basalt::core { struct Json; struct ModelSources; }
namespace basalt::models::qwen4exp { struct Options; }
namespace basalt::kernels { struct RopeScaling; struct SamplerParams; }

namespace basalt::models::qwen4exp::cli {

// The name of the engine's expert profile for a model (data/profiles/<key>.prof): "<architecture>-<block_count>x
// <expert_count>" from meta.gguf_kv; empty when the metadata does not say.
std::string profile_key(const basalt::core::Json& meta);

// The file names under data/profiles the engine ships for the pack `key` names; empty for any other pack.
std::vector<std::string> shipped_profiles(const std::string& key);

// The drafter a start takes from the pack's sections, --drafter and the cards' mode. `dmtp` and `block` are never both set;
// with neither the MTP drafts where the pack has one.
struct PackDrafter {
    bool has_mtp = false;
    bool dmtp = false;    // the MTP's first token, then the dmtp section's block
    bool block = false;   // the plain block drafter (dflash2)
};
PackDrafter pack_drafter(const Options& o, const basalt::core::ModelSources& srcs);

// The verify window of a start that names none. Where BASALT_CUDA_CC is below 90, a server fills the verifier's whole width
// from repeated text for a lone request: for Qwen4-35B-A3B alone (`key`: the pack's profile_key), with the block drafter
// over ranked experts (block_drafter) beside prompt lookup, on one card, with one slot, no adapter, no looped layers, the
// whole K/V in VRAM and an expert cache it sizes itself, which narrows the window again where some expert would be out of
// VRAM with the context full. Any other start keeps one glue tile.
int default_spec(const Options& o, bool block_drafter, const std::string& key);

// A lone request's windows may hold more than one segment's rows, filled from repeated text: the block drafter beside prompt
// lookup, on one card, the whole K/V in VRAM.
bool wide_lookup(const Options& o, bool block_drafter);
// The rows of the widest window a lone sequence runs, one graph a width: the verifier takes them and the memory terms charge
// them. A slot run without wide_lookup stays within one segment.
int solo_graph_rows(const Options& o, bool block_drafter);

// Resolve defaults after the model's sections and GPU roles are known (`key`: the pack's profile_key).
std::optional<int> resolve_model_options(Options& o, bool multi_gpu, const std::string& key);

// Supply the server's seed prompt and check the token input, PLE options and KV format.
std::optional<int> prepare_input_options(Options& o);

// The planner probes alternative formats without logging a CLI error for each one.
const char* kv_streaming_error(const std::string& kv, int64_t resident);
std::optional<int> validate_kv_streaming(const Options& o);
const char* kv_disk_error(const Options& o, bool split_mode);
std::optional<int> validate_kv_disk(const Options& o, bool split_mode);

// The verifier width when prompt lookup gives the MTP its own cap.
std::optional<int> lookup_window(const CommonOptions& o);

// The rows of the widest window one resolve runs for: the normalized width (lookup's bonus included) - a slot
// run's windows are segments, a solo run's the whole width (kernels::solo_window_rows). The streamed KV's
// resident minimum and --kv-disk's staging are sized from it.
int kv_stream_window_rows(const CommonOptions& o);

// --spec beyond the verify window's rows: no fused verify path can fill them. The CLI's rejection and the
// --gpu-plan planner's reason both state exactly this.
const char* spec_window_error(const CommonOptions& o);

// A start that turned its batch slots off after the sessions' streamed KV was sized: the page tables resolve the
// rows they were sized for, so --spec comes back to that width - never wider, for the tables are not rebuilt.
void narrow_kv_window_to_sessions(Options& o);

// Normalize the draft window options; returns whether serving uses one-token windows.
bool normalize_speculation_options(Options& o);

// Check CLI ranges and conflicts before allocating weights; seed the RoPE type for model resolution.
std::optional<int> validate_generation_options(const Options& o, bool multi_gpu);
basalt::kernels::SamplerParams sampling_options(const Options& o);

}  // namespace basalt::models::qwen4exp::cli
