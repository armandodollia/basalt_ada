#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "basalt/program/options.hpp"


namespace basalt::program::cli {

bool parse_i64_list(const char* text, std::vector<int64_t>& out, std::string& error);
std::optional<int> load_tokens_file(const char* path, std::vector<int64_t>& tokens);
/// --capture-manifest: JSON lines {"id", "tokens_file", "spans": [A0, A1, B0, B1], "close"} -> records (ids without quotes or backslashes)
std::optional<int> load_capture_manifest(const char* path, std::vector<CommonOptions::CaptureRecord>& out);
std::optional<int> load_spec_oracle(const std::string& path, std::vector<int64_t>& oracle);

}  // namespace basalt::program::cli
