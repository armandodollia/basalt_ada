#include "tokens.hpp"

#include "basalt/log.hpp"

#include <charconv>
#include <fstream>
#include <iterator>
#include <sstream>

namespace basalt::program::cli {

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    std::string text(s);
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream input(text);
    std::string token;
    while (input >> token) {
        int32_t id = 0;
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}


std::optional<int> load_tokens_file(const char* path, std::vector<int64_t>& tokens) {
    std::ifstream input(path);
    if (!input) { basalt::log::error("basalt", "cannot open token file"); return 2; }
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (input.bad()) { basalt::log::error("basalt", "cannot read token file"); return 2; }
    std::string error;
    if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), tokens, error)) {
        basalt::log::error("basalt", "malformed token file: %s", error.c_str()); return 2;
    }
    return std::nullopt;
}

namespace {
// the value text after "key": in a one-line JSON object (no nested objects, ids without quotes/backslashes)
bool json_field(const std::string& line, const char* key, std::string& out) {
    const std::string k = std::string("\"") + key + "\"";
    size_t p = line.find(k);
    if (p == std::string::npos) return false;
    p = line.find(':', p + k.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size()) return false;
    size_t e;
    if (line[p] == '"') {
        std::string val;
        size_t i = p + 1;
        while (i < line.size() && line[i] != '"') {
            if (line[i] == '\\' && i + 1 < line.size()) {
                const char c = line[++i];
                if (c == '\\' || c == '"' || c == '/') val.push_back(c);
                else { val.push_back('\\'); val.push_back(c); }
            } else {
                val.push_back(line[i]);
            }
            ++i;
        }
        if (i >= line.size()) return false;
        out = std::move(val);
        return true;
    }
    if (line[p] == '[') { e = line.find(']', p); if (e == std::string::npos) return false; out = line.substr(p + 1, e - p - 1); return true; }
    e = line.find_first_of(",}", p);
    out = line.substr(p, e == std::string::npos ? std::string::npos : e - p);
    return true;
}
}  // namespace

std::optional<int> load_capture_manifest(const char* path, std::vector<CommonOptions::CaptureRecord>& out) {
    std::ifstream in(path);
    if (!in) { basalt::log::error("basalt", "cannot open --capture-manifest %s", path); return 2; }
    std::string line;
    size_t n = 0;
    while (std::getline(in, line)) {
        ++n;
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        CommonOptions::CaptureRecord r;
        std::string id, tf, sp, cl;
        if (!json_field(line, "id", id) || !json_field(line, "tokens_file", tf) || !json_field(line, "spans", sp) || id.empty() ||
            id.find('\\') != std::string::npos) {
            basalt::log::error("basalt", "--capture-manifest line %zu: needs id (no backslash), tokens_file and spans", n);
            return 2;
        }
        r.id = id;
        std::vector<int64_t> spans;
        std::string e;
        if (!parse_i64_list(sp.c_str(), spans, e) || spans.size() != 4) {
            basalt::log::error("basalt", "--capture-manifest line %zu: spans must be four integers", n);
            return 2;
        }
        for (int k = 0; k < 4; ++k) r.span[k] = spans[(size_t) k];
        r.close = json_field(line, "close", cl) && cl.find("true") != std::string::npos;
        if (const auto code = load_tokens_file(tf.c_str(), r.tokens)) return code;
        out.push_back(std::move(r));
    }
    if (out.empty()) { basalt::log::error("basalt", "--capture-manifest %s holds no records", path); return 2; }
    return std::nullopt;
}

std::optional<int> load_spec_oracle(const std::string& path, std::vector<int64_t>& oracle) {
    if (!path.empty()) {
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string e;
        if (!in || !parse_i64_list(text.c_str(), oracle, e)) {
            basalt::log::error("basalt generate", "cannot read --spec-oracle %s", path.c_str());
            return 2;
        }
    }
    return std::nullopt;
}

}  // namespace basalt::program::cli
