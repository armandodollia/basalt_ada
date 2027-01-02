// tests/models/qwen4exp/cli/default_spec_test.cpp - the verify window a start takes without --spec, and the one its plan
// names from the pack (CPU only, synthetic packs).
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/qwen4exp/cli/options.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using basalt::models::qwen4exp::Options;
using basalt::program::GpuMode;
namespace cli = basalt::models::qwen4exp::cli;
namespace fs = std::filesystem;

namespace {
/// A pack with these sections, a few bytes each, and these layer and expert counts: what the plan's window asks for.
void write_pack(const fs::path& path, const std::vector<std::string>& names, int layers, int experts) {
    const std::string meta = R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":)" +
                             std::to_string(layers) + R"(,"qwen4exp.expert_count":)" + std::to_string(experts) + R"(},"tensors":{}})";
    using namespace basalt::core;
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) names.size();
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string data = names[i] == "meta" ? meta : "synthetic";
        const uint64_t off = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), data.begin(), data.end());
        SectionEntry e{};
        std::memcpy(e.name, names[i].data(), names[i].size());
        e.offset = off;
        e.bytes = data.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
}
}  // namespace

int main() {
    constexpr int narrow = basalt::kernels::kGlueMaxT, wide = BASALT_CUDA_CC < 90 ? basalt::kernels::kVerifySegMaxT : narrow;
    int fail = 0;
    const auto expect = [&](int want, const char* label, const std::function<void(Options&)>& set, const char* key = "qwen4exp-40x256") {
        Options o;
        o.serve = true;
        o.dflash2 = "pack";
        o.expert_profile = "ranked";
        set(o);
        if (cli::resolve_model_options(o, false, key).has_value() || o.spec != want) {
            std::fprintf(stderr, "FAIL %s: --spec %d, expected %d\n", label, o.spec, want);
            ++fail;
        }
    };
    expect(wide, "block drafter, one card, one slot", [](Options&) {});
    expect(wide, "--max-running 1", [](Options& o) { o.max_running = 1; });
    expect(wide, "--expert-cache auto", [](Options& o) { o.expert_cache = -1; });
    expect(narrow, "another pack of the family", [](Options&) {}, "qwen4exp-48x512");
    expect(narrow, "a pack that names no counts", [](Options&) {}, "");
    expect(narrow, "a given expert cache", [](Options& o) { o.expert_cache = 5120; });
    expect(narrow, "no experts", [](Options& o) { o.expert_profile.clear(); });
    expect(narrow, "no server", [](Options& o) { o.serve = false; });
    expect(narrow, "the MTP drafter", [](Options& o) { o.dflash2.clear(); o.mtp = "pack"; });
    expect(narrow, "two slots", [](Options& o) { o.max_running = 2; });
    expect(narrow, "no prompt lookup", [](Options& o) { o.suffix_draft = 0; });
    expect(narrow, "a separate MTP cap", [](Options& o) { o.mtp_max_t = 4; });
    expect(narrow, "an adapter", [](Options& o) { o.adapters.emplace_back(); });
    expect(narrow, "the LPTune adapter", [](Options& o) { o.lptune = true; });
    expect(narrow, "looped layers", [](Options& o) { o.loop_path = "adapter"; });
    expect(narrow, "K/V resident in part", [](Options& o) { o.kv_resident = 32768; });
    expect(narrow, "K/V on disk", [](Options& o) { o.kv_disk = "dir"; });
    for (const GpuMode m : {GpuMode::Peer, GpuMode::Split, GpuMode::Tensor})
        expect(narrow, "a second card", [m](Options& o) { o.gpus.mode = m; });
    expect(0, "no drafter", [](Options& o) { o.dflash2.clear(); });
    expect(8, "--spec 8", [](Options& o) { o.spec_given = true; o.spec = 8; });
    expect(0, "--spec 0", [](Options& o) { o.spec_given = true; o.spec = 0; });

    // the rows the verifier takes from a lone sequence, which the memory terms charge a graph each
    const auto rows = [&](int want, const char* label, int slots, int spec, const std::function<void(Options&)>& set,
                          bool block = true) {
        Options o;
        o.batch = slots;
        o.spec = spec;
        set(o);
        if (const int got = cli::solo_graph_rows(o, block); got != want) {
            std::fprintf(stderr, "FAIL solo rows, %s: %d, expected %d\n", label, got, want);
            ++fail;
        }
    };
    for (const int slots : {0, 1, 2, 4}) {
        rows(8, "--spec 8", slots, 8, [](Options&) {});
        rows(24, "--spec 24 beside the block drafter", slots, 24, [](Options&) {});
        rows(32, "--spec 32 beside the block drafter", slots, 32, [](Options&) {});
        rows(slots > 1 ? 16 : 32, "another drafter", slots, 32, [](Options&) {}, false);
        rows(slots > 1 ? 16 : 32, "no prompt lookup", slots, 32, [](Options& o) { o.suffix_draft = 0; });
        rows(slots > 1 ? 16 : 32, "a second card", slots, 32, [](Options& o) { o.gpus.mode = GpuMode::Peer; });
        rows(slots > 1 ? 16 : 32, "K/V resident in part", slots, 32, [](Options& o) { o.kv_resident = 32768; });
    }

    // the drafter of a pack with all three (m: the MTP, d: its first token before the block, b: the block alone), by mode
    const auto drafter = [&](const char* name, const char* want, bool with_mtp = true, bool with_dmtp = true) {
        basalt::core::ModelSources srcs;
        srcs.dflash2.path = "pack";
        if (with_dmtp) srcs.dmtp.path = "pack";
        if (with_mtp) srcs.mtp_dense.path = srcs.mtp_dense_index.path = srcs.mtp_experts.path = "pack";
        const GpuMode modes[] = {GpuMode::One, GpuMode::Peer, GpuMode::Split, GpuMode::Tensor};
        for (int i = 0; i < 4; ++i) {
            Options o;
            o.drafter = name;
            o.gpus.mode = modes[i];
            const cli::PackDrafter d = cli::pack_drafter(o, srcs);
            const char got = d.dmtp && d.block ? '?' : d.dmtp ? 'd' : d.block ? 'b' : 'm';
            if (got != want[i] || d.has_mtp != with_mtp) {
                std::fprintf(stderr, "FAIL drafter \"%s\", mode %d: %c, expected %c\n", name, i, got, want[i]);
                ++fail;
            }
        }
    };
    drafter("", "ddbb");
    drafter("dmtp", "ddmm");
    drafter("dflash2", "bbbb");
    drafter("mtp", "mmmm");
    drafter("", "bbbb", true, false);
    drafter("", "bbbb", false, true);
    for (int gone = 0; gone < 3; ++gone) {   // an MTP is its three sections together
        basalt::core::ModelSources srcs;
        basalt::core::FileRange* const part[] = {&srcs.mtp_dense, &srcs.mtp_dense_index, &srcs.mtp_experts};
        for (int i = 0; i < 3; ++i)
            if (i != gone) part[i]->path = "pack";
        if (cli::pack_drafter(Options{}, srcs).has_mtp) {
            std::fprintf(stderr, "FAIL drafter: an MTP without its section %d\n", gone);
            ++fail;
        }
    }

    // the plan's window: the same choice from the pack's sections, --serve and the cards
    const fs::path dir = fs::temp_directory_path() /
                         ("basalt-default-spec-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const auto adapter = basalt::models::qwen4exp::make_adapter();
    const auto planned = [&](int want, const char* label, std::vector<std::string> sections, const std::function<void(Options&)>& set,
                             int layers = 40, int experts = 256) {
        sections.insert(sections.begin(), "meta");
        const fs::path pack = dir / "plan.basalt";
        write_pack(pack, sections, layers, experts);
        Options o;
        o.serve = true;
        o.model = pack.string();
        set(o);
        const int got = adapter->planned_spec(o);
        if (got != want) {
            std::fprintf(stderr, "FAIL plan, %s: %d, expected %d\n", label, got, want);
            ++fail;
        }
    };
    const std::vector<std::string> mtp = {"mtp/dense", "mtp/dense.index", "mtp/experts"};
    const auto with = [](std::vector<std::string> a, const std::vector<std::string>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const std::vector<std::string> both = with({"experts", "dflash2"}, mtp), all = with(both, {"dmtp"});
    planned(wide, "the block drafter", {"experts", "dflash2"}, [](Options&) {});
    planned(wide, "the block drafter beside an MTP", both, [](Options&) {});
    planned(narrow, "another pack of the family", both, [](Options&) {}, 48, 512);
    planned(narrow, "no server", both, [](Options& o) { o.serve = false; });
    planned(narrow, "cards in peer mode", both, [](Options& o) { o.gpus.mode = GpuMode::Peer; });
    planned(narrow, "--drafter mtp", both, [](Options& o) { o.drafter = "mtp"; });
    planned(narrow, "the MTP's first token before the block", all, [](Options&) {});
    planned(wide, "--drafter dflash2 with all three", all, [](Options& o) { o.drafter = "dflash2"; });
    planned(narrow, "no experts", {"dflash2"}, [](Options&) {});
    planned(narrow, "the MTP alone", with({"experts"}, mtp), [](Options&) {});
    planned(0, "no drafter", {"experts"}, [](Options&) {});
    planned(8, "--spec 8", both, [](Options& o) { o.spec_given = true; o.spec = 8; });
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    std::printf("default_spec_test: %s\n", fail ? "FAIL" : "OK");
    return fail ? 1 : 0;
}
