// tests/program/ngram_acceptance_test.cpp - Runtime::slot_window_end reports a verified n-gram lookup round to its
// pool even when the round runs in a concurrent group (the w.solo || !w.drafting guard skips only the timing feedback),
// keeps the n-gram source and grammar guards, and passes the verified draft count T - 1 (CPU only).
#include "slot_window.hpp"
#include "state.hpp"

#include "basalt/spec/ngram_pool.hpp"

#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct FakeSession final : basalt::model::ModelSession {
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result draft_end(int32_t*, float*, int, int& n, const DraftNeed&) override {
        n = 0;
        return {};
    }
};

struct TestRuntime final : Runtime {
    FakeSession sess{};

    TestRuntime(basalt::program::CommonOptions& opts, basalt::core::ModelFile& mf,
                std::string& err_s, const int64_t& nv,
                std::optional<basalt::program::grammar::PackVocab>& pv)
        : Runtime(opts, mf, err_s, nv, pv) {}
    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { return false; }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { return false; }
    void sleep_command(bool, std::string&, std::string&) override {}
    Flow run_request() override { return Flow::quit; }
    bool park_current(size_t, int64_t) override { return false; }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { return false; }
    int64_t slot_context(int) const override { return 4096; }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { return false; }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override {}
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { return sess; }
};

const int32_t kDoc[] = {1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3};

/// Runs one finished lookup window through Runtime::slot_window_end: `from_ng` picks the n-gram pool as the source,
/// `from_grammar` and `solo`/`drafting` set the guards under test. Returns whether the shared table still proposes.
bool run_window(TestRuntime& rt, bool from_ng, bool from_grammar, bool solo, bool drafting, int T, int a) {
    SlotWin w;
    w.T = T;
    w.a = a;
    w.from_sfx = true;
    w.from_ng = from_ng;
    w.from_grammar = from_grammar;
    w.solo = solo;
    w.drafting = drafting;
    w.emitted = true;   // the token line is not written here
    w.win.assign((size_t) T, 1);
    w.out.assign((size_t) T, 1);
    w.round0 = Clock::now();
    CHECK(rt.slot_window_end(0, w));
    int32_t out[8] = {};
    return rt.bs[0].ng != nullptr && rt.bs[0].ng->propose(8, out) == 8;
}

TestRuntime& make_runtime(TestRuntime& rt) {
    auto table = std::make_shared<basalt::spec::NgramTable>(1024);
    rt.bs[0].ng = std::make_unique<basalt::spec::NgramPool>(table, 3, 0, 8);
    rt.bs[0].ng->append(kDoc, (int) (sizeof kDoc / sizeof kDoc[0]));
    rt.bpolicy.emplace(8, 0.03, false, 1.0, false);
    rt.slot_sampling[0].greedy = true;
    rt.slot_sampling[0].temperature = 0.0f;
    return rt;
}

void test_concurrent_group_reports_acceptance() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);
    rt.slot_sampling.resize(1);
    make_runtime(rt);
    // a concurrent group's slot: w.solo false and w.drafting true, as batch_round sets them
    for (int i = 0; i < 4; ++i) CHECK(run_window(rt, true, false, false, true, 5, 0));
    bool alive = run_window(rt, true, false, false, true, 5, 0);
    CHECK(!alive);   // five low concurrent rounds empty the shared table
    rt.bs[0].ng->append(kDoc, (int) (sizeof kDoc / sizeof kDoc[0]));
    // four low rounds build a nonzero streak (the table survives), then a good concurrent round breaks it
    for (int i = 0; i < 4; ++i) CHECK(run_window(rt, true, false, false, true, 5, 0));
    CHECK(run_window(rt, true, false, false, true, 5, 4));
    // the broken streak starts over: four low rounds survive, a fifth clears it
    for (int i = 0; i < 4; ++i) CHECK(run_window(rt, true, false, false, true, 5, 0));
    // a window that was not an n-gram lookup never touches the streak
    for (int i = 0; i < 6; ++i) CHECK(run_window(rt, false, false, false, true, 5, 0));
    // a grammar-modified window is not a pure lookup round either
    for (int i = 0; i < 6; ++i) CHECK(run_window(rt, true, true, false, true, 5, 0));
    CHECK(!run_window(rt, true, false, false, true, 5, 0));   // the fifth low round still clears it
}

void test_count_is_the_verified_drafts() {
    basalt::program::CommonOptions opts{};
    basalt::core::ModelFile model_file{};
    std::string err_s{};
    int64_t nv = 0;
    std::optional<basalt::program::grammar::PackVocab> pv{};
    TestRuntime rt(opts, model_file, err_s, nv, pv);
    rt.bs.resize(1);
    rt.slot_sampling.resize(1);
    make_runtime(rt);
    // T = 5, a = 1: one draft of four accepted (1/4 = 0.25) is not low, so the table survives; passing T instead of
    // T - 1 would give 1/5 = 0.20 and five rounds would clear the table
    for (int i = 0; i < 6; ++i) CHECK(run_window(rt, true, false, false, true, 5, 1));
    // T = 5 proves four drafts: a = 0 is a low round, five of them clear the table
    for (int i = 0; i < 4; ++i) CHECK(run_window(rt, true, false, false, true, 5, 0));
    CHECK(!run_window(rt, true, false, false, true, 5, 0));
}

}  // namespace

int main() {
    test_concurrent_group_reports_acceptance();
    test_count_is_the_verified_drafts();
    if (g_fail) return 1;
    std::printf("ngram_acceptance_test: ok\n");
    return 0;
}
