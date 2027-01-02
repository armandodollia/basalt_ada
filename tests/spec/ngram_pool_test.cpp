// tests/spec/ngram_pool_test.cpp - n-gram pool lookup proposer unit tests.
#include "basalt/spec/ngram_pool.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

using basalt::spec::NgramPool;
using basalt::spec::NgramTable;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::unique_ptr<NgramPool> make_pool(size_t entries, int n_match, int n_min, int n_max) {
    auto table = std::make_shared<NgramTable>(entries);
    return std::make_unique<NgramPool>(table, n_match, n_min, n_max);
}

void unit_tests() {
    {   // a repeated window proposes the tokens that followed it, chained up to n_max
        auto p = make_pool(1024, 3, 0, 8);
        const int32_t doc[] = {1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3};
        p->append(doc, (int) (sizeof doc / sizeof doc[0]));
        int32_t out[8] = {};
        const int k = p->propose(8, out);
        check(k == 8 && out[0] == 9 && out[1] == 1 && out[2] == 2 && out[3] == 3 && out[7] == 3,
              "a hit chains the tokens that followed the window");
        check(p->last_match() == 3, "the match reported is the key length");
        check(p->propose(4, out) == 4 && out[0] == 9 && p->propose(8, out) == 8 && out[7] == 3,
              "propose is idempotent and honours max_k");
        check(p->propose(1, out) == 1 && out[0] == 9, "a one-token request reads the first hit only");
        auto fresh = make_pool(1024, 3, 0, 8);
        const int32_t once[] = {1, 2, 3, 4};
        fresh->append(once, 4);
        check(fresh->propose(4, out) == 0 && fresh->last_match() == 0, "a history with no earlier window proposes nothing");
        auto short_hist = make_pool(64, 4, 0, 8);
        const int32_t few[] = {1, 2, 3};
        short_hist->append(few, 3);
        check(short_hist->propose(4, out) == 0, "a history under the key length proposes nothing");
    }
    {   // n_min discards a chain shorter than it; n_min 0 accepts from the first hit
        const int32_t doc[] = {1, 2, 3, 4, 1, 2, 3};
        const int n = (int) (sizeof doc / sizeof doc[0]);
        auto any = make_pool(1024, 3, 0, 1);   // n_max 1: every chain is one token
        any->append(doc, n);
        int32_t out[8] = {};
        check(any->propose(8, out) == 1 && out[0] == 4 && any->last_match() == 3, "a one-token chain is kept with n_min 0");
        auto one = make_pool(1024, 3, 1, 1);
        one->append(doc, n);
        check(one->propose(8, out) == 1 && out[0] == 4, "n_min 1 keeps a one-token chain");
        auto strict = make_pool(1024, 3, 2, 1);
        strict->append(doc, n);
        check(strict->propose(8, out) == 0 && strict->last_match() == 0, "a chain under n_min is discarded");
    }
    {   // n_max caps the chain the table is read for, max_k caps the output
        auto p = make_pool(64, 2, 0, 4);
        const int32_t doc[] = {1, 2, 1, 2, 1, 2, 1, 2};
        p->append(doc, 8);
        int32_t out[8] = {};
        check(p->propose(8, out) == 4 && out[0] == 1 && out[3] == 2, "the chain stops at n_max");
        check(p->propose(2, out) == 2, "max_k cuts a longer chain");
    }
    {   // occupancy above a quarter empties the shared table, so an old entry cannot be proposed
        auto p = make_pool(64, 2, 0, 4);
        const NgramTable& table = *p->table();
        size_t peak = 0, prev = 0;
        bool reset_seen = false;
        for (int32_t x = 1; x < 30; ++x) {
            p->append(x);
            if (table.used() < prev) reset_seen = true;
            prev = table.used();
            peak = std::max(peak, table.used());
            check((double) table.used() / (double) table.size() <= NgramTable::kOccLimit, "occupancy stays within the quarter");
        }
        check(reset_seen && peak == 16, "the table empties once more than a quarter of its slots hold an entry");
        int32_t out[4] = {};
        check(p->propose(4, out) == 0 && p->last_match() == 0, "a table emptied by occupancy proposes nothing");
    }
    {   // five consecutive rounds under a quarter accept empty the table; a good round breaks the streak
        auto p = make_pool(64, 3, 0, 8);
        const int32_t doc[] = {1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3};
        const int n = (int) (sizeof doc / sizeof doc[0]);
        int32_t out[8] = {};
        p->append(doc, n);
        check(p->propose(8, out) == 8, "a hit before the low streak");
        for (int i = 0; i < 4; ++i) p->note_acceptance(4, 0);
        check(p->propose(8, out) == 8, "four low rounds leave the table");
        p->note_acceptance(4, 0);
        check(p->propose(8, out) == 0 && p->last_match() == 0, "five low rounds empty the table");
        p->append(doc, n);
        check(p->propose(8, out) == 8, "the conversation's history feeds the table again");
        p->note_acceptance(4, 3);
        for (int i = 0; i < 4; ++i) p->note_acceptance(4, 0);
        check(p->propose(8, out) == 8, "a good round breaks the low streak");
        p->note_acceptance(4, 1);   // exactly a quarter is not low
        for (int i = 0; i < 4; ++i) p->note_acceptance(4, 0);
        check(p->propose(8, out) == 8, "a quarter-accept round is not low");
    }
    {   // a new conversation's sync starts its own streak: the earlier conversation's low rounds leave the table
        auto p = make_pool(64, 3, 0, 8);
        const int32_t doc[] = {1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3};
        int32_t out[8] = {};
        for (int i = 0; i < 4; ++i) p->note_acceptance(4, 0);
        p->sync(doc, sizeof doc / sizeof doc[0]);
        check(p->propose(8, out) == 8, "sync indexes the new conversation's history");
        p->note_acceptance(4, 0);
        check(p->propose(8, out) == 8, "the new conversation's first low round keeps the shared table");
        for (int i = 0; i < 4; ++i) p->note_acceptance(4, 0);
        check(p->propose(8, out) == 0 && p->last_match() == 0, "five low rounds of the new conversation empty the table");
    }
    {   // reset clears the conversation's window and match, the shared table stays
        auto p = make_pool(64, 2, 0, 4);
        const int32_t doc[] = {7, 8, 9, 10, 7, 8, 9, 10};
        p->append(doc, 8);
        int32_t out[4] = {};
        check(p->propose(4, out) == 4, "a hit before reset");
        const size_t used_before = p->table()->used();
        p->reset();
        check(p->propose(4, out) == 0 && p->last_match() == 0 && p->table()->used() == used_before,
              "reset forgets the window and the match, the shared table stays");
        p->append(doc[0]);
        check(p->propose(4, out) == 0, "a window shorter than the key proposes nothing");
    }
    {   // the table is shared: another conversation's window proposes from a pool whose own history lacks it
        auto table = std::make_shared<NgramTable>(1024);
        NgramPool a(table, 2, 0, 4), b(table, 2, 0, 4);
        const int32_t first[] = {1, 2, 3, 4, 5, 6};
        a.append(first, 6);
        const int32_t tail[] = {3, 4};
        b.append(tail, 2);
        int32_t out[4] = {};
        check(b.propose(4, out) == 2 && out[0] == 5 && out[1] == 6, "a shared table serves a window from another conversation");
        check(b.last_match() == 2, "the shared hit reports the key length");
    }
    {   // propose_after reads the proposal behind hypothetical extra tokens without mutating the history or the table
        auto p = make_pool(1024, 3, 0, 8);
        const int32_t doc[] = {1, 2, 3, 9, 1, 2, 3, 9, 1, 2, 3};
        p->append(doc, (int) (sizeof doc / sizeof doc[0]));
        const int32_t one[] = {9};
        int32_t out[8] = {};
        int match = 0;
        check(p->propose_after(one, 1, 8, out, &match) == 8 && out[0] == 1 && out[1] == 2 && match == 3,
              "propose_after reads the continuation behind the extra token");
        const size_t used_before = p->table()->used();
        check(p->propose(8, out) == 8 && out[0] == 9 && p->table()->used() == used_before,
              "propose_after leaves the history and the table alone");
        const int32_t off[] = {4};
        check(p->propose_after(off, 1, 8, out, &match) == 0 && match == 0,
              "propose_after proposes nothing behind an unseen window");
        auto short_hist = make_pool(64, 5, 0, 8);
        const int32_t few[] = {1, 2, 3};
        short_hist->append(few, 3);
        check(short_hist->propose_after(few, 1, 4, out, &match) == 0, "propose_after under the key length proposes nothing");
    }
    std::printf("ngram_pool unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int run_ngram_pool_test() {
    unit_tests();
    return g_fail ? 1 : 0;
}
