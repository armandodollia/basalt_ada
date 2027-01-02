// include/basalt/spec/ngram_pool.hpp - the n-gram pool lookup proposer (no weights, no GPU).
//
// Port of llama.cpp's ngram-mod lookup (common/ngram-mod.*, common/speculative.cpp; ref ggml-org/llama.cpp#19164):
// every n_match-token window of the history maps to the token that followed it in one flat table of int32 entries (4M
// entries, 16 MiB of host RAM), hashed with an LCG over the window's tokens, with no collision resolution: a later add
// overwrites the slot. A proposal hashes the last n_match tokens of the conversation the same way and reads the table;
// every token found extends the window and is hashed again, chaining up to n_max tokens. A chain that stops under n_min
// tokens proposes nothing. The table is emptied when more than a quarter of its slots hold an entry, and after five
// consecutive rounds of a conversation whose drafts accepted under a quarter.
//
// The table is shared by every conversation a server serves (one NgramTable, one NgramPool per conversation): the table
// keeps the windows of all of them, while each pool proposes from its own rolling window, so a hit can also come from
// another conversation (a wrong proposal is verified away; it only costs the round). Where the suffix drafter searches
// the context for the longest exact repeat of its current suffix, the pool keeps the last token seen after each
// n_match-token window and chains them into a proposal of any length. The match reported for the draft policy is the key
// length: the evidence behind a hit is that the same n_match tokens occurred before, as the suffix drafter's match is
// the length of the repeated suffix.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::spec {

/// The shared per-slot table: int32 entries, -1 = empty (llama.cpp's common_ngram_mod).
class NgramTable {
public:
    static constexpr int32_t kEmpty = -1;
    static constexpr size_t kDefaultEntries = 1u << 22;   // 4M entries, 16 MiB as int32
    static constexpr double kOccLimit = 0.25;             // occupancy above this empties the table

    explicit NgramTable(size_t entries = kDefaultEntries);

    int32_t get(size_t index) const { return entries_[index]; }
    /// Store the token at `index`; once more than a quarter of the slots hold an entry, the whole table is emptied.
    void add(size_t index, int32_t token);
    void reset();
    size_t size() const { return entries_.size(); }
    size_t used() const { return used_; }
    size_t bytes() const { return entries_.size() * sizeof(int32_t); }

private:
    std::vector<int32_t> entries_;
    size_t used_ = 0;
};

class NgramPool {
public:
    static constexpr int kDefaultNMatch = 24;     // the window hashed as the key
    static constexpr int kDefaultNMin = 0;        // a chain shorter than this proposes nothing
    static constexpr int kDefaultNMax = 32;       // the most tokens a chain proposes
    static constexpr double kLowAccept = 0.25;    // acceptance fraction under this is a low round
    static constexpr int kLowRounds = 5;          // consecutive low rounds before the table empties

    /// `n_match`: key length in tokens (16 or more makes false hits rare); `n_min`: least tokens a chain must hold,
    /// 0 accepts a chain from its first hit; `n_max`: the most tokens a chain proposes.
    explicit NgramPool(std::shared_ptr<NgramTable> table, int n_match = kDefaultNMatch, int n_min = kDefaultNMin,
                       int n_max = kDefaultNMax);

    /// Forget this conversation's rolling window and match (the shared table stays).
    void reset();
    /// Index `tokens[0..n)` (a conversation's history), keep its last n_match tokens as the rolling window and start
    /// a fresh acceptance streak for it.
    void sync(const int32_t* tokens, size_t n);
    /// Feed the next history token: it becomes the continuation of the window before it.
    void append(int32_t token);
    void append(const int32_t* tokens, size_t n) {
        for (size_t i = 0; i < n; ++i) append(tokens[i]);
    }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no hit, or a chain under n_min).
    /// Idempotent: repeated calls without an append() in between return the same proposals.
    int propose(int max_k, int32_t* out);
    /// Propose as if `extra[0..extra_n)` were appended to the history, without mutating the table or the window.
    int propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out = nullptr) const;

    /// After a lookup round of this pool's drafts: `proposed` drafts verified and `accepted` of them kept. Five
    /// consecutive rounds under a quarter accept empty the shared table.
    void note_acceptance(int proposed, int accepted);

    /// Match length behind the last proposal: the key length n_match when it proposed, else 0.
    int last_match() const { return last_match_; }
    int n_match() const { return n_match_; }
    int n_max() const { return n_max_; }
    const std::shared_ptr<NgramTable>& table() const { return table_; }

private:
    size_t index_of(const int32_t* window) const;
    // Read the table behind the n_match-token key in `window`, chaining up to n_max tokens.
    int chain(const int32_t* window, int max_k, int32_t* out) const;

    std::shared_ptr<NgramTable> table_;
    int n_match_, n_min_, n_max_;
    std::vector<int32_t> hist_;    // rolling window: the last n_match tokens, oldest first
    mutable std::vector<int32_t> key_, win_, chain_;
    int last_match_ = 0;
    int low_ = 0;                  // consecutive low-acceptance rounds
};

}  // namespace basalt::spec
