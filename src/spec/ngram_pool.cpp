// src/spec/ngram_pool.cpp - see include/basalt/spec/ngram_pool.hpp.
#include "basalt/spec/ngram_pool.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::spec {

namespace {
constexpr uint64_t kLcg = 6364136223846793005ULL;
}

NgramTable::NgramTable(size_t entries) : entries_(std::max<size_t>(1, entries), kEmpty) {}

void NgramTable::reset() {
    std::fill(entries_.begin(), entries_.end(), kEmpty);
    used_ = 0;
}

void NgramTable::add(size_t index, int32_t token) {
    if (entries_[index] == kEmpty) ++used_;
    entries_[index] = token;
    if ((double) used_ / (double) entries_.size() > kOccLimit) reset();
}

NgramPool::NgramPool(std::shared_ptr<NgramTable> table, int n_match, int n_min, int n_max)
    : table_(std::move(table)), n_match_(std::max(1, n_match)), n_min_(std::max(0, n_min)), n_max_(std::max(1, n_max)) {
    hist_.reserve((size_t) n_match_);
    key_.assign((size_t) n_match_, 0);
    win_.reserve((size_t) n_match_);
    chain_.assign((size_t) n_max_, 0);
}

void NgramPool::reset() {
    hist_.clear();
    last_match_ = 0;
    low_ = 0;
}

size_t NgramPool::index_of(const int32_t* window) const {
    uint64_t res = 0;
    for (int i = 0; i < n_match_; ++i) res = res * kLcg + (uint64_t) (uint32_t) window[i];
    return (size_t) (res % table_->size());
}

void NgramPool::sync(const int32_t* tokens, size_t n) {
    hist_.clear();
    last_match_ = 0;
    low_ = 0;
    // Every window of the history maps to the token that followed it.
    for (size_t i = (size_t) n_match_; i < n; ++i) table_->add(index_of(tokens + (i - (size_t) n_match_)), tokens[i]);
    const size_t have = std::min(n, (size_t) n_match_);
    hist_.assign(tokens + (n - have), tokens + n);
}

void NgramPool::append(int32_t token) {
    if ((int) hist_.size() < n_match_) {
        hist_.push_back(token);
        return;
    }
    table_->add(index_of(hist_.data()), token);
    hist_.erase(hist_.begin());
    hist_.push_back(token);
}

int NgramPool::chain(const int32_t* window, int max_k, int32_t* out) const {
    if (max_k <= 0) return 0;
    win_.assign(window, window + n_match_);
    int m = 0;
    while (m < n_max_) {
        const int32_t token = table_->get(index_of(win_.data()));
        if (token == NgramTable::kEmpty) break;
        chain_[(size_t) m++] = token;
        std::memmove(win_.data(), win_.data() + 1, (size_t) (n_match_ - 1) * sizeof(int32_t));
        win_[(size_t) n_match_ - 1] = token;
    }
    if (m == 0 || m < n_min_) return 0;
    const int k = std::min(m, max_k);
    std::copy_n(chain_.data(), k, out);
    return k;
}

int NgramPool::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    if ((int) hist_.size() < n_match_ || max_k <= 0) return 0;
    const int k = chain(hist_.data(), max_k, out);
    if (k > 0) last_match_ = n_match_;
    return k;
}

int NgramPool::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    if (max_k <= 0) return 0;
    const size_t tot = hist_.size() + extra_n;
    if (tot < (size_t) n_match_) return 0;
    // The key's last n_match tokens, read from the history followed by the hypothetical tokens.
    const size_t base = hist_.size();
    const auto at = [&](size_t i) -> int32_t { return i < base ? hist_[i] : extra[i - base]; };
    for (int i = 0; i < n_match_; ++i) key_[(size_t) i] = at(tot - (size_t) n_match_ + (size_t) i);
    const int k = chain(key_.data(), max_k, out);
    if (k > 0 && match_out) *match_out = n_match_;
    return k;
}

void NgramPool::note_acceptance(int proposed, int accepted) {
    if (proposed <= 0) return;
    if ((double) accepted / (double) proposed < kLowAccept) {
        if (++low_ >= kLowRounds) {
            table_->reset();
            low_ = 0;
        }
    } else {
        low_ = 0;
    }
}

}  // namespace basalt::spec
