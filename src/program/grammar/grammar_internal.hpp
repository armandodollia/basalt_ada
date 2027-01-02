// src/program/grammar/grammar_internal.hpp - the grammar engine's helper that more than one of its files uses.
#pragma once

#include <cstddef>

#include "basalt/program/grammar/grammar.hpp"

namespace basalt::program::grammar {

// Shared bounds for both SchemaConverter and GrammarParser so schemas the parser accepts are not rejected earlier.
inline constexpr size_t kMaxGrammarRules = 262144;
inline constexpr size_t kMaxGrammarBytes = 4u << 20;

namespace grammar_detail {

inline bool end_of_seq(const Element& e) { return e.type == ElemType::End || e.type == ElemType::Alt; }

}  // namespace grammar_detail
using namespace grammar_detail;

}  // namespace basalt::program::grammar
