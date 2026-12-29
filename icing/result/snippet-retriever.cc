// Copyright (C) 2019 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "icing/result/snippet-retriever.h"

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/absl_ports/canonical_errors.h"
#include "icing/absl_ports/str_cat.h"
#include "icing/absl_ports/str_join.h"
#include "icing/proto/document.pb.h"
#include "icing/proto/search.pb.h"
#include "icing/proto/term.pb.h"
#include "icing/query/query-terms.h"
#include "icing/result/snippet-context.h"
#include "icing/schema/property-util.h"
#include "icing/schema/schema-store.h"
#include "icing/schema/section.h"
#include "icing/store/document-filter-data.h"
#include "icing/store/document-id.h"
#include "icing/tokenization/language-segmenter.h"
#include "icing/tokenization/token.h"
#include "icing/tokenization/tokenizer-factory.h"
#include "icing/tokenization/tokenizer.h"
#include "icing/transform/normalizer.h"
#include "icing/util/character-iterator.h"
#include "icing/util/embedding-util.h"
#include "icing/util/i18n-utils.h"
#include "icing/util/logging.h"
#include "icing/util/status-macros.h"

namespace icing {
namespace lib {

namespace {

inline std::string AddIndexToPath(int values_size, int index,
                                  const std::string& property_path) {
  if (values_size == 1) {
    return property_path;
  }
  if (index == -1) {
    return absl_ports::StrCat(property_path, "[-1]");
  }
  return absl_ports::StrCat(
      property_path, property_util::ConvertToPropertyExprIndexStr(index));
}

// Returns a string of the normalized text of the input Token. Normalization
// is applied based on the Token's type.
Normalizer::NormalizedTerm NormalizeToken(const Normalizer& normalizer,
                                          const Token& token) {
  switch (token.type) {
    case Token::Type::RFC822_NAME:
      [[fallthrough]];
    case Token::Type::RFC822_COMMENT:
      [[fallthrough]];
    case Token::Type::RFC822_LOCAL_ADDRESS:
      [[fallthrough]];
    case Token::Type::RFC822_HOST_ADDRESS:
      [[fallthrough]];
    case Token::Type::RFC822_ADDRESS:
      [[fallthrough]];
    case Token::Type::RFC822_ADDRESS_COMPONENT_LOCAL:
      [[fallthrough]];
    case Token::Type::RFC822_ADDRESS_COMPONENT_HOST:
      [[fallthrough]];
    case Token::Type::RFC822_TOKEN:
      [[fallthrough]];
    case Token::Type::URL_SCHEME:
      [[fallthrough]];
    case Token::Type::URL_USERNAME:
      [[fallthrough]];
    case Token::Type::URL_PASSWORD:
      [[fallthrough]];
    case Token::Type::URL_HOST_COMMON_PART:
      [[fallthrough]];
    case Token::Type::URL_HOST_SIGNIFICANT_PART:
      [[fallthrough]];
    case Token::Type::URL_PORT:
      [[fallthrough]];
    case Token::Type::URL_PATH_PART:
      [[fallthrough]];
    case Token::Type::URL_QUERY:
      [[fallthrough]];
    case Token::Type::URL_REF:
      [[fallthrough]];
    case Token::Type::URL_SUFFIX:
      [[fallthrough]];
    case Token::Type::URL_SUFFIX_INNERMOST:
      [[fallthrough]];
    case Token::Type::TRIGRAM:
      [[fallthrough]];
    case Token::Type::REGULAR:
      return normalizer.NormalizeTerm(token.text, /*is_query_term=*/false);
    case Token::Type::VERBATIM:
      return {std::string(token.text)};
    case Token::Type::QUERY_EXCLUSION:
      [[fallthrough]];
    case Token::Type::QUERY_LEFT_PARENTHESES:
      [[fallthrough]];
    case Token::Type::QUERY_RIGHT_PARENTHESES:
      [[fallthrough]];
    case Token::Type::QUERY_OR:
      [[fallthrough]];
    case Token::Type::QUERY_PROPERTY:
      [[fallthrough]];
    case Token::Type::INVALID:
      ICING_LOG(WARNING) << "Unable to normalize token of type: "
                         << static_cast<int>(token.type);
      return {std::string(token.text)};
  }
}

// Returns a CharacterIterator for token's text, advancing one past the last
// matching character from the query term.
CharacterIterator FindMatchEnd(const Normalizer& normalizer, const Token& token,
                               const std::string& match_query_term) {
  switch (token.type) {
    case Token::Type::VERBATIM: {
      // VERBATIM tokens are not normalized. This means the non-normalized
      // matched query term must be either equal to or a prefix of the token's
      // text. Therefore, the match must end at the end of the matched query
      // term.
      CharacterIterator verbatim_match_end(token.text);
      verbatim_match_end.AdvanceToUtf8(match_query_term.length());
      return verbatim_match_end;
    }
    case Token::Type::QUERY_EXCLUSION:
      [[fallthrough]];
    case Token::Type::QUERY_LEFT_PARENTHESES:
      [[fallthrough]];
    case Token::Type::QUERY_RIGHT_PARENTHESES:
      [[fallthrough]];
    case Token::Type::QUERY_OR:
      [[fallthrough]];
    case Token::Type::QUERY_PROPERTY:
      [[fallthrough]];
    case Token::Type::INVALID:
      ICING_LOG(WARNING)
          << "Unexpected Token type " << static_cast<int>(token.type)
          << " found when finding match end of query term and token.";
      [[fallthrough]];
    case Token::Type::RFC822_NAME:
      [[fallthrough]];
    case Token::Type::RFC822_COMMENT:
      [[fallthrough]];
    case Token::Type::RFC822_LOCAL_ADDRESS:
      [[fallthrough]];
    case Token::Type::RFC822_HOST_ADDRESS:
      [[fallthrough]];
    case Token::Type::RFC822_ADDRESS:
      [[fallthrough]];
    case Token::Type::RFC822_ADDRESS_COMPONENT_LOCAL:
      [[fallthrough]];
    case Token::Type::RFC822_ADDRESS_COMPONENT_HOST:
      [[fallthrough]];
    case Token::Type::RFC822_TOKEN:
      [[fallthrough]];
    case Token::Type::URL_SCHEME:
      [[fallthrough]];
    case Token::Type::URL_USERNAME:
      [[fallthrough]];
    case Token::Type::URL_PASSWORD:
      [[fallthrough]];
    case Token::Type::URL_HOST_COMMON_PART:
      [[fallthrough]];
    case Token::Type::URL_HOST_SIGNIFICANT_PART:
      [[fallthrough]];
    case Token::Type::URL_PORT:
      [[fallthrough]];
    case Token::Type::URL_QUERY:
      [[fallthrough]];
    case Token::Type::URL_PATH_PART:
      [[fallthrough]];
    case Token::Type::URL_REF:
      [[fallthrough]];
    case Token::Type::URL_SUFFIX:
      [[fallthrough]];
    case Token::Type::URL_SUFFIX_INNERMOST:
      [[fallthrough]];
    case Token::Type::TRIGRAM:
      [[fallthrough]];
    case Token::Type::REGULAR:
      return normalizer.FindNormalizedMatchEndPosition(token.text,
                                                       match_query_term);
  }
}

class TokenMatcher {
 public:
  explicit TokenMatcher(
      const std::unordered_set<std::string>& unrestricted_query_terms,
      const std::unordered_set<std::string>& restricted_query_terms,
      const Normalizer& normalizer)
      : unrestricted_query_terms_(unrestricted_query_terms),
        restricted_query_terms_(restricted_query_terms),
        normalizer_(normalizer) {}

  virtual ~TokenMatcher() = default;

  // Returns a CharacterIterator pointing just past the end of the substring in
  // token.text that matches a query term. Note that the utf* indices will be
  // in relation to token.text's start.
  //
  // If there is no match, then it will return an invalid CharacterIterator
  // instance.
  //
  // Ex. With an exact matcher, query terms=["foo","bar"] and token.text="bar",
  // Matches will return a CharacterIterator(u8:3, u16:3, u32:3).
  virtual CharacterIterator Matches(const Token& token) const = 0;

 protected:
  const std::string* FindQueryTerm(const std::string& term) const {
    auto itr = unrestricted_query_terms_.find(term);
    if (itr != unrestricted_query_terms_.end()) {
      return &(*itr);
    }
    itr = restricted_query_terms_.find(term);
    if (itr != restricted_query_terms_.end()) {
      return &(*itr);
    }
    return nullptr;
  }

  CharacterIterator MatchesPinyin(const Token& token,
                                  std::string_view pinyin_term,
                                  bool is_prefix_section) const {
    std::vector<std::string_view> syllables =
        absl_ports::StrSplit(pinyin_term, " ");
    if (!is_prefix_section) {
      for (const std::string& candidate :
           {std::string(pinyin_term), absl_ports::StrCatPieces(syllables)}) {
        if (const std::string* query_term = FindQueryTerm(candidate)) {
          CharacterIterator match_end =
              FindMatchEnd(normalizer_, token, *query_term);
          if (match_end.is_valid() &&
              match_end.utf8_index() == token.text.length()) {
            return match_end;
          }
        }
      }
      return CharacterIterator();
    }

    std::string spaced_prefix;
    std::string continuous_prefix;
    for (std::string_view syllable : syllables) {
      if (syllable.empty()) {
        continue;
      }
      if (!spaced_prefix.empty()) {
        absl_ports::StrAppend(&spaced_prefix, " ");
      }
      absl_ports::StrAppend(&spaced_prefix, syllable);
      absl_ports::StrAppend(&continuous_prefix, syllable);
      for (const std::string& candidate : {spaced_prefix, continuous_prefix}) {
        if (const std::string* query_term = FindQueryTerm(candidate)) {
          CharacterIterator match_end =
              FindMatchEnd(normalizer_, token, *query_term);
          if (match_end.is_valid() && match_end.utf8_index() > 0) {
            return match_end;
          }
        }
      }
    }
    return CharacterIterator();
  }

  const std::unordered_set<std::string>& unrestricted_query_terms() const {
    return unrestricted_query_terms_;
  }

  const std::unordered_set<std::string>& restricted_query_terms() const {
    return restricted_query_terms_;
  }

  const Normalizer& normalizer() const { return normalizer_; }

 private:
  const std::unordered_set<std::string>& unrestricted_query_terms_;
  const std::unordered_set<std::string>& restricted_query_terms_;
  const Normalizer& normalizer_;
};

class TokenMatcherExact : public TokenMatcher {
 public:
  explicit TokenMatcherExact(
      const std::unordered_set<std::string>& unrestricted_query_terms,
      const std::unordered_set<std::string>& restricted_query_terms,
      const Normalizer& normalizer, bool is_prefix_section)
      : TokenMatcher(unrestricted_query_terms, restricted_query_terms,
                     normalizer),
        is_prefix_section_(is_prefix_section) {}

  CharacterIterator Matches(const Token& token) const override {
    Normalizer::NormalizedTerm normalized_term =
        NormalizeToken(normalizer(), token);
    if (const std::string* query_term = FindQueryTerm(normalized_term.text)) {
      return FindMatchEnd(normalizer(), token, *query_term);
    }

    if (normalized_term.pinyin_term.has_value()) {
      return MatchesPinyin(token, *normalized_term.pinyin_term,
                           is_prefix_section_);
    }

    return CharacterIterator();
  }

 private:
  bool is_prefix_section_;
};

class TokenMatcherPrefix : public TokenMatcher {
 public:
  explicit TokenMatcherPrefix(
      const std::unordered_set<std::string>& unrestricted_query_terms,
      const std::unordered_set<std::string>& restricted_query_terms,
      const Normalizer& normalizer)
      : TokenMatcher(unrestricted_query_terms, restricted_query_terms,
                     normalizer) {}

  CharacterIterator Matches(const Token& token) const override {
    Normalizer::NormalizedTerm normalized_term =
        NormalizeToken(normalizer(), token);
    auto check_prefix = [&](const std::string& candidate) -> CharacterIterator {
      auto test_query = [&](const std::string& query_term) {
        return query_term.length() <= candidate.length() &&
               candidate.compare(0, query_term.length(), query_term) == 0;
      };
      for (const std::string& query_term : unrestricted_query_terms()) {
        if (test_query(query_term)) {
          return FindMatchEnd(normalizer(), token, query_term);
        }
      }
      for (const std::string& query_term : restricted_query_terms()) {
        if (test_query(query_term)) {
          return FindMatchEnd(normalizer(), token, query_term);
        }
      }
      return CharacterIterator();
    };

    CharacterIterator match_end = check_prefix(normalized_term.text);
    if (match_end.is_valid() && match_end.utf8_index() > 0) {
      return match_end;
    }

    if (normalized_term.pinyin_term.has_value()) {
      return MatchesPinyin(token, *normalized_term.pinyin_term,
                           /*is_prefix_section=*/true);
    }

    return CharacterIterator();
  }
};

libtextclassifier3::StatusOr<std::unique_ptr<TokenMatcher>> CreateTokenMatcher(
    TermMatchType::Code match_type,
    const std::unordered_set<std::string>& unrestricted_query_terms,
    const std::unordered_set<std::string>& restricted_query_terms,
    const Normalizer& normalizer, bool is_prefix_section) {
  switch (match_type) {
    case TermMatchType::EXACT_ONLY:
      return std::make_unique<TokenMatcherExact>(unrestricted_query_terms,
                                                 restricted_query_terms,
                                                 normalizer, is_prefix_section);
    case TermMatchType::PREFIX:
      return std::make_unique<TokenMatcherPrefix>(
          unrestricted_query_terms, restricted_query_terms, normalizer);
    case TermMatchType::UNKNOWN:
      [[fallthrough]];
    default:
      return absl_ports::InvalidArgumentError("Invalid match type provided.");
  }
}

// Finds the start position of a valid token that is after
// window_start_min_exclusive_utf32
//
// Returns:
//   the position of the window start if successful
//   INTERNAL_ERROR - if a tokenizer error is encountered
libtextclassifier3::StatusOr<CharacterIterator> DetermineWindowStart(
    const ResultSpecProto::SnippetSpecProto& snippet_spec,
    std::string_view value, int window_start_min_exclusive_utf32,
    Tokenizer::Iterator* iterator) {
  if (!iterator->ResetToTokenStartingAfter(window_start_min_exclusive_utf32)) {
    return absl_ports::InternalError(
        "Couldn't reset tokenizer to determine snippet window!");
  }
  return iterator->CalculateTokenStart();
}

// Increments window_end_exclusive so long as the character at the position
// of window_end_exclusive is punctuation and does not exceed
// window_end_max_exclusive_utf32.
CharacterIterator IncludeTrailingPunctuation(
    std::string_view value, CharacterIterator window_end_exclusive,
    int window_end_max_exclusive_utf32) {
  int max_search_index = static_cast<int>(value.length()) - 1;
  while (window_end_exclusive.utf8_index() <= max_search_index &&
         window_end_exclusive.utf32_index() < window_end_max_exclusive_utf32) {
    int char_len = 0;
    if (!i18n_utils::IsPunctuationAt(value, window_end_exclusive.utf8_index(),
                                     &char_len)) {
      break;
    }
    // Expand window by char_len and check the next character.
    window_end_exclusive.AdvanceToUtf32(window_end_exclusive.utf32_index() + 1);
  }
  return window_end_exclusive;
}

// Finds the end position of a valid token that is before the
// window_end_max_exclusive_utf32.
//
// Returns:
//   the position of the window end if successful
//   INTERNAL_ERROR - if a tokenizer error is encountered
libtextclassifier3::StatusOr<CharacterIterator> DetermineWindowEnd(
    const ResultSpecProto::SnippetSpecProto& snippet_spec,
    std::string_view value, int window_end_max_exclusive_utf32,
    Tokenizer::Iterator* iterator) {
  if (!iterator->ResetToTokenEndingBefore(window_end_max_exclusive_utf32)) {
    return absl_ports::InternalError(
        "Couldn't reset tokenizer to determine snippet window!");
  }
  ICING_ASSIGN_OR_RETURN(CharacterIterator end_exclusive,
                         iterator->CalculateTokenEndExclusive());
  return IncludeTrailingPunctuation(value, end_exclusive,
                                    window_end_max_exclusive_utf32);
}

struct SectionData {
  std::string_view section_name;
  std::string_view section_subcontent;
};

// Creates a snippet match proto for the match pointed to by the iterator,
// between start_itr and end_itr
// Returns:
//   the position of the window start if successful
//   INTERNAL_ERROR - if a tokenizer error is encountered and iterator is left
//     in an invalid state
//   ABORTED_ERROR - if an invalid utf-8 sequence is encountered
libtextclassifier3::StatusOr<SnippetMatchProto> RetrieveMatch(
    const ResultSpecProto::SnippetSpecProto& snippet_spec,
    const SectionData& value, Tokenizer::Iterator* iterator,
    const CharacterIterator& start_itr, const CharacterIterator& end_itr) {
  SnippetMatchProto snippet_match;
  // When finding boundaries,  we have a few cases:
  //
  // Case 1:
  //   If we have an odd length match an odd length window, the window surrounds
  //   the match perfectly.
  //     match  = "bar" in "foo bar baz"
  //     window =              |---|
  //
  // Case 2:
  //   If we have an even length match with an even length window, the window
  //   surrounds the match perfectly.
  //     match  = "baar" in "foo baar baz"
  //     window =               |----|
  //
  // Case 3:
  //   If we have an odd length match with an even length window, we allocate
  //   that extra window byte to the beginning.
  //     match  = "bar" in "foo bar baz"
  //     window =             |----|
  //
  // Case 4:
  //   If we have an even length match with an odd length window, we allocate
  //   that extra window byte to the end.
  //     match  = "baar" in "foo baar baz"
  //     window =               |-----|
  //
  // We have do +1/-1 below to get the math to match up.
  int match_pos_utf32 = start_itr.utf32_index();
  int match_len_utf32 = end_itr.utf32_index() - match_pos_utf32;
  int match_mid_utf32 = match_pos_utf32 + match_len_utf32 / 2;
  int window_start_min_exclusive_utf32 =
      (match_mid_utf32 - snippet_spec.max_window_utf32_length() / 2) - 1;
  int window_end_max_exclusive_utf32 =
      match_mid_utf32 + (snippet_spec.max_window_utf32_length() + 1) / 2;

  snippet_match.set_exact_match_byte_position(start_itr.utf8_index());
  snippet_match.set_exact_match_utf16_position(start_itr.utf16_index());
  snippet_match.set_exact_match_byte_length(end_itr.utf8_index() -
                                            start_itr.utf8_index());
  snippet_match.set_exact_match_utf16_length(end_itr.utf16_index() -
                                             start_itr.utf16_index());

  // Only include windows if it'll at least include the matched text. Otherwise,
  // it'll just be an empty string anyways.
  if (snippet_spec.max_window_utf32_length() >= match_len_utf32) {
    // Find the beginning of the window.
    ICING_ASSIGN_OR_RETURN(
        CharacterIterator window_start,
        DetermineWindowStart(snippet_spec, value.section_subcontent,
                             window_start_min_exclusive_utf32, iterator));

    // Check. Did we get fewer characters than we requested? If so, then add it
    // on to the window_end.
    int extra_window_space =
        window_start.utf32_index() - 1 - window_start_min_exclusive_utf32;
    window_end_max_exclusive_utf32 += extra_window_space;

    // Find the end of the window.
    ICING_ASSIGN_OR_RETURN(
        CharacterIterator window_end,
        DetermineWindowEnd(snippet_spec, value.section_subcontent,
                           window_end_max_exclusive_utf32, iterator));

    // Check one more time. Did we get fewer characters than we requested? If
    // so, then see if we can push the start back again.
    extra_window_space =
        window_end_max_exclusive_utf32 - window_end.utf32_index();
    if (extra_window_space > 0) {
      window_start_min_exclusive_utf32 =
          window_start.utf32_index() - 1 - extra_window_space;
      ICING_ASSIGN_OR_RETURN(
          window_start,
          DetermineWindowStart(snippet_spec, value.section_subcontent,
                               window_start_min_exclusive_utf32, iterator));
    }

    snippet_match.set_window_byte_position(window_start.utf8_index());
    snippet_match.set_window_utf16_position(window_start.utf16_index());
    snippet_match.set_window_byte_length(window_end.utf8_index() -
                                         window_start.utf8_index());
    snippet_match.set_window_utf16_length(window_end.utf16_index() -
                                          window_start.utf16_index());

    // DetermineWindowStart/End may change the position of the iterator, but it
    // will be reset once the entire batch of tokens is checked.
  }

  return snippet_match;
}

struct MatchOptions {
  const ResultSpecProto::SnippetSpecProto& snippet_spec;
  int max_matches_remaining;
};

// Retrieves snippets in the string values of current_property.
// Tokenizer is provided to tokenize string content and matcher is provided to
// indicate when a token matches content in the query.
//
// current_property is the property with the string values to snippet.
// property_path is the path in the document to current_property.
//
// MatchOptions holds the snippet spec and number of desired matches remaining.
// Each call to GetEntriesFromProperty will decrement max_matches_remaining
// by the number of entries that it adds to snippet_proto.
//
// The SnippetEntries found for matched content will be added to snippet_proto.
void GetEntriesFromProperty(const PropertyProto* current_property,
                            const std::string& property_path,
                            const TokenMatcher* matcher,
                            const Tokenizer* tokenizer,
                            MatchOptions* match_options,
                            SnippetProto* snippet_proto) {
  if (tokenizer == nullptr || matcher == nullptr) {
    // This is the case if the property is not a string property.
    return;
  }
  // We're at the end. Let's check our values.
  for (int i = 0; i < current_property->string_values_size(); ++i) {
    SnippetProto::EntryProto snippet_entry;
    snippet_entry.set_property_name(AddIndexToPath(
        current_property->string_values_size(), /*index=*/i, property_path));
    std::string_view value = current_property->string_values(i);
    std::unique_ptr<Tokenizer::Iterator> iterator =
        tokenizer->Tokenize(value).ValueOrDie();
    // All iterators are moved through positions sequentially. Constructing them
    // each time resets them to the beginning of the string. This means that,
    // for t tokens and in a string of n chars, each MoveToUtf8 call from the
    // beginning of the string is on average O(n/2), whereas calling MoveToUtf8
    // from the token immediately prior to the desired one is O(n/t).
    // Constructing each outside of the while-loop ensures that performance will
    // be O(t * (n/t)) = O(n) rather than O(t * n / 2).
    CharacterIterator start_itr(value);
    CharacterIterator end_itr(value);
    CharacterIterator reset_itr(value);
    std::vector<Token> batch_tokens;
    bool encountered_error = false;
    while (iterator->Advance()) {
      iterator->GetTokens(&batch_tokens);
      if (batch_tokens.empty()) {
        continue;
      }

      bool needs_reset = false;
      reset_itr.MoveToUtf8(batch_tokens.at(0).text.begin() - value.begin());
      start_itr = reset_itr;
      end_itr = start_itr;
      for (int i = 0; i < batch_tokens.size(); ++i) {
        const Token& token = batch_tokens.at(i);
        CharacterIterator submatch_end = matcher->Matches(token);
        // If the token didn't match, then we will get an invalid iterator
        // instance.
        if (!submatch_end.is_valid()) {
          continue;
        }
        // As snippet matching may move iterator around, we save a reset
        // iterator so that we can reset to the initial iterator state, and
        // continue Advancing in order in the next round.
        if (!start_itr.MoveToUtf8(token.text.begin() - value.begin())) {
          encountered_error = true;
          break;
        }
        if (!end_itr.MoveToUtf8(token.text.end() - value.begin())) {
          encountered_error = true;
          break;
        }
        SectionData data = {property_path, value};
        auto match_or = RetrieveMatch(match_options->snippet_spec, data,
                                      iterator.get(), start_itr, end_itr);
        if (!match_or.ok()) {
          if (absl_ports::IsAborted(match_or.status())) {
            // Only an aborted. We can't get this match, but we might be able
            // to retrieve others. Just continue.
            continue;
          } else {
            encountered_error = true;
            break;
          }
        }
        SnippetMatchProto match = std::move(match_or).ValueOrDie();
        if (match.window_byte_length() > 0) {
          needs_reset = true;
        }
        // submatch_end refers to a position *within* token.text.
        // This, conveniently enough, means that index that submatch_end
        // points to is the length of the submatch (because the submatch
        // starts at 0 in token.text).
        match.set_submatch_byte_length(submatch_end.utf8_index());
        match.set_submatch_utf16_length(submatch_end.utf16_index());
        // Add the values for the submatch.
        snippet_entry.mutable_snippet_matches()->Add(std::move(match));

        if (--match_options->max_matches_remaining <= 0) {
          *snippet_proto->add_entries() = std::move(snippet_entry);
          return;
        }
      }

      if (encountered_error) {
        break;
      }

      // RetrieveMatch may call DetermineWindowStart/End if windowing is
      // requested, which may change the position of the iterator. So, reset the
      // iterator back to the original position. The first token of the token
      // batch will be the token to reset to.
      if (needs_reset) {
        if (reset_itr.utf8_index() > 0) {
          encountered_error =
              !iterator->ResetToTokenStartingAfter(reset_itr.utf32_index() - 1);
        } else {
          encountered_error = !iterator->ResetToStart();
        }
      }
      if (encountered_error) {
        break;
      }
    }
    if (!snippet_entry.snippet_matches().empty()) {
      *snippet_proto->add_entries() = std::move(snippet_entry);
    }
  }
}

// Iterates through the PropertyProto to find the global section position
// indices for each embedding match.
//
// The returned map maps a vector-query index to a list of global positions
// within the property, in the order in which the vector appears in the
// property.
//
// For example, if the property contains the following vectors:
// - 0: [1, 2, 3] (signature a)
// - 1: [4, 5, 6, 7] (signature b)
// - 2: [7, 8, 9, 10, 2, 3] (signature c)
// - 3: [10, 11, 12] (signature a)
//
// And the embedding queries are:
// {0: dimension=3, signature=a; 1: dimension=5, signature=c}
//
// Then the returned map will be: {{0: [0, 3]}; {1: [2]}}
std::unordered_map<int, std::vector<int>> GetGlobalEmbeddingSectionPositions(
    const PropertyProto& property,
    const SnippetContext::EmbeddingQueryVectorMetadataMap&
        embedding_query_vector_metadata) {
  std::unordered_map<int, std::vector<int>> global_embedding_section_positions;
  for (int i = 0; i < property.vector_values_size(); ++i) {
    const PropertyProto::VectorProto& vector_value = property.vector_values(i);
    auto dimension_or = embedding_util::GetDimension(vector_value);
    if (!dimension_or.ok()) {
      ICING_LOG(WARNING) << "Failed to get dimension for vector property: "
                         << dimension_or.status().error_message();
      continue;
    }
    int dimension = static_cast<int>(dimension_or.ValueOrDie());
    std::string_view model_signature = vector_value.model_signature();
    auto dimension_itr = embedding_query_vector_metadata.find(dimension);
    if (dimension_itr == embedding_query_vector_metadata.end()) {
      // No embedding query vector with this dimension.
      continue;
    }
    auto signature_itr =
        dimension_itr->second.find(std::string(model_signature));
    if (signature_itr == dimension_itr->second.end()) {
      // No embedding query vector with this dimension and signature.
      continue;
    }
    for (int query_vector_index : signature_itr->second) {
      global_embedding_section_positions[query_vector_index].push_back(i);
    }
  }
  return global_embedding_section_positions;
}

// Retrieves embedding match info for the vector values in the given property.
//
// MatchOptions holds the snippet spec and number of desired matches remaining.
// Each call to GetEntriesFromProperty will decrement max_matches_remaining
// by the number of entries that it adds to snippet_proto.
//
// The SnippetEntries found for matched content will be added to snippet_proto.
void GetEmbeddingMatchInfo(
    DocumentId doc_id, SectionId section_id, const PropertyProto& property,
    const std::string& property_path,
    const SnippetContext::EmbeddingQueryVectorMetadataMap&
        embedding_query_vector_metadata,
    const SnippetContext::DocumentEmbeddingMatchInfoMap&
        embedding_match_info_map,
    MatchOptions* match_options, SnippetProto* snippet_proto) {
  // Step 1: Get the matches for this document and section from
  // embedding_match_info_map.
  auto itr = embedding_match_info_map.find(doc_id);
  if (itr == embedding_match_info_map.end()) {
    // No embedding matches for this document.
    return;
  }
  const std::vector<SnippetContext::EmbeddingMatchInfoEntry>&
      embedding_matches = itr->second;

  // Step 2: Get the global section positions for all embeddings in the
  // property. This maps a vector query index to a list of global positions
  // within the property, in the order in which the vector appears in the
  // property.
  std::unordered_map<int, std::vector<int>> global_embedding_section_positions =
      GetGlobalEmbeddingSectionPositions(property,
                                         embedding_query_vector_metadata);

  // Step 3: Retrieve results and populate snippet entries.
  // Maps from position in section to EmbeddingMatchSnippetProto entries. An
  // ordered map is used so that we can return the match entries in the order
  // in which the vector appears in the property.
  std::map<int, std::vector<EmbeddingMatchSnippetProto>> match_info_entries;
  for (const SnippetContext::EmbeddingMatchInfoEntry& match :
       embedding_matches) {
    if (match_options->max_matches_remaining <= 0) {
      // We've reached the max number of matches. This shouldn't really happen
      // because the match-info map should not contain more entries than needed,
      // but break just in case.
      break;
    }
    if (match.section_id != section_id) {
      continue;
    }
    auto global_positions_itr =
        global_embedding_section_positions.find(match.query_vector_index);
    if (global_positions_itr == global_embedding_section_positions.end()) {
      // This would indicate that the embedding query results recorded for the
      // query is incorrect, which should never happen.
      ICING_LOG(ERROR) << "Incorrect embedding query results match info "
                          "recorded for query vector index "
                       << match.query_vector_index << ", document " << doc_id
                       << ", property " << property_path;
      continue;
    }
    int position_key;
    if (match.position >= 0) {
      const std::vector<int>& global_positions = global_positions_itr->second;
      if (match.position >= global_positions.size()) {
        // This would indicate that the embedding query results recorded for the
        // query is incorrect, which should never happen.
        ICING_LOG(ERROR) << "Incorrect embedding query results match info "
                            "recorded for query vector index "
                         << match.query_vector_index << ", document " << doc_id
                         << ", property " << property_path;
        continue;
      }
      position_key = global_positions.at(match.position);
    } else {
      position_key = -1;
    }

    // Create the match proto and add it to the entries map.
    EmbeddingMatchSnippetProto match_proto;
    match_proto.set_semantic_score(match.score);
    match_proto.set_embedding_query_vector_index(match.query_vector_index);
    match_proto.set_embedding_query_metric_type(match.metric_type);
    match_info_entries[position_key].push_back(std::move(match_proto));

    --match_options->max_matches_remaining;
  }

  // Step 5: Add the entries to the snippet proto.
  for (auto& [position_in_section, entries] : match_info_entries) {
    SnippetProto::EntryProto* snippet_entry = snippet_proto->add_entries();
    snippet_entry->set_property_name(AddIndexToPath(
        property.vector_values().size(), position_in_section, property_path));
    for (EmbeddingMatchSnippetProto& match_proto : entries) {
      *snippet_entry->add_embedding_matches() = std::move(match_proto);
    }
  }
}

// Retrieves snippets in document from content at section_path.
// Tokenizer is provided to tokenize string content and matcher is provided to
// indicate when a token matches content in the query. Both tokenizer and
// matcher will be nullptr for non-string sections (i.e. vector).
//
// section_path_index refers to the current property that is held by document.
// current_path is equivalent to the first section_path_index values in
// section_path, but with value indices present.
//
// For example, suppose that a hit appeared somewhere in the "bcc.emailAddress".
// The arguments for RetrieveSnippetForSection might be
// {section_path=["bcc", "emailAddress"], section_path_index=0, current_path=""}
// on the first call and
// {section_path=["bcc", "emailAddress"], section_path_index=1,
// current_path="bcc[1]"} on the second recursive call.
//
// MatchOptions holds the snippet spec and number of desired matches remaining.
// Each call to RetrieveSnippetForSection will decrement max_matches_remaining
// by the number of entries that it adds to snippet_proto.
//
// The SnippetEntries found for matched content will be added to snippet_proto.
void RetrieveSnippetForSection(
    DocumentId document_id, const DocumentProto& document,
    const TokenMatcher* matcher, const Tokenizer* tokenizer,
    SectionId section_id, const std::vector<std::string_view>& section_path,
    int section_path_index, const std::string& current_path,
    const SnippetContext::EmbeddingQueryVectorMetadataMap&
        embedding_query_vector_metadata,
    const SnippetContext::DocumentEmbeddingMatchInfoMap&
        embedding_match_info_map,
    MatchOptions* match_options, SnippetProto* snippet_proto) {
  std::string_view next_property_name = section_path.at(section_path_index);
  const PropertyProto* current_property =
      property_util::GetPropertyProto(document, next_property_name);
  if (current_property == nullptr) {
    ICING_VLOG(1) << "No property " << next_property_name << " found at path "
                  << current_path;
    return;
  }
  std::string property_path = property_util::ConcatenatePropertyPathExpr(
      current_path, next_property_name);
  if (section_path_index == section_path.size() - 1) {
    // We're at the end. Let's check our values.
    if (tokenizer == nullptr || matcher == nullptr) {
      // Vector section.
      GetEmbeddingMatchInfo(document_id, section_id, *current_property,
                            property_path, embedding_query_vector_metadata,
                            embedding_match_info_map, match_options,
                            snippet_proto);
    } else {
      // String section.
      GetEntriesFromProperty(current_property, property_path, matcher,
                             tokenizer, match_options, snippet_proto);
    }
  } else {
    // Still got more to go. Let's look through our subdocuments.
    for (int i = 0; i < current_property->document_values_size(); ++i) {
      std::string new_path = AddIndexToPath(
          current_property->document_values_size(), /*index=*/i, property_path);
      RetrieveSnippetForSection(
          document_id, current_property->document_values(i), matcher, tokenizer,
          section_id, section_path, section_path_index + 1, new_path,
          embedding_query_vector_metadata, embedding_match_info_map,
          match_options, snippet_proto);
      if (match_options->max_matches_remaining <= 0) {
        break;
      }
    }
  }
}

}  // namespace

libtextclassifier3::StatusOr<std::unique_ptr<SnippetRetriever>>
SnippetRetriever::Create(const SchemaStore* schema_store,
                         const LanguageSegmenter* language_segmenter,
                         const Normalizer* normalizer) {
  ICING_RETURN_ERROR_IF_NULL(schema_store);
  ICING_RETURN_ERROR_IF_NULL(language_segmenter);
  ICING_RETURN_ERROR_IF_NULL(normalizer);

  return std::unique_ptr<SnippetRetriever>(
      new SnippetRetriever(schema_store, language_segmenter, normalizer));
}

SnippetProto SnippetRetriever::RetrieveSnippet(
    const SnippetContext& snippet_context, const DocumentProto& document,
    DocumentId document_id, SectionIdMask section_id_mask) const {
  SnippetProto snippet_proto;
  ICING_ASSIGN_OR_RETURN(SchemaTypeId type_id,
                         schema_store_.GetSchemaTypeId(document.schema()),
                         snippet_proto);
  const std::unordered_set<std::string> empty_set;
  const SectionRestrictQueryTermsMap& query_terms = snippet_context.query_terms;
  auto itr = query_terms.find("");
  const std::unordered_set<std::string>& unrestricted_set =
      (itr != query_terms.end()) ? itr->second : empty_set;

  while (section_id_mask != kSectionIdMaskNone) {
    SectionId section_id = __builtin_ctzll(section_id_mask);
    // Remove this section from the mask.
    section_id_mask &= ~(UINT64_C(1) << section_id);

    MatchOptions match_options = {snippet_context.snippet_spec};
    match_options.max_matches_remaining =
        snippet_context.snippet_spec.num_matches_per_property();

    // Determine the section name and match type.
    auto section_metadata_or =
        schema_store_.GetSectionMetadata(type_id, section_id);
    if (!section_metadata_or.ok()) {
      continue;
    }
    const SectionMetadata* metadata = section_metadata_or.ValueOrDie();
    std::vector<std::string_view> section_path =
        property_util::SplitPropertyPathExpr(metadata->path);

    // Match type must be as restrictive as possible. Prefix matches for a
    // snippet should only be included if both the query is Prefix and the
    // section has prefixes enabled.
    TermMatchType::Code section_match_type = TermMatchType::EXACT_ONLY;
    if (snippet_context.match_type == TermMatchType::PREFIX &&
        metadata->term_match_type == TermMatchType::PREFIX) {
      section_match_type = TermMatchType::PREFIX;
    }

    itr = query_terms.find(metadata->path);
    const std::unordered_set<std::string>& restricted_set =
        (itr != query_terms.end()) ? itr->second : empty_set;

    std::unique_ptr<TokenMatcher> matcher;
    std::unique_ptr<Tokenizer> tokenizer;
    if (metadata->data_type == PropertyConfigProto::DataType::STRING) {
      // The tokenizer and matcher are only needed for string sections/queries.
      // These will be null for other types (i.e. vector)
      libtextclassifier3::StatusOr<std::unique_ptr<TokenMatcher>> matcher_or =
          CreateTokenMatcher(section_match_type, unrestricted_set,
                             restricted_set, normalizer_,
                             /*is_prefix_section=*/metadata->term_match_type ==
                                 TermMatchType::PREFIX);
      if (!matcher_or.ok()) {
        // If we couldn't create the matcher properly, just skip this section.
        continue;
      }
      matcher = std::move(matcher_or).ValueOrDie();

      libtextclassifier3::StatusOr<std::unique_ptr<Tokenizer>> tokenizer_or =
          tokenizer_factory::CreateIndexingTokenizer(metadata->tokenizer,
                                                     &language_segmenter_);
      if (!tokenizer_or.ok()) {
        // If we couldn't create the tokenizer properly, just skip this section.
        continue;
      }
      tokenizer = std::move(tokenizer_or).ValueOrDie();
    }
    RetrieveSnippetForSection(
        document_id, document, matcher.get(), tokenizer.get(), section_id,
        section_path, /*section_path_index=*/0, /*current_path=*/"",
        snippet_context.embedding_query_vector_metadata_map,
        snippet_context.embedding_match_info_map, &match_options,
        &snippet_proto);
  }
  return snippet_proto;
}

}  // namespace lib
}  // namespace icing
