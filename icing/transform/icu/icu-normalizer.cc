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

#include "icing/transform/icu/icu-normalizer.h"

#include <cctype>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/absl_ports/canonical_errors.h"
#include "icing/absl_ports/str_cat.h"
#include "icing/transform/normalizer-options.h"
#include "icing/transform/normalizer.h"
#include "icing/util/character-iterator.h"
#include "icing/util/i18n-utils.h"
#include "icing/util/logging.h"
#include "icing/util/status-macros.h"
#include "unicode/umachine.h"
#include "unicode/unorm2.h"
#include "unicode/uscript.h"
#include "unicode/ustring.h"
#include "unicode/utrans.h"
#include "unicode/utypes.h"

namespace icing {
namespace lib {

namespace {

// The following is the compound id used to tell UTransliterator how to
// transform terms. The basic normalization forms NFD (canonical normalization
// form decomposition) and NFKC (compatible normalization form composition)
// are applied as well as some other rules we need. More information at
// http://www.unicode.org/reports/tr15/
//
// Please note that the following rules don't support small hiragana to katakana
// transformation.
constexpr UChar kTransformRulesUtf16[] =
    u"Lower; "                      // Lowercase
    "Latin-ASCII; "                 // Map Latin characters to ASCII characters
    "Hiragana-Katakana; "           // Map hiragana to katakana
    "[:Latin:] NFD; "               // Decompose Latin letters
    "[:Greek:] NFD; "               // Decompose Greek letters
    "[:Nonspacing Mark:] Remove; "  // Remove accent / diacritic marks
    "NFKC";                         // Decompose and compose everything

// Transforms a Unicode character with diacritics to its counterpart in ASCII
// range. E.g. "ü" -> "u". Result will be set to char_out. Returns true if
// the transformation is successful.
//
// NOTE: According to our convention this function should have returned
// StatusOr<char>. However, this function is performance-sensitive because is
// could be called on every Latin character in normalization, so we make it
// return a bool here to save a bit more time and memory.
bool DiacriticCharToAscii(const UNormalizer2* normalizer2, UChar32 uchar32_in,
                          char* char_out) {
  if (i18n_utils::IsAscii(uchar32_in)) {
    // The Unicode character is within ASCII range
    if (char_out != nullptr) {
      *char_out = uchar32_in;
    }
    return true;
  }

  // Maximum number of pieces a Unicode character can be decomposed into.
  // TODO(tjbarron) figure out if this number is proper.
  constexpr int kDecompositionBufferCapacity = 5;

  // A buffer used to store Unicode decomposition mappings of only one
  // character.
  UChar decomposition_buffer[kDecompositionBufferCapacity];

  // Decomposes the Unicode character, trying to get an ASCII char and some
  // diacritic chars.
  UErrorCode status = U_ZERO_ERROR;
  if (unorm2_getDecomposition(normalizer2, uchar32_in, &decomposition_buffer[0],
                              kDecompositionBufferCapacity, &status) > 0 &&
      !U_FAILURE(status) && i18n_utils::IsAscii(decomposition_buffer[0])) {
    if (char_out != nullptr) {
      *char_out = decomposition_buffer[0];
    }
    return true;
  }
  return false;
}

std::u16string BuildIcuNormalizerRules(
    const NormalizerRulesConfig& config) {
  std::string rules_utf8;

  // 1. Lowercase mapping (always enabled in standard rules).
  rules_utf8 += "Lower; ";

  // 2. Hanzi-to-Pinyin transliteration (if requested).
  if (config.enable_pinyin_normalization) {
    rules_utf8 += "Han-Latin; ";
  }

  // 3. Latin-ASCII conversion
  rules_utf8 += "Latin-ASCII; ";

  // 4. Japanese Katakana mappings
  rules_utf8 += "Hiragana-Katakana; ";

  // 5. Diacritics/Accents Removal
  rules_utf8 += "[:Latin:] NFD; ";
  rules_utf8 += "[:Greek:] NFD; ";
  rules_utf8 += "[:Nonspacing Mark:] Remove; ";

  // 6. Unicode NFKC normalization
  rules_utf8 += "NFKC; ";

  auto rules_utf16_or = i18n_utils::Utf8ToUtf16(rules_utf8);
  if (!rules_utf16_or.ok()) {
    ICING_LOG(WARNING)
        << "Failed to convert rule string to UTF-16, falling back to defaults";
    return std::u16string(
        reinterpret_cast<const char16_t*>(kTransformRulesUtf16));
  }
  return std::move(rules_utf16_or).ValueOrDie();
}

bool IsHanzi(UChar32 c) {
  UErrorCode status = U_ZERO_ERROR;
  return uscript_getScript(c, &status) == USCRIPT_HAN && U_SUCCESS(status);
}

bool HasHanzi(std::string_view text) {
  CharacterIterator itr(text);
  while (itr.utf8_index() < text.length()) {
    if (IsHanzi(itr.GetCurrentChar())) {
      return true;
    }
    itr.AdvanceToUtf32(itr.utf32_index() + 1);
  }
  return false;
}

}  // namespace

// Creates a IcuNormalizer with a valid TermTransformer instance.
//
// Note: UTokenizer2 is also an option to normalize Unicode strings, but since
// we need some custom transform rules other than NFC/NFKC we have to use
// TermTransformer as a custom transform rule executor.
libtextclassifier3::StatusOr<std::unique_ptr<IcuNormalizer>>
IcuNormalizer::Create(int max_term_byte_size,
                      const NormalizerRulesConfig& rules_config) {
  std::u16string standard_rules = BuildIcuNormalizerRules(kCanonicalRules);
  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<IcuNormalizer::TermTransformer> term_transformer,
      IcuNormalizer::TermTransformer::Create(standard_rules));

  std::unique_ptr<IcuNormalizer::TermTransformer> pinyin_transformer = nullptr;
  if (rules_config.enable_pinyin_normalization) {
    std::u16string pinyin_rules = BuildIcuNormalizerRules(rules_config);
    ICING_ASSIGN_OR_RETURN(
        pinyin_transformer,
        IcuNormalizer::TermTransformer::Create(pinyin_rules));
  }

  return std::unique_ptr<IcuNormalizer>(
      new IcuNormalizer(std::move(term_transformer),
                        std::move(pinyin_transformer), max_term_byte_size));
}

IcuNormalizer::IcuNormalizer(
    std::unique_ptr<IcuNormalizer::TermTransformer> term_transformer,
    std::unique_ptr<IcuNormalizer::TermTransformer> pinyin_transformer,
    int max_term_byte_size)
    : term_transformer_(std::move(term_transformer)),
      pinyin_transformer_(std::move(pinyin_transformer)),
      max_term_byte_size_(max_term_byte_size) {}

Normalizer::NormalizedTerm IcuNormalizer::NormalizeTerm(
    const std::string_view term, bool is_query_term) const {
  NormalizedTerm normalized_text = {/*text=*/"", /*pinyin_term=*/std::nullopt};

  if (term.empty()) {
    return normalized_text;
  }

  UErrorCode status = U_ZERO_ERROR;
  // ICU manages the singleton instance
  const UNormalizer2* normalizer2 = unorm2_getNFCInstance(&status);
  if (U_FAILURE(status)) {
    ICING_LOG(WARNING) << "Failed to create a UNormalizer2 instance";
  }

  // Normalize the prefix that can be transformed into ASCII.
  // This is a faster method to normalize Latin terms.
  NormalizeLatinResult result = NormalizeLatin(normalizer2, term);
  normalized_text.text = std::move(result.text);
  if (result.end_pos < term.length()) {
    // Some portion of term couldn't be normalized via NormalizeLatin. Use
    // term_transformer to handle this portion.
    std::string_view rest_term = term.substr(result.end_pos);
    TermTransformer::TransformResult transform_result =
        term_transformer_->Transform(rest_term);
    absl_ports::StrAppend(&normalized_text.text,
                          transform_result.transformed_term);
  }

  if (normalized_text.text.length() > max_term_byte_size_) {
    i18n_utils::SafeTruncateUtf8(&normalized_text.text, max_term_byte_size_);
  }

  if (!is_query_term && pinyin_transformer_ != nullptr && HasHanzi(term)) {
    TermTransformer::TransformResult pinyin_result =
        pinyin_transformer_->Transform(term);
    if (pinyin_result.transformed_term.length() > max_term_byte_size_) {
      i18n_utils::SafeTruncateUtf8(&pinyin_result.transformed_term,
                                   max_term_byte_size_);
    }
    if (!pinyin_result.transformed_term.empty() &&
        pinyin_result.transformed_term != normalized_text.text) {
      normalized_text.pinyin_term = std::move(pinyin_result.transformed_term);
    }
  }

  return normalized_text;
}

IcuNormalizer::NormalizeLatinResult IcuNormalizer::NormalizeLatin(
    const UNormalizer2* normalizer2, const std::string_view term) const {
  NormalizeLatinResult result = {};
  if (normalizer2 == nullptr) {
    return result;
  }
  CharacterIterator char_itr(term);
  result.text.reserve(term.length());
  char ascii_char;
  while (char_itr.utf8_index() < term.length()) {
    UChar32 c = char_itr.GetCurrentChar();
    if (i18n_utils::IsAscii(c)) {
      result.text.push_back(std::tolower(c));
    } else if (DiacriticCharToAscii(normalizer2, c, &ascii_char)) {
      result.text.push_back(std::tolower(ascii_char));
    } else {
      // We don't know how to transform / decompose this Unicode character, it
      // probably means that some other Unicode characters are mixed with Latin
      // characters. We return the partial result here and let the caller handle
      // the rest.
      result.end_pos = char_itr.utf8_index();
      return result;
    }
    char_itr.AdvanceToUtf32(char_itr.utf32_index() + 1);
  }
  result.end_pos = term.length();
  return result;
}

libtextclassifier3::StatusOr<std::unique_ptr<IcuNormalizer::TermTransformer>>
IcuNormalizer::TermTransformer::Create(const std::u16string& rules) {
  UErrorCode status = U_ZERO_ERROR;
  UTransliterator* term_transformer = utrans_openU(
      reinterpret_cast<const UChar*>(rules.data()),
      static_cast<int32_t>(rules.length()), UTRANS_FORWARD, /*rules=*/nullptr,
      /*rulesLength=*/0, /*parseError=*/nullptr, &status);

  if (U_FAILURE(status)) {
    return absl_ports::InternalError("Failed to create UTransliterator.");
  }

  return std::unique_ptr<IcuNormalizer::TermTransformer>(
      new IcuNormalizer::TermTransformer(term_transformer));
}

IcuNormalizer::TermTransformer::TermTransformer(
    UTransliterator* u_transliterator)
    : u_transliterator_(u_transliterator) {}

IcuNormalizer::TermTransformer::~TermTransformer() {
  if (u_transliterator_ != nullptr) {
    utrans_close(u_transliterator_);
  }
}

IcuNormalizer::TermTransformer::TransformResult
IcuNormalizer::TermTransformer::Transform(const std::string_view term) const {
  auto utf16_term_or = i18n_utils::Utf8ToUtf16(term);
  if (!utf16_term_or.ok()) {
    ICING_VLOG(0) << "Failed to convert UTF8 term '" << term << "' to UTF16";
    return {std::string(term)};
  }
  std::u16string utf16_term = std::move(utf16_term_or).ValueOrDie();
  UErrorCode status = U_ZERO_ERROR;
  int utf16_term_desired_length = utf16_term.length();
  int limit = utf16_term.length();
  utrans_transUChars(u_transliterator_, &utf16_term[0],
                     &utf16_term_desired_length, utf16_term.length(),
                     /*start=*/0, &limit, &status);

  // For most cases, one Unicode character is normalized to exact one Unicode
  // character according to our transformation rules. However, there could be
  // some rare cases where the normalized text is longer than the original
  // one. E.g. "¼" (1 character) -> "1/4" (3 characters). That causes a buffer
  // overflow error and we need to increase our buffer size and try again.
  if (status == U_BUFFER_OVERFLOW_ERROR) {
    // 'utf16_term_desired_length' has already been set to the desired value
    // by utrans_transUChars(), here we increase the buffer size to that
    // value.
    //
    // NOTE: we need to call resize() but not reserve() because values can't
    // be set at positions after length().
    int original_content_length = utf16_term.length();
    utf16_term.resize(utf16_term_desired_length);
    utf16_term_desired_length = original_content_length;
    limit = original_content_length;
    status = U_ZERO_ERROR;
    utrans_transUChars(u_transliterator_, &utf16_term[0],
                       &utf16_term_desired_length, utf16_term.length(),
                       /*start=*/0, &limit, &status);
  }

  if (U_FAILURE(status)) {
    // Failed to transform, return its original form.
    ICING_LOG(WARNING) << "Failed to normalize UTF8 term: " << term;
    return {std::string(term)};
  }
  // Resize the buffer to the desired length returned by utrans_transUChars().
  utf16_term.resize(utf16_term_desired_length);

  auto utf8_term_or = i18n_utils::Utf16ToUtf8(utf16_term);
  if (!utf8_term_or.ok()) {
    ICING_VLOG(0) << "Failed to convert UTF16 term '" << term << "' to UTF8";
    return {std::string(term)};
  }
  std::string utf8_term = std::move(utf8_term_or).ValueOrDie();
  return {std::move(utf8_term)};
}

bool IcuNormalizer::FindNormalizedLatinMatchEndPosition(
    const UNormalizer2* normalizer2, std::string_view term,
    CharacterIterator& char_itr, std::string_view normalized_term,
    CharacterIterator& normalized_char_itr) const {
  if (normalizer2 == nullptr) {
    return false;
  }
  char ascii_char;
  while (char_itr.utf8_index() < term.length() &&
         normalized_char_itr.utf8_index() < normalized_term.length()) {
    UChar32 c = char_itr.GetCurrentChar();
    if (i18n_utils::IsAscii(c)) {
      c = std::tolower(c);
    } else if (DiacriticCharToAscii(normalizer2, c, &ascii_char)) {
      c = std::tolower(ascii_char);
    } else {
      return false;
    }
    UChar32 normalized_c = normalized_char_itr.GetCurrentChar();
    if (c != normalized_c) {
      return true;
    }
    char_itr.AdvanceToUtf32(char_itr.utf32_index() + 1);
    normalized_char_itr.AdvanceToUtf32(normalized_char_itr.utf32_index() + 1);
  }
  return true;
}

CharacterIterator
IcuNormalizer::TermTransformer::FindNormalizedNonLatinMatchEndPosition(
    std::string_view term, CharacterIterator char_itr,
    std::string_view normalized_term) const {
  CharacterIterator normalized_char_itr(normalized_term);
  UErrorCode status = U_ZERO_ERROR;

  constexpr int kUtf16CharBufferLength = 6;
  UChar c16[kUtf16CharBufferLength];
  int32_t c16_length;
  int32_t limit;

  constexpr int kCharBufferLength = 3 * 4;
  char normalized_buffer[kCharBufferLength];
  int32_t c8_length;
  while (char_itr.utf8_index() < term.length() &&
         normalized_char_itr.utf8_index() < normalized_term.length()) {
    UChar32 c = char_itr.GetCurrentChar();
    int c_lenth = i18n_utils::GetUtf8Length(c);
    u_strFromUTF8(c16, kUtf16CharBufferLength, &c16_length,
                  term.data() + char_itr.utf8_index(),
                  /*srcLength=*/c_lenth, &status);
    if (U_FAILURE(status)) {
      break;
    }

    limit = c16_length;
    utrans_transUChars(u_transliterator_, c16, &c16_length,
                       kUtf16CharBufferLength,
                       /*start=*/0, &limit, &status);
    if (U_FAILURE(status)) {
      break;
    }

    u_strToUTF8(normalized_buffer, kCharBufferLength, &c8_length, c16,
                c16_length, &status);
    if (U_FAILURE(status)) {
      break;
    }

    for (int i = 0; i < c8_length; ++i) {
      if (normalized_char_itr.utf8_index() + i >= normalized_term.length() ||
          normalized_buffer[i] !=
              normalized_term[normalized_char_itr.utf8_index() + i]) {
        return char_itr;
      }
    }
    normalized_char_itr.AdvanceToUtf8(normalized_char_itr.utf8_index() +
                                      c8_length);
    char_itr.AdvanceToUtf32(char_itr.utf32_index() + 1);
  }
  if (U_FAILURE(status)) {
    // Failed to transform, return its original form.
    ICING_LOG(WARNING) << "Failed to normalize UTF8 term: " << term;
  }
  return char_itr;
}

CharacterIterator IcuNormalizer::TermTransformer::FindPinyinMatchEndPosition(
    std::string_view term, CharacterIterator char_itr,
    std::string_view pinyin_query) const {
  CharacterIterator query_char_itr(pinyin_query);
  UErrorCode status = U_ZERO_ERROR;

  constexpr int kUtf16CharBufferLength = 16;
  UChar c16[kUtf16CharBufferLength];
  int32_t c16_length;
  int32_t limit;

  constexpr int kCharBufferLength = 32;
  char normalized_buffer[kCharBufferLength];
  int32_t c8_length;
  while (char_itr.utf8_index() < term.length() &&
         query_char_itr.utf8_index() < pinyin_query.length()) {
    // Skip any whitespace in query to align space-separated syllables.
    while (query_char_itr.utf8_index() < pinyin_query.length() &&
           pinyin_query[query_char_itr.utf8_index()] == ' ') {
      query_char_itr.AdvanceToUtf8(query_char_itr.utf8_index() + 1);
    }
    if (query_char_itr.utf8_index() >= pinyin_query.length()) {
      break;
    }

    UChar32 c = char_itr.GetCurrentChar();
    if (!IsHanzi(c)) {
      break;
    }
    int c_length = i18n_utils::GetUtf8Length(c);
    u_strFromUTF8(c16, kUtf16CharBufferLength, &c16_length,
                  term.data() + char_itr.utf8_index(),
                  /*srcLength=*/c_length, &status);
    if (U_FAILURE(status)) {
      break;
    }

    limit = c16_length;
    utrans_transUChars(u_transliterator_, c16, &c16_length,
                       kUtf16CharBufferLength,
                       /*start=*/0, &limit, &status);
    if (U_FAILURE(status)) {
      break;
    }

    u_strToUTF8(normalized_buffer, kCharBufferLength, &c8_length, c16,
                c16_length, &status);
    if (U_FAILURE(status)) {
      break;
    }

    // Trim any leading or trailing spaces in the transformed buffer.
    int norm_start = 0;
    while (norm_start < c8_length && normalized_buffer[norm_start] == ' ') {
      ++norm_start;
    }
    int norm_end = c8_length;
    while (norm_end > norm_start && normalized_buffer[norm_end - 1] == ' ') {
      --norm_end;
    }
    int effective_length = norm_end - norm_start;

    for (int i = 0; i < effective_length; ++i) {
      if (query_char_itr.utf8_index() + i >= pinyin_query.length() ||
          normalized_buffer[norm_start + i] !=
              pinyin_query[query_char_itr.utf8_index() + i]) {
        // Query term ended mid-syllable or mismatched. Only complete syllable
        // matches are valid for Pinyin, so do not include this character.
        return char_itr;
      }
    }
    query_char_itr.AdvanceToUtf8(query_char_itr.utf8_index() +
                                 effective_length);
    char_itr.AdvanceToUtf32(char_itr.utf32_index() + 1);
  }
  if (U_FAILURE(status)) {
    ICING_LOG(WARNING) << "Failed to transliterate UTF8 Hanzi term: " << term;
  }
  return char_itr;
}

CharacterIterator IcuNormalizer::FindNormalizedMatchEndPosition(
    std::string_view term, std::string_view normalized_term) const {
  UErrorCode status = U_ZERO_ERROR;
  // ICU manages the singleton instance
  const UNormalizer2* normalizer2 = unorm2_getNFCInstance(&status);
  if (U_FAILURE(status)) {
    ICING_LOG(WARNING) << "Failed to create a UNormalizer2 instance";
  }

  CharacterIterator char_itr(term);
  CharacterIterator normalized_char_itr(normalized_term);
  if (FindNormalizedLatinMatchEndPosition(
          normalizer2, term, char_itr, normalized_term, normalized_char_itr)) {
    return char_itr;
  }
  // Some portion of term couldn't be normalized via
  // FindNormalizedLatinMatchEndPosition. Use term_transformer to handle this
  // portion.
  std::string_view rest_normalized_term =
      normalized_term.substr(normalized_char_itr.utf8_index());
  CharacterIterator match_end =
      term_transformer_->FindNormalizedNonLatinMatchEndPosition(
          term, char_itr, rest_normalized_term);
  if (match_end.utf8_index() > char_itr.utf8_index()) {
    return match_end;
  }
  if (pinyin_transformer_ != nullptr) {
    return pinyin_transformer_->FindPinyinMatchEndPosition(
        term, char_itr, rest_normalized_term);
  }
  return match_end;
}

}  // namespace lib
}  // namespace icing
