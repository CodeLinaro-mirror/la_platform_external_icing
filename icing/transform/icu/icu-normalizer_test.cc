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

#include <memory>
#include <string>
#include <string_view>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "icing/testing/common-matchers.h"
#include "icing/testing/test-data.h"
#include "icing/transform/normalizer-factory.h"
#include "icing/transform/normalizer-options.h"
#include "icing/transform/normalizer.h"
#include "icing/util/icu-data-file-helper.h"

namespace icing {
namespace lib {
namespace {
using ::testing::Eq;

class IcuNormalizerTest : public testing::Test {
 protected:
  void SetUp() override {
    ICING_ASSERT_OK(
        // File generated via icu_data_file rule in //icing/BUILD.
        icu_data_file_helper::SetUpIcuDataFile(
            GetTestFilePath("icing/icu.dat")));

    NormalizerRulesConfig rules_config = {
        /*enable_pinyin_normalization=*/true};
    NormalizerOptions options(/*max_term_byte_size=*/1024,
                              /*enable_icu_normalizer=*/true, rules_config);
    ICING_ASSERT_OK_AND_ASSIGN(normalizer_,
                               normalizer_factory::Create(options));
  }

  std::unique_ptr<Normalizer> normalizer_;
};

TEST_F(IcuNormalizerTest, SuccessfulIcuNormalizerSetsOkStatus) {
  StatusProto icu_normalizer_creation_status;
  NormalizerOptions options(/*max_term_byte_size=*/1024);
  ICING_ASSERT_OK_AND_ASSIGN(
      auto normalizer,
      normalizer_factory::Create(options, &icu_normalizer_creation_status));
  EXPECT_THAT(icu_normalizer_creation_status.code(), Eq(StatusProto::OK));
}

TEST_F(IcuNormalizerTest, Creation) {
  NormalizerOptions options1(/*max_term_byte_size=*/5);
  EXPECT_THAT(normalizer_factory::Create(options1), IsOk());

  NormalizerOptions options2(/*max_term_byte_size=*/0);
  EXPECT_THAT(normalizer_factory::Create(options2),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));

  NormalizerOptions options3(/*max_term_byte_size=*/-1);
  EXPECT_THAT(normalizer_factory::Create(options3),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
}

// Strings that are already normalized won't change if normalized again.
TEST_F(IcuNormalizerTest, AlreadyNormalized) {
  EXPECT_THAT(normalizer_->NormalizeTerm("", /*is_query_term=*/false),
              EqualsNormalizedTerm(""));
  EXPECT_THAT(
      normalizer_->NormalizeTerm("hello world", /*is_query_term=*/false),
      EqualsNormalizedTerm("hello world"));
  EXPECT_THAT(normalizer_->NormalizeTerm("キャンパス", /*is_query_term=*/false),
              EqualsNormalizedTerm("キャンパス"));
  EXPECT_THAT(normalizer_->NormalizeTerm("안녕하세요", /*is_query_term=*/false),
              EqualsNormalizedTerm("안녕하세요"));
}

TEST_F(IcuNormalizerTest, UppercaseToLowercase) {
  EXPECT_THAT(normalizer_->NormalizeTerm("MDI", /*is_query_term=*/false),
              EqualsNormalizedTerm("mdi"));
  EXPECT_THAT(normalizer_->NormalizeTerm("Icing", /*is_query_term=*/false),
              EqualsNormalizedTerm("icing"));
}

TEST_F(IcuNormalizerTest, LatinLetterRemoveAccent) {
  EXPECT_THAT(normalizer_->NormalizeTerm("Zürich", /*is_query_term=*/false),
              EqualsNormalizedTerm("zurich"));
  EXPECT_THAT(normalizer_->NormalizeTerm("après-midi", /*is_query_term=*/false),
              EqualsNormalizedTerm("apres-midi"));
  EXPECT_THAT(
      normalizer_->NormalizeTerm("Buenos días", /*is_query_term=*/false),
      EqualsNormalizedTerm("buenos dias"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ÀÁÂÃÄÅĀĂĄḀḁàáâãäåāăą",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("aaaaaaaaaaaaaaaaaaaa"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ḂḄḆḃḅḇ", /*is_query_term=*/false),
              EqualsNormalizedTerm("bbbbbb"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ÇĆĈĊČḈḉćĉċčç",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("cccccccccccc"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ÐĎĐḊḌḎḐḒḋḍḏḑḓďđ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("ddddddddddddddd"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ÈÉÊËĒĔĖĘḔḖḘḚḜḕḗḙḛḝèéêëēĕėęě",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("eeeeeeeeeeeeeeeeeeeeeeeeeee"));
  EXPECT_THAT(normalizer_->NormalizeTerm("Ḟḟ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ff"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ĜĞĠĢḠḡĝğġģ", /*is_query_term=*/false),
              EqualsNormalizedTerm("gggggggggg"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ĤḢḤḦḨḪḣḥḧḩḫĥẖ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("hhhhhhhhhhhhh"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ÌÍÎÏĨĪĬḬḭḯìíîïĩīĭ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("iiiiiiiiiiiiiiiii"));
  EXPECT_THAT(normalizer_->NormalizeTerm("Ĵĵ", /*is_query_term=*/false),
              EqualsNormalizedTerm("jj"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ĶḰḲḴḵḱḳķ", /*is_query_term=*/false),
              EqualsNormalizedTerm("kkkkkkkk"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ĹĻĽḶḸḼḷḹḻḽĺļľ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("lllllllllllll"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ḾṀṂḿṁṃ", /*is_query_term=*/false),
              EqualsNormalizedTerm("mmmmmm"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ÑŃŅŇṄṆṈṊṅṇṉṋñńņň",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("nnnnnnnnnnnnnnnn"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ŌŎŐÒÓÔÕÖṌṎṐṒṍṏṑṓòóôõöōŏő",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("oooooooooooooooooooooooo"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ṔṖṕṗ", /*is_query_term=*/false),
              EqualsNormalizedTerm("pppp"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ŔŖŘṘṚṜṞṙṛṝṟŕŗř",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("rrrrrrrrrrrrrr"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ŚŜŞŠȘṠṢṤṦṨṡṣṥṧṩșśŝşš",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("ssssssssssssssssssss"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ŢŤȚṪṬṮṰṫṭṯṱțţť",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("tttttttttttttt"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ŨŪŬÙÚÛÜṲṴṶṸṺṳṵṷṹṻùúûüũūŭ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("uuuuuuuuuuuuuuuuuuuuuuuu"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ṼṾṽṿ", /*is_query_term=*/false),
              EqualsNormalizedTerm("vvvv"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ŴẀẂẄẆẈẁẃẅẇẉŵ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("wwwwwwwwwwww"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ẊẌẋẍ", /*is_query_term=*/false),
              EqualsNormalizedTerm("xxxx"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ÝŶŸẎẏŷýÿ", /*is_query_term=*/false),
              EqualsNormalizedTerm("yyyyyyyy"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ŹŻŽẐẒẔẑẓẕźżž",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("zzzzzzzzzzzz"));
  EXPECT_THAT(normalizer_->NormalizeTerm("Barış", /*is_query_term=*/false),
              EqualsNormalizedTerm("baris"));
}

TEST_F(IcuNormalizerTest, GreekLetterRemoveAccent) {
  EXPECT_THAT(normalizer_->NormalizeTerm("kαλημέρα", /*is_query_term=*/false),
              EqualsNormalizedTerm("kαλημερα"));
  EXPECT_THAT(normalizer_->NormalizeTerm("εγγραφή", /*is_query_term=*/false),
              EqualsNormalizedTerm("εγγραφη"));
  EXPECT_THAT(
      normalizer_->NormalizeTerm(
          "ἈἉἊἋἌἍἎἏᾈᾉᾊᾋᾌᾍᾎᾏᾸᾹᾺΆᾼἀἁἂἃἄἅἆἇὰάᾀᾁᾂᾃᾄᾅᾆᾇᾰᾱᾲᾳᾴᾶᾷ",
          /*is_query_term=*/false),
      EqualsNormalizedTerm("αααααααααααααααααααααααααααααααααααααααααααααα"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ἘἙἚἛἜἝῈΈἐἑἒἓἔἕὲέ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("εεεεεεεεεεεεεεεε"));
  EXPECT_THAT(
      normalizer_->NormalizeTerm(
          "ἨἩἪἫἬἭἮἯᾘᾙᾚᾛᾜᾝᾞᾟῊΉῌἠἡἢἣἤἥἦἧὴήᾐᾑᾒᾓᾔᾕᾖᾗῂῃῄῆῇ",
          /*is_query_term=*/false),
      EqualsNormalizedTerm("ηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηηη"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ἸἹἺἻἼἽἾἿῘῙῚΊἰἱἲἳἴἵἶἷὶίῐῑῒΐῖῗ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("ιιιιιιιιιιιιιιιιιιιιιιιιιιιι"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ὈὉὊὋὌὍῸΌὀὁὂὃὄὅὸό",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("οοοοοοοοοοοοοοοο"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ὙὛὝὟῨῩῪΎὐὑὒὓὔὕὖὗὺύῠῡῢΰῦῧ",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("υυυυυυυυυυυυυυυυυυυυυυυυ"));
  EXPECT_THAT(
      normalizer_->NormalizeTerm(
          "ὨὩὪὫὬὭὮὯᾨᾩᾪᾫᾬᾭᾮᾯῺΏῼὠὡὢὣὤὥὦὧὼώᾠᾡᾢᾣᾤᾥᾦᾧῲῳῴῶῷ",
          /*is_query_term=*/false),
      EqualsNormalizedTerm("ωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωωω"));
  EXPECT_THAT(normalizer_->NormalizeTerm("Ῥῤῥ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ρρρ"));
}

// Accent / diacritic marks won't be removed in non-latin chars, e.g. in
// Japanese
TEST_F(IcuNormalizerTest, NonLatinLetterNotRemoveAccent) {
  // Katakana
  EXPECT_THAT(normalizer_->NormalizeTerm("ダヂヅデド", /*is_query_term=*/false),
              EqualsNormalizedTerm("ダヂヅデド"));

  // Our current ICU rules can't handle Hebrew properly, e.g. the accents in
  // "אָלֶף־בֵּית עִבְרִי"
  // will be removed.
}

TEST_F(IcuNormalizerTest, FullWidthCharsToASCII) {
  // Full-width punctuation to ASCII punctuation
  EXPECT_THAT(
      normalizer_->NormalizeTerm("‘’．，！？：“”", /*is_query_term=*/false),
      EqualsNormalizedTerm("''.,!?:\"\""));
  // Full-width 0-9
  EXPECT_THAT(normalizer_->NormalizeTerm("０１２３４５６７８９",
                                         /*is_query_term=*/false),
              EqualsNormalizedTerm("0123456789"));
  // Full-width A-Z
  EXPECT_THAT(normalizer_->NormalizeTerm(
                  "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ",
                  /*is_query_term=*/false),
              EqualsNormalizedTerm("abcdefghijklmnopqrstuvwxyz"));
  // Full-width a-z
  EXPECT_THAT(normalizer_->NormalizeTerm(
                  "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
                  /*is_query_term=*/false),
              EqualsNormalizedTerm("abcdefghijklmnopqrstuvwxyz"));
}

TEST_F(IcuNormalizerTest, IdeographicToASCII) {
  NormalizerOptions options(/*max_term_byte_size=*/1000);
  ICING_ASSERT_OK_AND_ASSIGN(auto normalizer, normalizer_factory::Create(
      options));

  EXPECT_THAT(normalizer->NormalizeTerm("，。", /*is_query_term=*/false),
              EqualsNormalizedTerm(",."));
}

// For Katakana, each character is normalized to its full-width version.
TEST_F(IcuNormalizerTest, KatakanaHalfWidthToFullWidth) {
  EXPECT_THAT(normalizer_->NormalizeTerm("ｶ", /*is_query_term=*/false),
              EqualsNormalizedTerm("カ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ｫ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ォ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ｻ", /*is_query_term=*/false),
              EqualsNormalizedTerm("サ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ﾎ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ホ"));
}

TEST_F(IcuNormalizerTest, HiraganaToKatakana) {
  EXPECT_THAT(normalizer_->NormalizeTerm("あいうえお", /*is_query_term=*/false),
              EqualsNormalizedTerm("アイウエオ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("かきくけこ", /*is_query_term=*/false),
              EqualsNormalizedTerm("カキクケコ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("さしすせそ", /*is_query_term=*/false),
              EqualsNormalizedTerm("サシスセソ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("たちつてと", /*is_query_term=*/false),
              EqualsNormalizedTerm("タチツテト"));
  EXPECT_THAT(normalizer_->NormalizeTerm("なにぬねの", /*is_query_term=*/false),
              EqualsNormalizedTerm("ナニヌネノ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("はひふへほ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ハヒフヘホ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("まみむめも", /*is_query_term=*/false),
              EqualsNormalizedTerm("マミムメモ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("やゆよ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ヤユヨ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("らりるれろ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ラリルレロ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("わゐゑを", /*is_query_term=*/false),
              EqualsNormalizedTerm("ワヰヱヲ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ん", /*is_query_term=*/false),
              EqualsNormalizedTerm("ン"));
  EXPECT_THAT(normalizer_->NormalizeTerm("がぎぐげご", /*is_query_term=*/false),
              EqualsNormalizedTerm("ガギグゲゴ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ざじずぜぞ", /*is_query_term=*/false),
              EqualsNormalizedTerm("ザジズゼゾ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("だぢづでど", /*is_query_term=*/false),
              EqualsNormalizedTerm("ダヂヅデド"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ばびぶべぼ", /*is_query_term=*/false),
              EqualsNormalizedTerm("バビブベボ"));
  EXPECT_THAT(normalizer_->NormalizeTerm("ぱぴぷぺぽ", /*is_query_term=*/false),
              EqualsNormalizedTerm("パピプペポ"));
}

TEST_F(IcuNormalizerTest, HanToPinyin) {
  EXPECT_THAT(normalizer_->NormalizeTerm("戴", /*is_query_term=*/false),
              EqualsNormalizedTerm("戴", "dai"));
  EXPECT_THAT(normalizer_->NormalizeTerm("慧", /*is_query_term=*/false),
              EqualsNormalizedTerm("慧", "hui"));
}

TEST_F(IcuNormalizerTest, SuperscriptAndSubscriptToASCII) {
  EXPECT_THAT(normalizer_->NormalizeTerm("⁹", /*is_query_term=*/false),
              EqualsNormalizedTerm("9"));
  EXPECT_THAT(normalizer_->NormalizeTerm("₉", /*is_query_term=*/false),
              EqualsNormalizedTerm("9"));
}

TEST_F(IcuNormalizerTest, CircledCharsToASCII) {
  EXPECT_THAT(normalizer_->NormalizeTerm("①", /*is_query_term=*/false),
              EqualsNormalizedTerm("1"));
  EXPECT_THAT(normalizer_->NormalizeTerm("Ⓐ", /*is_query_term=*/false),
              EqualsNormalizedTerm("a"));
}

TEST_F(IcuNormalizerTest, RotatedCharsToASCII) {
  EXPECT_THAT(normalizer_->NormalizeTerm("︷", /*is_query_term=*/false),
              EqualsNormalizedTerm("{"));
  EXPECT_THAT(normalizer_->NormalizeTerm("︸", /*is_query_term=*/false),
              EqualsNormalizedTerm("}"));
}

TEST_F(IcuNormalizerTest, SquaredCharsToASCII) {
  EXPECT_THAT(normalizer_->NormalizeTerm("㌀", /*is_query_term=*/false),
              EqualsNormalizedTerm("アパート"));
}

TEST_F(IcuNormalizerTest, FractionsToASCII) {
  EXPECT_THAT(normalizer_->NormalizeTerm("¼", /*is_query_term=*/false),
              EqualsNormalizedTerm(" 1/4"));
  EXPECT_THAT(normalizer_->NormalizeTerm("⅚", /*is_query_term=*/false),
              EqualsNormalizedTerm(" 5/6"));
}

TEST_F(IcuNormalizerTest, CorruptTerm) {
  std::string_view empty_term = "";
  EXPECT_THAT(normalizer_->NormalizeTerm(empty_term, /*is_query_term=*/false),
              EqualsNormalizedTerm(""));
  std::string_view CGJ_term = "\u034F";
  EXPECT_THAT(normalizer_->NormalizeTerm(CGJ_term, /*is_query_term=*/false),
              EqualsNormalizedTerm(""));
  std::string_view null_term = "\0";
  EXPECT_THAT(normalizer_->NormalizeTerm(null_term, /*is_query_term=*/false),
              EqualsNormalizedTerm(""));
}

TEST_F(IcuNormalizerTest, Truncate) {
  {
    NormalizerOptions options(/*max_term_byte_size=*/5);
    ICING_ASSERT_OK_AND_ASSIGN(auto normalizer, normalizer_factory::Create(
        options));

    // Won't be truncated
    EXPECT_THAT(normalizer->NormalizeTerm("hi", /*is_query_term=*/false),
                EqualsNormalizedTerm("hi"));
    EXPECT_THAT(normalizer->NormalizeTerm("hello", /*is_query_term=*/false),
                EqualsNormalizedTerm("hello"));

    // Truncated to length 5.
    EXPECT_THAT(normalizer->NormalizeTerm("hello!", /*is_query_term=*/false),
                EqualsNormalizedTerm("hello"));

    // Each Japanese character has 3 bytes, so truncating to length 5 results in
    // only 1 character.
    EXPECT_THAT(normalizer->NormalizeTerm("キャンパス", /*is_query_term=*/false),
                EqualsNormalizedTerm("キ"));

    // Each Greek character has 2 bytes, so truncating to length 5 results in 2
    // character.
    EXPECT_THAT(normalizer->NormalizeTerm("αβγδε", /*is_query_term=*/false),
                EqualsNormalizedTerm("αβ"));
  }

  {
    NormalizerOptions options(/*max_term_byte_size=*/2);
    ICING_ASSERT_OK_AND_ASSIGN(auto normalizer, normalizer_factory::Create(
        options));
    // The Japanese character has 3 bytes, truncating it results in an empty
    // string.
    EXPECT_THAT(normalizer->NormalizeTerm("キ", /*is_query_term=*/false),
                EqualsNormalizedTerm(""));
  }
}

TEST_F(IcuNormalizerTest, PrefixMatchLength) {
  // Verify that FindNormalizedMatchEndPosition will properly find the length of
  // the prefix match when given a non-normalized term and a normalized term
  // is a prefix of the non-normalized one.
  NormalizerOptions options(/*max_term_byte_size=*/1000);
  ICING_ASSERT_OK_AND_ASSIGN(auto normalizer, normalizer_factory::Create(
      options));

  // Upper to lower
  std::string term = "MDI";
  CharacterIterator match_end =
      normalizer->FindNormalizedMatchEndPosition(term, "md");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("MD"));

  term = "Icing";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "icin");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Icin"));

  // Full-width
  term = "５２５６００";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "525");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("５２５"));

  term = "ＦＵＬＬＷＩＤＴＨ";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "full");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("ＦＵＬＬ"));

  // Hiragana to Katakana
  term = "あいうえお";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "アイ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("あい"));

  term = "かきくけこ";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "カ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("か"));

  // Latin accents
  term = "Zürich";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "zur");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Zür"));

  term = "après-midi";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "apre");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("aprè"));

  term = "Buenos días";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "buenos di");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Buenos dí"));

  term = "BarışIcing";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "baris");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Barış"));

  term = "ÀĄḁáIcing";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "aaaa");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("ÀĄḁá"));

  // Greek accents
  term = "άνθρωπος";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "ανθ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("άνθ"));

  term = "καλημέρα";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "καλημε");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("καλημέ"));

  term = "όχι";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "οχ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("όχ"));

  term = "πότε";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "ποτ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("πότ"));

  term = "ἈἉἊἋIcing";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "αααα");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("ἈἉἊἋ"));
}

TEST_F(IcuNormalizerTest, SharedPrefixMatchLength) {
  // Verify that FindNormalizedMatchEndPosition will properly find the length of
  // the prefix match when given a non-normalized term and a normalized term
  // that share a common prefix.
  NormalizerOptions options(/*max_term_byte_size=*/1000);
  ICING_ASSERT_OK_AND_ASSIGN(auto normalizer, normalizer_factory::Create(
      options));

  // Upper to lower
  std::string term = "MDI";
  CharacterIterator match_end =
      normalizer->FindNormalizedMatchEndPosition(term, "mgm");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("M"));

  term = "Icing";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "icky");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Ic"));

  // Full-width
  term = "５２５６００";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "525788");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("５２５"));

  term = "ＦＵＬＬＷＩＤＴＨ";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "fully");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("ＦＵＬＬ"));

  // Hiragana to Katakana
  term = "あいうえお";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "アイエオ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("あい"));

  term = "かきくけこ";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "カケコ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("か"));

  // Latin accents
  term = "Zürich";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "zurg");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Zür"));

  term = "après-midi";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "apreciate");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("aprè"));

  term = "días";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "diamond");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("día"));

  term = "BarışIcing";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "barismdi");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Barış"));

  // Greek accents
  term = "άνθρωπος";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "ανθν");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("άνθ"));

  term = "καλημέρα";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "καλημεος");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("καλημέ"));

  term = "όχι";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "οχκα");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("όχ"));

  term = "πότε";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "ποτρα");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("πότ"));

  term = "ἈἉἊἋIcing";
  match_end = normalizer->FindNormalizedMatchEndPosition(term, "ααααmdi");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("ἈἉἊἋ"));
}

TEST_F(IcuNormalizerTest, HanziToPinyinTransliteration) {
  EXPECT_THAT(normalizer_->NormalizeTerm("每天", /*is_query_term=*/false),
              EqualsNormalizedTerm("每天", "mei tian"));
  EXPECT_THAT(normalizer_->NormalizeTerm("学习", /*is_query_term=*/false),
              EqualsNormalizedTerm("学习", "xue xi"));

  // Query terms should skip Pinyin transliteration even when enabled.
  EXPECT_THAT(normalizer_->NormalizeTerm("每天", /*is_query_term=*/true),
              EqualsNormalizedTerm("每天"));
}

TEST_F(IcuNormalizerTest, HanziToPinyinTransliterationDisabledByDefault) {
  // By default, Hanzi characters are not transliterated to pinyin.
  NormalizerOptions options(/*max_term_byte_size=*/1024);
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Normalizer> normalizer,
                             normalizer_factory::Create(options));

  EXPECT_THAT(normalizer->NormalizeTerm("每天", /*is_query_term=*/false),
              EqualsNormalizedTerm("每天"));
  EXPECT_THAT(normalizer->NormalizeTerm("学习", /*is_query_term=*/false),
              EqualsNormalizedTerm("学习"));
}

TEST_F(IcuNormalizerTest, HanziToPinyinMatchEndPosition) {
  // Full pinyin with spaces
  std::string term = "每天";
  CharacterIterator match_end =
      normalizer_->FindNormalizedMatchEndPosition(term, "mei tian");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每天"));

  // Continuous pinyin without spaces
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "meitian");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每天"));

  // Single syllable exact match
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "mei");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每"));

  // Incomplete syllable (1 letter) does not match
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "m");
  EXPECT_THAT(match_end.utf8_index(), Eq(0));

  // Incomplete syllable (2 letters) does not match
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "me");
  EXPECT_THAT(match_end.utf8_index(), Eq(0));

  // Prefix crossing syllable boundary with incomplete second syllable matches
  // only the first complete syllable ("每")
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "meit");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每"));

  // Mixed English and Hanzi
  term = "Hello 每天 World";
  match_end =
      normalizer_->FindNormalizedMatchEndPosition(term, "hello mei tian");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("Hello 每天"));

  // Edge Case: Empty term
  term = "";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "mei");
  EXPECT_THAT(match_end.utf8_index(), Eq(0));

  // Edge Case: Empty query
  term = "每天";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "");
  EXPECT_THAT(match_end.utf8_index(), Eq(0));

  // Edge Case: Completely non-matching query
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "beijing");
  EXPECT_THAT(match_end.utf8_index(), Eq(0));

  // Edge Case: Query longer than term's transliteration
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "meitianduo");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每天"));

  // Edge Case: Query with multiple spaces between syllables
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "mei   tian");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每天"));

  // Edge Case: Four-character Chinese phrase ("一心一意" -> "yi xin yi yi")
  term = "一心一意";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "yixinyiyi");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("一心一意"));

  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "yi xin yi yi");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("一心一意"));

  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "yi");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("一"));

  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "yixin");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("一心"));

  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "yixiny");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("一心"));

  // Edge Case: Latin text with Pinyin normalizer enabled still matches
  // correctly
  term = "café world";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "cafe");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("café"));

  // Edge Case: Canonical Hanzi query when Pinyin normalizer is enabled
  term = "每天";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "每");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每"));
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "每天");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每天"));

  // Edge Case: Pinyin with umlauts/diacritics ("女" -> "nü" -> "nu",
  // "绿" -> "lü" -> "lu")
  term = "绿色";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "lu");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("绿"));
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "luse");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("绿色"));

  // Edge Case: Trailing spaces in Pinyin query
  term = "每天";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "mei   ");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每"));

  // Edge Case: When Pinyin normalization is disabled, Pinyin queries do not
  // match Hanzi, while Hanzi queries still match.
  NormalizerOptions default_options(/*max_term_byte_size=*/1024);
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Normalizer> default_normalizer,
                             normalizer_factory::Create(default_options));
  match_end = default_normalizer->FindNormalizedMatchEndPosition("每天", "mei");
  EXPECT_THAT(match_end.utf8_index(), Eq(0));
  match_end = default_normalizer->FindNormalizedMatchEndPosition("每天", "每");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每"));
}

TEST_F(IcuNormalizerTest, PinyinMatchEndPositionStopsAtNonHanzi) {
  // Trailing Latin characters after Hanzi are not matched via Pinyin
  // transliteration.
  std::string term = "每天abc";
  CharacterIterator match_end =
      normalizer_->FindNormalizedMatchEndPosition(term, "meitianabc");
  EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("每天"));

  // Non-Hanzi non-Latin scripts return 0 without Pinyin matching.
  term = "キャンパス";
  match_end = normalizer_->FindNormalizedMatchEndPosition(term, "foo");
  EXPECT_THAT(match_end.utf8_index(), Eq(0));
}

TEST_F(IcuNormalizerTest, PrefixMatchExpandingCharacter) {
  NormalizerOptions options(/*max_term_byte_size=*/1000);
  ICING_ASSERT_OK_AND_ASSIGN(auto default_normalizer,
                             normalizer_factory::Create(options));

  for (const Normalizer* normalizer :
       {default_normalizer.get(), normalizer_.get()}) {
    // Ligature "ﬁ" (U+FB01) expands to "fi" under NFKC.
    std::string term = "\xEF\xAC\x81";
    CharacterIterator match_end =
        normalizer->FindNormalizedMatchEndPosition(term, "f");
    EXPECT_THAT(match_end.utf8_index(), Eq(0));

    // Non-NUL-terminated string_view whose backing buffer has 'i' after 'f'.
    std::string backed_query = "fi";
    std::string_view short_prefix(backed_query.data(), 1);
    match_end = normalizer->FindNormalizedMatchEndPosition(term, short_prefix);
    EXPECT_THAT(match_end.utf8_index(), Eq(0));

    match_end = normalizer->FindNormalizedMatchEndPosition(term, "fi");
    EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("\xEF\xAC\x81"));

    // ASCII prefix followed by expanding ligature: "aﬁ" -> "afi".
    term = "a\xEF\xAC\x81";
    match_end = normalizer->FindNormalizedMatchEndPosition(term, "af");
    EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("a"));

    match_end = normalizer->FindNormalizedMatchEndPosition(term, "afi");
    EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("a\xEF\xAC\x81"));

    // The query ends partway through the second ligature.
    // Only the first fully matched ligature should be included.
    term = "ﬁﬁ";
    match_end = normalizer->FindNormalizedMatchEndPosition(term, "fif");
    EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("ﬁ"));

    // Multi-character ligature "ﬃ" (U+FB03) expands to "ffi".
    term = "\xEF\xAC\x83";
    match_end = normalizer->FindNormalizedMatchEndPosition(term, "f");
    EXPECT_THAT(match_end.utf8_index(), Eq(0));
    match_end = normalizer->FindNormalizedMatchEndPosition(term, "ff");
    EXPECT_THAT(match_end.utf8_index(), Eq(0));
    match_end = normalizer->FindNormalizedMatchEndPosition(term, "ffi");
    EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("\xEF\xAC\x83"));

    // Squared Katakana "㌀" (U+3300) expands to "アパート" (12 UTF-8 bytes).
    term = "㌀";
    match_end = normalizer->FindNormalizedMatchEndPosition(term, "ア");
    EXPECT_THAT(match_end.utf8_index(), Eq(0));
    match_end = normalizer->FindNormalizedMatchEndPosition(term, "アパート");
    EXPECT_THAT(term.substr(0, match_end.utf8_index()), Eq("㌀"));
  }
}

}  // namespace
}  // namespace lib
}  // namespace icing
