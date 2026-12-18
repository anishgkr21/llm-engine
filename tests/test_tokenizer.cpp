// Unit tests for llm::Tokenizer and llm::StreamDecoder (DESIGN.md D16), on a small
// tokenizer.bin written here. Comparison with Hugging Face is in tests/python/test_tokenizer.py.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/tokenizer.h"
#include "test_framework.h"

namespace {

struct Tok {
  std::string bytes;
  bool special;
};

template <typename T>
void put(std::string& s, T v) {
  s.append(reinterpret_cast<const char*>(&v), sizeof v);
}

std::string file_bytes(const std::vector<Tok>& toks, int32_t bos, const std::vector<int32_t>& eos) {
  std::string s("LLMTOK\0\0", 8);
  put<uint32_t>(s, 1);
  put<uint32_t>(s, static_cast<uint32_t>(toks.size()));
  put<int32_t>(s, bos);
  put<uint32_t>(s, static_cast<uint32_t>(eos.size()));
  for (int32_t e : eos) put<int32_t>(s, e);
  for (const Tok& t : toks) {
    put<uint8_t>(s, t.special ? 1 : 0);
    put<uint16_t>(s, static_cast<uint16_t>(t.bytes.size()));
    s += t.bytes;
  }
  return s;
}

std::string write_temp(const std::string& name, const std::string& data) {
  const std::string path = "test_tokenizer_" + name + ".bin";  // in the working directory
  std::ofstream(path, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));
  return path;
}

// "é" = C3 A9, "東" = E6 9D B1, "🦙" = F0 9F A6 99, split across tokens as BPE can.
const std::vector<Tok> kToks = {
    {"<|bos|>", true},  // 0
    {"Caf", false},     // 1
    {"\xC3", false},    // 2  first byte of é
    {"\xA9", false},    // 3  second byte of é
    {" \xE6\x9D", false},  // 4  space + first two bytes of 東
    {"\xB1!", false},   // 5  last byte of 東 + "!"
    {"\xF0", false},    // 6  🦙 in three pieces
    {"\x9F\xA6", false},  // 7
    {"\x99", false},    // 8
    {"<|eos|>", true},  // 9
    {"", false},        // 10 empty token
};

llm::Tokenizer load_test_tokenizer() {
  return llm::Tokenizer::load(write_temp("ok", file_bytes(kToks, 0, {9})));
}

template <typename F>
bool throws_runtime_error(F&& f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

}  // namespace

TEST(tokenizer_loads_header_and_tokens) {
  llm::Tokenizer t = load_test_tokenizer();
  CHECK(t.n_tokens() == 11);
  CHECK(t.bos_id() == 0);
  CHECK(t.eos_ids().size() == 1 && t.is_eos(9) && !t.is_eos(0));
  CHECK(t.token(4) == " \xE6\x9D");
  CHECK(t.is_special(0) && !t.is_special(1));
  CHECK(throws_runtime_error([&] { t.token(11); }));
  CHECK(throws_runtime_error([&] { t.token(-1); }));
}

TEST(tokenizer_decode_concatenates_bytes) {
  llm::Tokenizer t = load_test_tokenizer();
  const int32_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  CHECK(t.decode(ids, 10) == "<|bos|>Caf\xC3\xA9 \xE6\x9D\xB1!\xF0\x9F\xA6\x99<|eos|>");
  CHECK(t.decode(ids, 10, true) == "Caf\xC3\xA9 \xE6\x9D\xB1!\xF0\x9F\xA6\x99");
}

TEST(stream_decoder_holds_back_incomplete_characters) {
  llm::Tokenizer t = load_test_tokenizer();
  llm::StreamDecoder s(t, true);
  CHECK(s.push(0) == "");               // special, skipped
  CHECK(s.push(1) == "Caf");
  CHECK(s.push(2) == "");               // C3: waits for its second byte
  CHECK(s.push(3) == "\xC3\xA9");       // é complete
  CHECK(s.push(4) == " ");              // space out, E6 9D held
  CHECK(s.push(5) == "\xE6\x9D\xB1!");  // 東 complete
  CHECK(s.push(6) == "");
  CHECK(s.push(10) == "");              // empty token changes nothing
  CHECK(s.push(7) == "");
  CHECK(s.push(8) == "\xF0\x9F\xA6\x99");
  CHECK(s.flush() == "");
}

TEST(stream_decoder_output_equals_decode_for_any_sequence) {
  llm::Tokenizer t = load_test_tokenizer();
  // Every sequence of 4 ids over the vocabulary (11^4), including invalid UTF-8 orders.
  int bad = 0;
  for (int a = 0; a < 11 * 11 * 11 * 11; ++a) {
    const int32_t ids[4] = {a % 11, a / 11 % 11, a / 121 % 11, a / 1331};
    llm::StreamDecoder s(t);
    std::string out;
    for (int32_t id : ids) out += s.push(id);
    out += s.flush();
    if (out != t.decode(ids, 4)) ++bad;
  }
  CHECK(bad == 0);
}

TEST(stream_decoder_flush_returns_incomplete_tail) {
  llm::Tokenizer t = load_test_tokenizer();
  llm::StreamDecoder s(t);
  CHECK(s.push(4) == " ");
  CHECK(s.flush() == "\xE6\x9D");  // generation stopped mid-character
  CHECK(s.flush() == "");
}

TEST(utf8_complete_prefix_cases) {
  using llm::utf8_complete_prefix;
  CHECK(utf8_complete_prefix("") == 0);
  CHECK(utf8_complete_prefix("abc") == 3);
  CHECK(utf8_complete_prefix("a\xC3") == 1);
  CHECK(utf8_complete_prefix("a\xC3\xA9") == 3);
  CHECK(utf8_complete_prefix("a\xF0\x9F\xA6") == 1);
  CHECK(utf8_complete_prefix("a\xF0\x9F\xA6\x99") == 5);
  CHECK(utf8_complete_prefix("a\xA9") == 2);      // stray continuation byte: never completes
  CHECK(utf8_complete_prefix("a\xFF") == 2);      // invalid byte: not held
  CHECK(utf8_complete_prefix("\x9F\xA6\x99") == 3);
}

TEST(tokenizer_rejects_bad_files) {
  std::string good = file_bytes(kToks, 0, {9});
  std::string bad_magic = good;
  bad_magic[0] = 'X';
  std::string bad_version = good;
  bad_version[8] = 2;
  const std::string truncated = good.substr(0, good.size() - 1);
  const std::string trailing = good + "x";
  const std::string bad_eos = file_bytes(kToks, 0, {11});
  const std::string bad_bos = file_bytes(kToks, 12, {9});
  CHECK(throws_runtime_error([&] { llm::Tokenizer::load(write_temp("magic", bad_magic)); }));
  CHECK(throws_runtime_error([&] { llm::Tokenizer::load(write_temp("version", bad_version)); }));
  CHECK(throws_runtime_error([&] { llm::Tokenizer::load(write_temp("trunc", truncated)); }));
  CHECK(throws_runtime_error([&] { llm::Tokenizer::load(write_temp("trail", trailing)); }));
  CHECK(throws_runtime_error([&] { llm::Tokenizer::load(write_temp("eos", bad_eos)); }));
  CHECK(throws_runtime_error([&] { llm::Tokenizer::load(write_temp("bos", bad_bos)); }));
  CHECK(throws_runtime_error([&] { llm::Tokenizer::load("no_such_tokenizer_file.bin"); }));
  for (const char* n : {"ok", "magic", "version", "trunc", "trail", "eos", "bos"}) {
    std::remove(("test_tokenizer_" + std::string(n) + ".bin").c_str());
  }
}
