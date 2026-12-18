#include "model/tokenizer.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <ios>
#include <iterator>
#include <stdexcept>

namespace llm {

constexpr char Tokenizer::kMagic[8];

namespace {

[[noreturn]] void fail(const std::string& path, const std::string& msg) {
  throw std::runtime_error("tokenizer: " + path + ": " + msg);
}

// Reads little-endian fields from a byte buffer, failing cleanly at the end.
struct Reader {
  const std::string& path;
  const std::vector<char>& buf;
  size_t pos = 0;

  void need(size_t n) {
    if (buf.size() - pos < n) fail(path, "truncated at byte " + std::to_string(pos));
  }
  template <typename T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, buf.data() + pos, sizeof(T));  // little-endian host (checked in tests)
    pos += sizeof(T);
    return v;
  }
  std::string bytes(size_t n) {
    need(n);
    std::string s(buf.data() + pos, n);
    pos += n;
    return s;
  }
};

}  // namespace

Tokenizer Tokenizer::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail(path, "cannot open");
  const std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Reader r{path, buf};
  if (r.bytes(8) != std::string(kMagic, 8)) fail(path, "bad magic; not a tokenizer.bin");
  const uint32_t version = r.get<uint32_t>();
  if (version != kVersion) fail(path, "unsupported version " + std::to_string(version));
  const uint32_t n = r.get<uint32_t>();
  Tokenizer t;
  t.bos_id_ = r.get<int32_t>();
  const uint32_t n_eos = r.get<uint32_t>();
  if (n == 0 || n > (1u << 24)) fail(path, "implausible token count " + std::to_string(n));
  if (n_eos > 64) fail(path, "implausible EOS count " + std::to_string(n_eos));
  for (uint32_t i = 0; i < n_eos; ++i) t.eos_ids_.push_back(r.get<int32_t>());
  t.tokens_.reserve(n);
  t.special_.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    const uint8_t flags = r.get<uint8_t>();
    const uint16_t len = r.get<uint16_t>();
    t.special_.push_back(flags & 1);
    t.tokens_.push_back(r.bytes(len));
  }
  if (r.pos != buf.size()) fail(path, std::to_string(buf.size() - r.pos) + " trailing bytes");
  const auto in_range = [n](int32_t id) { return id >= 0 && static_cast<uint32_t>(id) < n; };
  if (t.bos_id_ != -1 && !in_range(t.bos_id_)) fail(path, "BOS id out of range");
  for (int32_t id : t.eos_ids_) {
    if (!in_range(id)) fail(path, "EOS id " + std::to_string(id) + " out of range");
  }
  return t;
}

bool Tokenizer::is_eos(int32_t id) const {
  return std::find(eos_ids_.begin(), eos_ids_.end(), id) != eos_ids_.end();
}

const std::string& Tokenizer::token(int32_t id) const {
  if (id < 0 || id >= n_tokens()) {
    throw std::runtime_error("tokenizer: token id " + std::to_string(id) + " outside [0, " +
                             std::to_string(n_tokens()) + ")");
  }
  return tokens_[id];
}

bool Tokenizer::is_special(int32_t id) const {
  token(id);  // range check
  return special_[id] != 0;
}

std::string Tokenizer::decode(const int32_t* ids, int n, bool skip_special) const {
  std::string out;
  for (int i = 0; i < n; ++i) {
    if (skip_special && is_special(ids[i])) continue;
    out += token(ids[i]);
  }
  return out;
}

size_t utf8_complete_prefix(const std::string& s) {
  // Look back at most 3 bytes for the lead byte of the last sequence.
  const size_t n = s.size();
  for (size_t back = 1; back <= 3 && back <= n; ++back) {
    const auto c = static_cast<unsigned char>(s[n - back]);
    if ((c & 0xC0) == 0x80) continue;  // continuation byte: keep looking for the lead
    size_t need = 0;                    // total length the lead byte announces
    if ((c & 0xE0) == 0xC0) need = 2;
    else if ((c & 0xF0) == 0xE0) need = 3;
    else if ((c & 0xF8) == 0xF0) need = 4;
    // ASCII, an invalid lead byte, or a complete sequence: nothing to hold back.
    return (need > back) ? n - back : n;
  }
  return n;  // only continuation bytes at the end: cannot be completed, emit as-is
}

std::string StreamDecoder::push(int32_t id) {
  if (!(skip_special_ && tok_.is_special(id))) pending_ += tok_.token(id);
  const size_t k = utf8_complete_prefix(pending_);
  std::string out = pending_.substr(0, k);
  pending_.erase(0, k);
  return out;
}

std::string StreamDecoder::flush() {
  std::string out;
  out.swap(pending_);
  return out;
}

}  // namespace llm
