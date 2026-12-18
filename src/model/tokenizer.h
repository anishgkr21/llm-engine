// Token decoding from tokenizer.bin (DESIGN.md D3, D16). Encoding stays in Python
// for Phase 1; the C++ encoder arrives before Phase 4.
//
//   llm::Tokenizer tok = llm::Tokenizer::load("weights/llama-3.2-1b.tokenizer.bin");
//   std::string text = tok.decode(ids.data(), n);          // raw bytes, concatenated
//   llm::StreamDecoder stream(tok);
//   for (int id : generated) std::cout << stream.push(id);  // never splits a character
//   std::cout << stream.flush();
//
// Byte-level BPE tokens are arbitrary byte strings: one token can end in the middle
// of a multi-byte UTF-8 character ("é" is 0xC3 0xA9 and may be two tokens).
// decode() just concatenates bytes; StreamDecoder holds back an incomplete trailing
// character until the bytes that finish it arrive. Errors throw std::runtime_error.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llm {

class Tokenizer {
 public:
  static constexpr char kMagic[8] = {'L', 'L', 'M', 'T', 'O', 'K', '\0', '\0'};
  static constexpr uint32_t kVersion = 1;

  static Tokenizer load(const std::string& path);

  int n_tokens() const { return static_cast<int>(tokens_.size()); }
  int bos_id() const { return bos_id_; }  // -1 if none
  const std::vector<int32_t>& eos_ids() const { return eos_ids_; }
  bool is_eos(int32_t id) const;

  // Raw bytes of one token; throws if id is out of range.
  const std::string& token(int32_t id) const;
  bool is_special(int32_t id) const;

  // Concatenated bytes of ids[0..n). Special tokens are written as their text
  // ("<|begin_of_text|>") unless skip_special.
  std::string decode(const int32_t* ids, int n, bool skip_special = false) const;

 private:
  std::vector<std::string> tokens_;
  std::vector<uint8_t> special_;
  int32_t bos_id_ = -1;
  std::vector<int32_t> eos_ids_;
};

// Incremental decode for streaming output. The concatenation of every push() and the
// final flush() equals decode() of all the ids, byte for byte. push() never returns a
// trailing incomplete UTF-8 sequence; it is held back until the next push (or flush).
class StreamDecoder {
 public:
  explicit StreamDecoder(const Tokenizer& tok, bool skip_special = false)
      : tok_(tok), skip_special_(skip_special) {}

  std::string push(int32_t id);
  std::string flush();  // whatever is held back, even if incomplete

 private:
  const Tokenizer& tok_;
  bool skip_special_;
  std::string pending_;
};

// Length of the longest prefix of s that does not end inside an incomplete UTF-8
// sequence: a trailing lead byte whose continuation bytes have not all arrived.
// Bytes that can never become valid UTF-8 are not held back.
size_t utf8_complete_prefix(const std::string& s);

}  // namespace llm
