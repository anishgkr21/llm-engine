// Test helper: load a model.bin with the C++ loader and print what it sees, so
// tests/python/test_loader.py can compare it against an independent numpy read.
//
//   dump_weights model.bin
//
// Output (one item per line, space-separated):
//   config <field> <value>
//   tensor <name> <numel> <checksum> <v0> <v1> <v2> <v3> [alias]
//
// Tensors are reached through ModelWeights (the typed struct the forward pass
// uses), not by name, so this checks every struct field points at the right tensor.
// checksum = sum over i of u32_bits[i] * (i + 1), mod 2^64: it changes if any
// value changes or moves. "alias" marks lm_head sharing embed_tokens' memory.
// On a load error, prints the message to stderr and exits with code 1.
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>

#include "model/config.h"
#include "model/weights.h"

namespace {

uint64_t checksum(const float* p, uint64_t n) {
  uint64_t sum = 0;
  for (uint64_t i = 0; i < n; ++i) {
    uint32_t bits;
    std::memcpy(&bits, p + i, 4);
    sum += static_cast<uint64_t>(bits) * (i + 1);  // unsigned overflow wraps mod 2^64
  }
  return sum;
}

void print_tensor(const llm::WeightFile& file, const std::string& name, const float* p,
                  const std::string& source_name) {
  const uint64_t n = file.tensor(source_name).numel();
  std::cout << "tensor " << name << ' ' << n << ' ' << checksum(p, n);
  for (uint64_t i = 0; i < 4 && i < n; ++i) std::cout << ' ' << p[i];
  if (name != source_name) std::cout << " alias";
  std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: dump_weights model.bin\n";
    return 2;
  }
  try {
    const llm::WeightFile file = llm::WeightFile::load(argv[1]);
    const llm::ModelWeights w = file.weights();
    const llm::ModelConfig& c = w.config;

    std::cout << std::setprecision(9);  // enough digits to round-trip any f32
    std::cout << "config dim " << c.dim << "\nconfig n_layers " << c.n_layers
              << "\nconfig n_heads " << c.n_heads << "\nconfig n_kv_heads " << c.n_kv_heads
              << "\nconfig head_dim " << c.head_dim << "\nconfig hidden_dim " << c.hidden_dim
              << "\nconfig vocab_size " << c.vocab_size << "\nconfig max_seq_len " << c.max_seq_len
              << "\nconfig norm_eps " << c.norm_eps << "\nconfig rope_theta " << c.rope_theta
              << "\nconfig rope_scaling_type " << static_cast<int32_t>(c.rope_scaling)
              << "\nconfig rope_factor " << c.rope_factor
              << "\nconfig rope_low_freq_factor " << c.rope_low_freq_factor
              << "\nconfig rope_high_freq_factor " << c.rope_high_freq_factor
              << "\nconfig rope_orig_max_pos " << c.rope_orig_max_pos
              << "\nconfig tied_embeddings " << (c.tied_embeddings ? 1 : 0) << '\n';

    print_tensor(file, "model.embed_tokens.weight", w.embed, "model.embed_tokens.weight");
    for (int32_t i = 0; i < c.n_layers; ++i) {
      const llm::LayerWeights& l = w.layers[i];
      const std::string p = "model.layers." + std::to_string(i) + ".";
      const std::pair<const char*, const float*> fields[] = {
          {"input_layernorm.weight", l.attn_norm},        {"self_attn.q_proj.weight", l.wq},
          {"self_attn.k_proj.weight", l.wk},              {"self_attn.v_proj.weight", l.wv},
          {"self_attn.o_proj.weight", l.wo},              {"post_attention_layernorm.weight", l.ffn_norm},
          {"mlp.gate_proj.weight", l.w_gate},             {"mlp.up_proj.weight", l.w_up},
          {"mlp.down_proj.weight", l.w_down}};
      for (const auto& fld : fields) print_tensor(file, p + fld.first, fld.second, p + fld.first);
    }
    print_tensor(file, "model.norm.weight", w.final_norm, "model.norm.weight");
    print_tensor(file, "lm_head.weight", w.lm_head,
                 c.tied_embeddings ? "model.embed_tokens.weight" : "lm_head.weight");

    // DESIGN.md D7: the data buffer starts on a 4096 boundary. Tensor offsets are
    // validated as multiples of 256, so every tensor pointer is 256-aligned too.
    const auto base = reinterpret_cast<uintptr_t>(file.data());
    std::cout << "aligned " << ((base % 4096 == 0) ? 1 : 0) << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
