// Loads model.bin (DESIGN.md D6) into host memory (DESIGN.md D7).
//
//   llm::WeightFile file = llm::WeightFile::load("weights/model.bin");
//   llm::ModelWeights w = file.weights();   // typed pointers into file's buffer
//   const float* wq0 = w.layers[0].wq;      // [q_dim, dim], row-major
//
// The whole data section is read into one 4096-byte-aligned buffer, and every
// tensor pointer is buffer_base + offset. GPU upload (model/gpu_weights.h, D22)
// copies the same buffer into one device allocation and reuses the same offsets
// through weights_at().
// All errors (bad file, failed validation) throw std::runtime_error.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/config.h"

namespace llm {

enum class DType : uint32_t { F32 = 0, F16 = 1, BF16 = 2 };

size_t dtype_size(DType t);
const char* dtype_name(DType t);

struct TensorInfo {
  std::string name;
  DType dtype = DType::F32;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;  // bytes from the start of the data section
  uint64_t nbytes = 0;

  uint64_t numel() const;
};

// Pointers to one transformer block's weights. Shapes are [out, in], row-major.
struct LayerWeights {
  const float* attn_norm = nullptr;  // [dim]                 input_layernorm
  const float* wq = nullptr;         // [q_dim, dim]
  const float* wk = nullptr;         // [kv_dim, dim]
  const float* wv = nullptr;         // [kv_dim, dim]
  const float* wo = nullptr;         // [dim, q_dim]
  const float* ffn_norm = nullptr;   // [dim]                 post_attention_layernorm
  const float* w_gate = nullptr;     // [hidden_dim, dim]
  const float* w_up = nullptr;       // [hidden_dim, dim]
  const float* w_down = nullptr;     // [dim, hidden_dim]
};

struct ModelWeights {
  ModelConfig config;
  const float* embed = nullptr;       // [vocab_size, dim]
  std::vector<LayerWeights> layers;   // n_layers entries
  const float* final_norm = nullptr;  // [dim]
  const float* lm_head = nullptr;     // [vocab_size, dim]; == embed when tied
};

// Every tensor a Llama model.bin must contain, in file order, with its shape.
// Mirrors expected_tensors() in tools/llmbin.py.
std::vector<std::pair<std::string, std::vector<uint64_t>>> expected_tensors(const ModelConfig& c);

class WeightFile {
 public:
  static constexpr char kMagic[8] = {'L', 'L', 'M', 'E', 'N', 'G', '\0', '\0'};
  static constexpr uint32_t kVersion = 1;
  static constexpr uint64_t kHeaderSize = 92;
  static constexpr uint64_t kTensorAlign = 256;
  static constexpr uint64_t kDataAlign = 4096;

  // Parse, validate, and read the whole data section into host memory.
  static WeightFile load(const std::string& path);

  const ModelConfig& config() const { return config_; }
  const std::vector<TensorInfo>& tensors() const { return tensors_; }  // file order
  const TensorInfo& tensor(const std::string& name) const;              // throws if absent
  const void* tensor_data(const std::string& name) const;

  const uint8_t* data() const { return data_; }  // start of the data section
  uint64_t data_size() const { return data_size_; }

  // Typed f32 pointers for the forward pass. Throws unless every tensor is f32
  // (Phase 1 is f32-only, DESIGN.md D2).
  ModelWeights weights() const { return weights_at(data_); }

  // The same pointers for a copy of the data section at another address, such as a
  // device allocation (D22): each one is base + the tensor's offset. Never
  // dereferences base. Same f32 check as weights().
  ModelWeights weights_at(const uint8_t* base) const;

 private:
  ModelConfig config_;
  std::vector<TensorInfo> tensors_;
  std::unordered_map<std::string, size_t> index_;  // name -> position in tensors_
  std::unique_ptr<uint8_t[]> storage_;             // over-allocated; data_ is aligned inside it
  uint8_t* data_ = nullptr;
  uint64_t data_size_ = 0;
};

}  // namespace llm
