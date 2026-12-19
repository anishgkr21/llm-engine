#include "model/weights.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <ios>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace llm {

static_assert(sizeof(size_t) == 8, "a 64-bit build is required (model files exceed 4 GB)");
static_assert(sizeof(float) == 4, "float must be 32 bits");

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("model.bin: " + msg); }

template <typename... Args>
std::string cat(const Args&... args) {
  std::ostringstream s;
  (s << ... << args);
  return s.str();
}

std::string shape_str(const std::vector<uint64_t>& shape) {
  std::string s = "(";
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + (shape.size() == 1 ? ",)" : ")");
}

// Reads little-endian values out of a byte buffer with bounds checks. Values are
// copied with memcpy, never by casting the buffer, so alignment never matters.
class ByteReader {
 public:
  ByteReader(const std::vector<uint8_t>& buf, size_t pos) : buf_(buf), pos_(pos) {}

  template <typename T>
  T get() {
    T v;
    need(sizeof v);
    std::memcpy(&v, buf_.data() + pos_, sizeof v);
    pos_ += sizeof v;
    return v;
  }

  std::string get_string(size_t n) {
    need(n);
    std::string s(reinterpret_cast<const char*>(buf_.data() + pos_), n);
    pos_ += n;
    return s;
  }

 private:
  void need(size_t n) const {
    if (n > buf_.size() - pos_) fail(cat("tensor table runs past data_offset=", buf_.size()));
  }
  const std::vector<uint8_t>& buf_;
  size_t pos_;
};

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

}  // namespace

// ---------------------------------------------------------------- small helpers

size_t dtype_size(DType t) {
  switch (t) {
    case DType::F32: return 4;
    case DType::F16: return 2;
    case DType::BF16: return 2;
  }
  return 0;
}

const char* dtype_name(DType t) {
  switch (t) {
    case DType::F32: return "f32";
    case DType::F16: return "f16";
    case DType::BF16: return "bf16";
  }
  return "?";
}

uint64_t TensorInfo::numel() const {
  uint64_t n = 1;
  for (uint64_t d : shape) {
    if (d != 0 && n > std::numeric_limits<uint64_t>::max() / d) fail(cat(name, ": shape overflows"));
    n *= d;
  }
  return n;
}

void validate_config(const ModelConfig& c) {
  const int32_t dims[] = {c.dim, c.n_layers, c.n_heads, c.n_kv_heads,
                          c.head_dim, c.hidden_dim, c.vocab_size, c.max_seq_len};
  for (int32_t d : dims) {
    if (d <= 0) fail("config has a non-positive dimension");
  }
  if (c.n_heads % c.n_kv_heads != 0) {
    fail(cat("n_heads=", c.n_heads, " is not a multiple of n_kv_heads=", c.n_kv_heads));
  }
  if (c.rope_scaling != RopeScaling::None && c.rope_scaling != RopeScaling::Llama3) {
    fail(cat("unknown rope_scaling_type=", static_cast<int32_t>(c.rope_scaling)));
  }
  if (!(c.norm_eps > 0.0f && c.rope_theta > 0.0f)) fail("norm_eps and rope_theta must be positive");
}

std::vector<std::pair<std::string, std::vector<uint64_t>>> expected_tensors(const ModelConfig& c) {
  const uint64_t dim = c.dim, q = c.q_dim(), kv = c.kv_dim(), hid = c.hidden_dim;
  std::vector<std::pair<std::string, std::vector<uint64_t>>> out;
  out.push_back({"model.embed_tokens.weight", {uint64_t(c.vocab_size), dim}});
  for (int32_t i = 0; i < c.n_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    out.push_back({p + "input_layernorm.weight", {dim}});
    out.push_back({p + "self_attn.q_proj.weight", {q, dim}});
    out.push_back({p + "self_attn.k_proj.weight", {kv, dim}});
    out.push_back({p + "self_attn.v_proj.weight", {kv, dim}});
    out.push_back({p + "self_attn.o_proj.weight", {dim, q}});
    out.push_back({p + "post_attention_layernorm.weight", {dim}});
    out.push_back({p + "mlp.gate_proj.weight", {hid, dim}});
    out.push_back({p + "mlp.up_proj.weight", {hid, dim}});
    out.push_back({p + "mlp.down_proj.weight", {dim, hid}});
  }
  out.push_back({"model.norm.weight", {dim}});
  if (!c.tied_embeddings) out.push_back({"lm_head.weight", {uint64_t(c.vocab_size), dim}});
  return out;
}

// ---------------------------------------------------------------- loading

WeightFile WeightFile::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  f.seekg(0, std::ios::end);
  const uint64_t file_size = static_cast<uint64_t>(f.tellg());
  f.seekg(0);

  // Fixed prefix: magic, version, reserved, data_offset.
  std::vector<uint8_t> header(24);
  if (file_size < header.size() || !f.read(reinterpret_cast<char*>(header.data()), 24)) {
    fail(cat("file too small (", file_size, " bytes)"));
  }
  ByteReader prefix(header, 0);
  if (prefix.get_string(8) != std::string(kMagic, 8)) fail("bad magic; not a model.bin");
  const auto version = prefix.get<uint32_t>();
  if (version != kVersion) fail(cat("unsupported version ", version, " (this reader knows ", kVersion, ")"));
  const auto reserved = prefix.get<uint32_t>();
  if (reserved != 0) fail(cat("reserved field is ", reserved, ", expected 0"));
  const auto data_offset = prefix.get<uint64_t>();
  if (data_offset % kDataAlign != 0 || data_offset < kHeaderSize || data_offset > file_size) {
    fail(cat("bad data_offset ", data_offset, " (file is ", file_size, " bytes)"));
  }

  // Whole header: config + tensor table + padding.
  header.resize(data_offset);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(data_offset))) {
    fail("could not read header");
  }

  WeightFile wf;
  ModelConfig& c = wf.config_;
  ByteReader r(header, 24);
  c.dim = r.get<int32_t>();
  c.n_layers = r.get<int32_t>();
  c.n_heads = r.get<int32_t>();
  c.n_kv_heads = r.get<int32_t>();
  c.head_dim = r.get<int32_t>();
  c.hidden_dim = r.get<int32_t>();
  c.vocab_size = r.get<int32_t>();
  c.max_seq_len = r.get<int32_t>();
  c.norm_eps = r.get<float>();
  c.rope_theta = r.get<float>();
  c.rope_scaling = static_cast<RopeScaling>(r.get<int32_t>());
  c.rope_factor = r.get<float>();
  c.rope_low_freq_factor = r.get<float>();
  c.rope_high_freq_factor = r.get<float>();
  c.rope_orig_max_pos = r.get<int32_t>();
  const auto tied = r.get<int32_t>();
  if (tied != 0 && tied != 1) fail(cat("tied_embeddings must be 0 or 1, got ", tied));
  c.tied_embeddings = tied == 1;
  validate_config(c);

  // Tensor table: variable-length entries, walked in order.
  const auto n_tensors = r.get<uint32_t>();
  for (uint32_t i = 0; i < n_tensors; ++i) {
    TensorInfo t;
    t.name = r.get_string(r.get<uint16_t>());
    t.dtype = static_cast<DType>(r.get<uint32_t>());
    const auto ndim = r.get<uint32_t>();
    for (uint32_t d = 0; d < ndim; ++d) t.shape.push_back(r.get<uint64_t>());
    t.offset = r.get<uint64_t>();
    t.nbytes = r.get<uint64_t>();
    if (!wf.index_.emplace(t.name, wf.tensors_.size()).second) fail("duplicate tensor " + t.name);
    wf.tensors_.push_back(std::move(t));
  }

  // Per-tensor checks (DESIGN.md D6).
  const uint64_t data_size = file_size - data_offset;
  for (const TensorInfo& t : wf.tensors_) {
    if (dtype_size(t.dtype) == 0) fail(cat(t.name, ": unknown dtype ", static_cast<uint32_t>(t.dtype)));
    const uint64_t numel = t.numel();
    if (numel > std::numeric_limits<uint64_t>::max() / dtype_size(t.dtype) ||
        t.nbytes != numel * dtype_size(t.dtype)) {
      fail(cat(t.name, ": nbytes=", t.nbytes, ", expected ", numel * dtype_size(t.dtype)));
    }
    if (t.offset % kTensorAlign != 0) {
      fail(cat(t.name, ": offset ", t.offset, " is not a multiple of ", kTensorAlign));
    }
    if (t.offset > data_size || t.nbytes > data_size - t.offset) {
      fail(cat(t.name, ": ends at ", t.offset + t.nbytes, ", data section is ", data_size, " bytes"));
    }
  }

  std::vector<const TensorInfo*> by_offset;
  for (const TensorInfo& t : wf.tensors_) by_offset.push_back(&t);
  std::stable_sort(by_offset.begin(), by_offset.end(),
                   [](const TensorInfo* a, const TensorInfo* b) { return a->offset < b->offset; });
  for (size_t i = 1; i < by_offset.size(); ++i) {
    const TensorInfo& a = *by_offset[i - 1];
    if (a.offset + a.nbytes > by_offset[i]->offset) fail(a.name + " overlaps " + by_offset[i]->name);
  }

  // The tensor set must be exactly what the config implies.
  const auto expected = expected_tensors(c);
  for (const auto& e : expected) {
    auto it = wf.index_.find(e.first);
    if (it == wf.index_.end()) fail("missing tensor " + e.first);
    const TensorInfo& t = wf.tensors_[it->second];
    if (t.shape != e.second) {
      fail(cat(t.name, ": shape ", shape_str(t.shape), ", expected ", shape_str(e.second)));
    }
  }
  if (wf.tensors_.size() != expected.size()) {
    for (const TensorInfo& t : wf.tensors_) {
      const bool known = std::any_of(expected.begin(), expected.end(),
                                     [&](const auto& e) { return e.first == t.name; });
      if (!known) fail("unexpected tensor " + t.name);
    }
  }

  // Read the data section into one aligned buffer, in chunks.
  // new uint8_t[n] (no "()") leaves memory uninitialized: no wasted pass over ~5 GB.
  wf.storage_.reset(new uint8_t[data_size + kDataAlign]);
  const auto raw = reinterpret_cast<uintptr_t>(wf.storage_.get());
  wf.data_ = wf.storage_.get() + (align_up(raw, kDataAlign) - raw);
  wf.data_size_ = data_size;

  constexpr uint64_t kChunk = 64ull << 20;  // 64 MB
  f.seekg(static_cast<std::streamoff>(data_offset));
  for (uint64_t done = 0; done < data_size;) {
    const uint64_t n = std::min(kChunk, data_size - done);
    if (!f.read(reinterpret_cast<char*>(wf.data_ + done), static_cast<std::streamsize>(n))) {
      fail(cat("read failed at data byte ", done, " of ", data_size));
    }
    done += n;
  }
  return wf;
}

const TensorInfo& WeightFile::tensor(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) fail("no tensor named " + name);
  return tensors_[it->second];
}

const void* WeightFile::tensor_data(const std::string& name) const {
  return data_ + tensor(name).offset;
}

ModelWeights WeightFile::weights_at(const uint8_t* base) const {
  for (const TensorInfo& t : tensors_) {
    if (t.dtype != DType::F32) fail(cat(t.name, ": dtype ", dtype_name(t.dtype), "; weights() needs f32"));
  }
  auto f32 = [this, base](const std::string& name) {
    return reinterpret_cast<const float*>(base + tensor(name).offset);
  };

  ModelWeights w;
  w.config = config_;
  w.embed = f32("model.embed_tokens.weight");
  for (int32_t i = 0; i < config_.n_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    LayerWeights l;
    l.attn_norm = f32(p + "input_layernorm.weight");
    l.wq = f32(p + "self_attn.q_proj.weight");
    l.wk = f32(p + "self_attn.k_proj.weight");
    l.wv = f32(p + "self_attn.v_proj.weight");
    l.wo = f32(p + "self_attn.o_proj.weight");
    l.ffn_norm = f32(p + "post_attention_layernorm.weight");
    l.w_gate = f32(p + "mlp.gate_proj.weight");
    l.w_up = f32(p + "mlp.up_proj.weight");
    l.w_down = f32(p + "mlp.down_proj.weight");
    w.layers.push_back(l);
  }
  w.final_norm = f32("model.norm.weight");
  w.lm_head = config_.tied_embeddings ? w.embed : f32("lm_head.weight");
  return w;
}

}  // namespace llm
