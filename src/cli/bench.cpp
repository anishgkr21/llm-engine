// llm_bench: benchmarks of the GPU engine (DESIGN.md D27). Built only with -DLLM_CUDA=ON.
//
//   llm_bench decode    --model M.bin --out F [--contexts 128,512,1024,2016] [--steps 32] [--reps 5] [--warmup 5]
//   llm_bench prefill   --model M.bin --out F [--lengths 16,128,512,1024,2048] [--reps 5]
//   llm_bench breakdown --model M.bin --out F [--contexts 128,2016] [--steps 8] [--reps 5] [--warmup 5]
//   llm_bench profile   --model M.bin --out F [--context 128]
//   llm_bench bandwidth --out F [--mib 1024] [--reps 20] [--warmup 3]
//   (one command line each; no trailing backslashes here)
//
// Appends one JSON object per configuration (one line each) to --out, with every raw
// timing, and prints a short summary. bench/run_bench.py turns the records into tables.
//
// decode:    per context L and repetition: reset, prefill L tokens (not timed), then time
//            `steps` greedy steps at positions L .. L+steps-1. A step is forward() of one
//            token (kernels plus the logits copy) and the host argmax; its token is fed back.
//            GPU time: CUDA events around forward(). Wall time: steady_clock around the step.
//            Warmup per context: one prefill plus `warmup` steps, discarded.
// prefill:   per prompt length T: time from forward() of T tokens (last-row logits) to the
//            first token chosen (TTFT). Warmup: one prefill per length, discarded.
// breakdown: decode with an EventRecorder attached: per step, each op's time summed over
//            the layers (D27's op names), and the step's GPU and wall time.
// profile:   prefill `context` tokens and 2 steps, reset, prefill again, then one decode step
//            between cudaProfilerStart and cudaProfilerStop, for nsys/ncu (no timing).
// bandwidth: the ceiling: a read-only float4 kernel over `mib` MiB, and a device-to-device
//            cudaMemcpy of the same size (read + write bytes), each timed with CUDA events.
// Prompt ids are (7919 t + 17) mod vocab: no kernel branches on values (D27).
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/bench_kernels.h"
#include "model/gpu_model.h"
#include "model/weights.h"
#include "runtime/cuda_check.h"
#include "runtime/device.h"
#include "runtime/device_buffer.h"
#include "runtime/event_recorder.h"
#include "runtime/sampler.h"

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void usage(const std::string& msg) {
  std::fprintf(stderr,
               "error: %s\nusage: llm_bench decode|prefill|breakdown|profile|bandwidth --out FILE "
               "[--model M.bin] [--contexts L,..] [--lengths T,..] [--context L] [--steps N] [--reps N] "
               "[--warmup N] [--mib N]\n",
               msg.c_str());
  std::exit(2);
}

std::vector<int> parse_list(const std::string& s, const char* what) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    try {
      size_t used = 0;
      const int v = std::stoi(item, &used);
      if (used != item.size()) throw std::invalid_argument(item);
      out.push_back(v);
    } catch (const std::exception&) {
      usage(std::string("bad ") + what + " '" + s + "'");
    }
  }
  if (out.empty()) usage(std::string("empty ") + what);
  return out;
}

int parse_int(const std::string& s, const char* what) { return parse_list(s, what).at(0); }

// ---- JSON (numbers, strings without special characters, arrays)

std::string num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

std::string str(const std::string& s) { return "\"" + s + "\""; }

template <typename T>
std::string arr(const std::vector<T>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + num(static_cast<double>(v[i]));
  return s + "]";
}

std::string arr2(const std::vector<std::vector<double>>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + arr(v[i]);
  return s + "]";
}

// ---- the device and the model

std::string device_json(const llm::DeviceInfo& d) {
  return "{\"name\":" + str(d.name) + ",\"sm_count\":" + num(d.sm_count) +
         ",\"peak_bandwidth_gbs\":" + num(d.peak_bandwidth_gbs()) + ",\"l2_cache_bytes\":" + num(d.l2_cache_bytes) +
         ",\"memory_clock_khz\":" + num(d.memory_clock_khz) + ",\"bus_width_bits\":" + num(d.memory_bus_width_bits) +
         ",\"driver_version\":" + num(d.driver_version) + ",\"runtime_version\":" + num(d.runtime_version) +
         ",\"nvcc\":" + str(llm::nvcc_version()) + "}";
}

// Compulsory bytes a decode step reads (D27): every weight once (the lm_head included; one
// embedding row), plus 2 * kv_dim floats per layer for each cached position.
uint64_t weight_bytes(const llm::ModelConfig& c) {
  const uint64_t dim = c.dim, q = c.q_dim(), kv = c.kv_dim(), hid = c.hidden_dim;
  const uint64_t per_layer = q * dim + 2 * kv * dim + dim * q + 3 * hid * dim + 2 * dim;
  return 4 * (c.n_layers * per_layer + dim /*final norm*/ + uint64_t(c.vocab_size) * dim /*lm_head*/ +
              dim /*embedding row*/);
}

uint64_t kv_bytes_per_position(const llm::ModelConfig& c) { return 4ull * c.n_layers * 2 * c.kv_dim(); }

struct Loaded {
  std::unique_ptr<llm::GpuModel> model;
  uint64_t file_data_bytes = 0;
  size_t footprint_bytes = 0;  // cudaMemGetInfo free before minus free after construction
  std::string json;            // common fields for every record
};

Loaded load(const std::string& path, const llm::DeviceInfo& dev) {
  Loaded L;
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  {
    const llm::WeightFile file = llm::WeightFile::load(path);  // host copy freed after the upload
    L.file_data_bytes = file.data_size();
    L.model = std::make_unique<llm::GpuModel>(file, llm::GpuModel::kMaxSeq);
  }
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  L.footprint_bytes = free0 - free1;
  const llm::ModelConfig& c = L.model->config();
  L.json = "\"device\":" + device_json(dev) + ",\"model\":{\"path\":" + str(path) + ",\"dim\":" + num(c.dim) +
           ",\"n_layers\":" + num(c.n_layers) + ",\"vocab\":" + num(c.vocab_size) +
           ",\"file_data_bytes\":" + num(static_cast<double>(L.file_data_bytes)) +
           ",\"weight_bytes\":" + num(static_cast<double>(weight_bytes(c))) +
           ",\"kv_bytes_per_position\":" + num(static_cast<double>(kv_bytes_per_position(c))) +
           ",\"max_seq\":" + num(L.model->max_seq()) + "},\"device_footprint_bytes\":" +
           num(static_cast<double>(L.footprint_bytes)) + ",\"device_total_bytes\":" + num(static_cast<double>(total));
  std::printf("model: %s, %d layers; weights read per token %.4f GB (file data %.4f GB); KV %llu bytes per position; "
              "device footprint %.1f MiB\n",
              path.c_str(), c.n_layers, weight_bytes(c) / 1e9, L.file_data_bytes / 1e9,
              static_cast<unsigned long long>(kv_bytes_per_position(c)), L.footprint_bytes / 1048576.0);
  return L;
}

std::vector<int32_t> prompt_ids(int T, int vocab) {
  std::vector<int32_t> ids(T);
  for (int t = 0; t < T; ++t) ids[t] = static_cast<int32_t>((7919ll * t + 17) % vocab);
  return ids;
}

// Two reusable events around a call on the default stream.
struct EventPair {
  cudaEvent_t a = nullptr, b = nullptr;
  EventPair() {
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
  }
  ~EventPair() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  EventPair(const EventPair&) = delete;
  EventPair& operator=(const EventPair&) = delete;
  float ms() const {
    float v = 0.0f;
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&v, a, b));
    return v;
  }
};

double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n == 0 ? 0.0 : (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

// One greedy decode step at pos: returns the next token; fills GPU and wall ms.
int32_t step(llm::GpuModel& m, int32_t tok, int pos, std::vector<float>& logits, EventPair& ev, double* gpu_ms,
             double* wall_ms) {
  const auto t0 = Clock::now();
  CUDA_CHECK(cudaEventRecord(ev.a, 0));
  m.forward(&tok, 1, pos, logits.data(), false);
  CUDA_CHECK(cudaEventRecord(ev.b, 0));
  const int32_t next = static_cast<int32_t>(llm::argmax(logits.data(), static_cast<int>(logits.size())));
  if (wall_ms) *wall_ms = since_ms(t0);
  if (gpu_ms) *gpu_ms = ev.ms();
  return next;
}

// Reset, prefill L prompt tokens (untimed), return the first generated token.
int32_t prefill(llm::GpuModel& m, int L, std::vector<float>& logits) {
  m.reset();
  const std::vector<int32_t> ids = prompt_ids(L, m.config().vocab_size);
  m.forward(ids.data(), L, 0, logits.data(), false);
  return static_cast<int32_t>(llm::argmax(logits.data(), static_cast<int>(logits.size())));
}

void check_room(const llm::GpuModel& m, int L, int steps) {
  if (L < 1 || L + steps > m.max_seq()) {
    usage("context " + std::to_string(L) + " + " + std::to_string(steps) + " steps exceeds max_seq " +
          std::to_string(m.max_seq()));
  }
}

struct Options {
  std::string model, out;
  std::vector<int> contexts, lengths;
  int context = 128, steps = -1, reps = 5, warmup = -1, mib = 1024;
};

void write(std::ofstream& f, const std::string& json) {
  f << json << "\n";
  f.flush();
}

void run_decode(const Options& o, Loaded& L, std::ofstream& f, bool breakdown) {
  llm::GpuModel& m = *L.model;
  std::vector<float> logits(m.config().vocab_size);
  EventPair ev;
  llm::EventRecorder rec;
  const int steps = o.steps > 0 ? o.steps : (breakdown ? 8 : 32);
  const int warmup = o.warmup >= 0 ? o.warmup : 5;
  for (const int ctx : o.contexts) {
    check_room(m, ctx, std::max(steps, warmup));
    m.set_recorder(breakdown ? &rec : nullptr);
    int32_t tok = prefill(m, ctx, logits);  // warmup
    for (int s = 0; s < warmup; ++s) tok = step(m, tok, ctx + s, logits, ev, nullptr, nullptr);
    std::vector<std::vector<double>> gpu(o.reps), wall(o.reps);
    std::string ops_json = "[";  // breakdown: per rep, per step, {op: [ms summed over layers, count]}
    for (int r = 0; r < o.reps; ++r) {
      tok = prefill(m, ctx, logits);
      ops_json += (r ? ",[" : "[");
      for (int s = 0; s < steps; ++s) {
        double g = 0, w = 0;
        tok = step(m, tok, ctx + s, logits, ev, &g, &w);
        gpu[r].push_back(g);
        wall[r].push_back(w);
        if (breakdown) {
          std::map<std::string, std::pair<double, int>> sum;
          std::vector<std::string> order;
          for (const auto& e : rec.read()) {
            if (!sum.count(e.op)) order.push_back(e.op);
            sum[e.op].first += e.ms;
            sum[e.op].second += 1;
          }
          std::string so = "{";
          for (size_t i = 0; i < order.size(); ++i) {
            so += (i ? "," : "") + str(order[i]) + ":[" + num(sum[order[i]].first) + "," + num(sum[order[i]].second) + "]";
          }
          ops_json += (s ? "," : "") + so + "}";
        }
      }
      ops_json += "]";
    }
    ops_json += "]";
    m.set_recorder(nullptr);
    std::vector<double> med;
    for (const auto& g : gpu) med.push_back(median(g));
    std::string rec_json = std::string("{\"mode\":") + str(breakdown ? "breakdown" : "decode") + ",\"context\":" +
                           num(ctx) + ",\"steps\":" + num(steps) + ",\"reps\":" + num(o.reps) +
                           ",\"warmup_steps\":" + num(warmup) + "," + L.json + ",\"gpu_ms\":" + arr2(gpu) +
                           ",\"wall_ms\":" + arr2(wall);
    if (breakdown) rec_json += ",\"ops\":" + ops_json;
    write(f, rec_json + "}");
    std::printf("%s L=%d: median GPU time per step %.3f ms (per-rep medians %.3f .. %.3f)\n",
                breakdown ? "breakdown" : "decode", ctx, median(med), *std::min_element(med.begin(), med.end()),
                *std::max_element(med.begin(), med.end()));
  }
}

void run_prefill(const Options& o, Loaded& L, std::ofstream& f) {
  llm::GpuModel& m = *L.model;
  std::vector<float> logits(m.config().vocab_size);
  EventPair ev;
  for (const int T : o.lengths) {
    check_room(m, T, 0);
    const std::vector<int32_t> ids = prompt_ids(T, m.config().vocab_size);
    std::vector<double> gpu, wall;
    for (int r = -1; r < o.reps; ++r) {  // r = -1: warmup
      m.reset();
      const auto t0 = Clock::now();
      CUDA_CHECK(cudaEventRecord(ev.a, 0));
      m.forward(ids.data(), T, 0, logits.data(), false);
      CUDA_CHECK(cudaEventRecord(ev.b, 0));
      (void)llm::argmax(logits.data(), static_cast<int>(logits.size()));
      const double w = since_ms(t0);
      const double g = ev.ms();
      if (r >= 0) {
        gpu.push_back(g);
        wall.push_back(w);
      }
    }
    write(f, "{\"mode\":\"prefill\",\"length\":" + num(T) + ",\"reps\":" + num(o.reps) + "," + L.json +
                 ",\"gpu_ms\":" + arr(gpu) + ",\"wall_ms\":" + arr(wall) + "}");
    std::printf("prefill T=%d: median TTFT %.2f ms (GPU %.2f ms)\n", T, median(wall), median(gpu));
  }
}

void run_profile(const Options& o, Loaded& L, std::ofstream& f) {
  llm::GpuModel& m = *L.model;
  std::vector<float> logits(m.config().vocab_size);
  EventPair ev;
  check_room(m, o.context, 2);
  int32_t tok = prefill(m, o.context, logits);
  tok = step(m, tok, o.context, logits, ev, nullptr, nullptr);
  (void)step(m, tok, o.context + 1, logits, ev, nullptr, nullptr);
  tok = prefill(m, o.context, logits);
  CUDA_CHECK(cudaProfilerStart());
  (void)step(m, tok, o.context, logits, ev, nullptr, nullptr);
  CUDA_CHECK(cudaProfilerStop());
  write(f, "{\"mode\":\"profile\",\"context\":" + num(o.context) + "," + L.json + "}");
  std::printf("profile: one decode step at position %d between cudaProfilerStart and cudaProfilerStop\n", o.context);
}

void run_bandwidth(const Options& o, const llm::DeviceInfo& dev, std::ofstream& f) {
  const size_t bytes = static_cast<size_t>(o.mib) << 20;
  const int threads = 256, blocks = dev.sm_count * 16;
  llm::DeviceBuffer a(bytes), b(bytes), partial(static_cast<size_t>(blocks) * threads * sizeof(float));
  CUDA_CHECK(cudaMemset(a.get(), 0, bytes));
  CUDA_CHECK(cudaMemset(b.get(), 0, bytes));
  EventPair ev;
  const int warmup = o.warmup >= 0 ? o.warmup : 3;
  std::vector<double> read_ms, copy_ms;
  for (int r = -warmup; r < o.reps; ++r) {
    CUDA_CHECK(cudaEventRecord(ev.a, 0));
    llm::cuda::bench_read(a.as<const float>(), static_cast<int64_t>(bytes / 4), partial.as<float>(), blocks, threads);
    CUDA_CHECK(cudaEventRecord(ev.b, 0));
    const double rm = ev.ms();
    CUDA_CHECK(cudaEventRecord(ev.a, 0));
    CUDA_CHECK(cudaMemcpy(b.get(), a.get(), bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(ev.b, 0));
    const double cm = ev.ms();
    if (r >= 0) {
      read_ms.push_back(rm);
      copy_ms.push_back(cm);
    }
  }
  write(f, "{\"mode\":\"bandwidth\",\"bytes\":" + num(static_cast<double>(bytes)) + ",\"reps\":" + num(o.reps) +
               ",\"blocks\":" + num(blocks) + ",\"threads\":" + num(threads) + ",\"device\":" + device_json(dev) +
               ",\"read_ms\":" + arr(read_ms) + ",\"copy_ms\":" + arr(copy_ms) + "}");
  std::printf("bandwidth: read-only kernel %.1f GB/s, device-to-device copy %.1f GB/s (read + write), peak %.1f GB/s\n",
              bytes / median(read_ms) / 1e6, 2.0 * bytes / median(copy_ms) / 1e6, dev.peak_bandwidth_gbs());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) usage("missing mode");
  const std::string mode = argv[1];
  Options o;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) usage("missing value for " + a);
    const std::string v = argv[++i];
    if (a == "--model") o.model = v;
    else if (a == "--out") o.out = v;
    else if (a == "--contexts") o.contexts = parse_list(v, "--contexts");
    else if (a == "--lengths") o.lengths = parse_list(v, "--lengths");
    else if (a == "--context") o.context = parse_int(v, "--context");
    else if (a == "--steps") o.steps = parse_int(v, "--steps");
    else if (a == "--reps") o.reps = parse_int(v, "--reps");
    else if (a == "--warmup") o.warmup = parse_int(v, "--warmup");
    else if (a == "--mib") o.mib = parse_int(v, "--mib");
    else usage("unknown option " + a);
  }
  if (o.out.empty()) usage("--out is required");
  if (o.reps < 1) usage("--reps must be >= 1");
  if (mode != "bandwidth" && o.model.empty()) usage("--model is required for " + mode);
  try {
    const llm::DeviceInfo dev = llm::query_device(0);
    std::printf("device 0: %s, %d SMs, peak %.1f GB/s (from specs)\n", dev.name.c_str(), dev.sm_count,
                dev.peak_bandwidth_gbs());
    std::ofstream f(o.out, std::ios::app);
    if (!f) throw std::runtime_error("cannot open " + o.out);
    if (mode == "bandwidth") {
      if (o.mib < 1) usage("--mib must be >= 1");
      run_bandwidth(o, dev, f);
      return 0;
    }
    if (o.contexts.empty()) o.contexts = mode == "breakdown" ? std::vector<int>{128, 2016} : std::vector<int>{128, 512, 1024, 2016};
    if (o.lengths.empty()) o.lengths = {16, 128, 512, 1024, 2048};
    Loaded L = load(o.model, dev);
    if (mode == "decode") run_decode(o, L, f, false);
    else if (mode == "breakdown") run_decode(o, L, f, true);
    else if (mode == "prefill") run_prefill(o, L, f);
    else if (mode == "profile") run_profile(o, L, f);
    else usage("unknown mode " + mode);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
