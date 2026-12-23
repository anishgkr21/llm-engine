// llm_bench: benchmarks of the engine (DESIGN.md D27, D28). bench/run_bench.py drives it.
//
//   llm_bench decode    --model M.bin --out F [--backend gpu|cpu] [--contexts 128,512,1024,2016] [--steps 32]
//                       [--reps 5] [--warmup 5] [--budget-s S]
//   llm_bench prefill   --model M.bin --out F [--backend gpu|cpu] [--lengths 16,128,512,1024,2048] [--reps 5]
//                       [--budget-s S]
//   llm_bench breakdown --model M.bin --out F [--contexts 128,2016] [--steps 8] [--reps 5] [--warmup 5]    (gpu)
//   llm_bench profile   --model M.bin --out F [--context 128]                                              (gpu)
//   llm_bench heat      --model M.bin --out F [--seconds 300]                                              (gpu)
//   llm_bench bandwidth --out F [--mib 1024] [--reps 300] [--warmup 3]                                     (gpu)
//   (one command line each)
//
// The CUDA build has both backends (default gpu); the CPU-only build has decode and
// prefill on the CPU engine only. Appends one JSON object per configuration (one line
// each) to --out, with every raw timing, and prints a short summary.
//
// decode:    per context L. GPU: per repetition, reset, prefill L tokens (not timed), then
//            time `steps` greedy steps at positions L .. L+steps-1. CPU (D28): one prefill,
//            the KV cache saved, and restored before each repetition (bit-identical to a new
//            prefill, test_cpu_model). A step is forward() of one token and the host argmax;
//            its token is fed back. GPU time: CUDA events around forward(). Wall time:
//            steady_clock around the step. Warmup per context: `warmup` steps, discarded.
//            `tokens`: the first repetition's ids (the prefill's token, then each step's).
// prefill:   per prompt length T: time from forward() of T tokens (last-row logits) to the
//            first token chosen (TTFT). Warmup: one prefill per length, discarded.
// breakdown: decode with an EventRecorder attached: per step, each op's time summed over
//            the layers (D27's op names), and the step's GPU and wall time.
// profile:   prefill `context` tokens and 2 steps, reset, prefill again, then one decode step
//            between cudaProfilerStart and cudaProfilerStop, for nsys/ncu (no timing).
// heat:      the pre-heat load (D28): decode steps at positions 128 .. 1151, repeated, for at
//            most `seconds`; run_bench.py usually stops it earlier, once the SM clock is steady.
// bandwidth: the ceiling: a read-only float4 kernel over `mib` MiB, and a device-to-device
//            cudaMemcpy of the same size (read + write bytes), each timed with CUDA events.
//
// `windows`: wall-clock (Unix epoch seconds) start and end of each timed window, so
// run_bench.py can match nvidia-smi samples to each row (D28): a decode repetition's steps,
// one prefill, or the whole timed bandwidth loop.
// `--budget-s`: before each repetition and configuration, stop if the program has run that
// long; a cut configuration keeps its repetitions and sets "budget_hit", a configuration not
// started is written as {"skipped": "time budget"}. 0 (default): no budget.
// Prompt ids are (7919 t + 17) mod vocab: no kernel branches on values (D27).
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

#include "kernels/cpu_ops.h"
#include "model/cpu_model.h"
#include "model/language_model.h"
#include "model/weights.h"
#include "runtime/kv_cache.h"
#include "runtime/sampler.h"

#ifndef _WIN32
#include <unistd.h>
#endif

#ifdef LLM_HAVE_CUDA
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "kernels/bench_kernels.h"
#include "model/gpu_model.h"
#include "runtime/cuda_check.h"
#include "runtime/device.h"
#include "runtime/device_buffer.h"
#include "runtime/event_recorder.h"
#endif

namespace {

using Clock = std::chrono::steady_clock;
const Clock::time_point kStart = Clock::now();

[[noreturn]] void usage(const std::string& msg) {
  std::fprintf(stderr,
               "error: %s\nusage: llm_bench decode|prefill|breakdown|profile|heat|bandwidth --out FILE "
               "[--model M.bin] [--backend gpu|cpu] [--contexts L,..] [--lengths T,..] [--context L] [--steps N] "
               "[--reps N] [--warmup N] [--mib N] [--seconds N] [--budget-s N]\n",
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

// ---- JSON (numbers, strings, arrays)

std::string num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

std::string epoch_num(double v) {  // seconds since 1970 to the microsecond
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.6f", v);
  return buf;
}

// A JSON string: backslashes (Windows paths) and quotes escaped; no control characters expected.
std::string str(const std::string& s) {
  std::string out = "\"";
  for (const char ch : s) {
    if (ch == '\\' || ch == '"') out += '\\';
    out += ch;
  }
  return out + "\"";
}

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

struct Window {
  double start = 0, end = 0;
};

std::string windows_json(const std::vector<Window>& w) {
  std::string s = "[";
  for (size_t i = 0; i < w.size(); ++i) s += (i ? ",[" : "[") + epoch_num(w[i].start) + "," + epoch_num(w[i].end) + "]";
  return s + "]";
}

double epoch_s() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n == 0 ? 0.0 : (n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]));
}

// ---- the model

// Compulsory bytes a decode step reads (D27): every weight once (the lm_head included; one
// embedding row), plus 2 * kv_dim floats per layer for each cached position.
uint64_t weight_bytes(const llm::ModelConfig& c) {
  const uint64_t dim = c.dim, q = c.q_dim(), kv = c.kv_dim(), hid = c.hidden_dim;
  const uint64_t per_layer = q * dim + 2 * kv * dim + dim * q + 3 * hid * dim + 2 * dim;
  return 4 * (c.n_layers * per_layer + dim /*final norm*/ + uint64_t(c.vocab_size) * dim /*lm_head*/ +
              dim /*embedding row*/);
}

uint64_t kv_bytes_per_position(const llm::ModelConfig& c) { return 4ull * c.n_layers * 2 * c.kv_dim(); }

struct Options {
  std::string model, out, backend;
  std::vector<int> contexts, lengths;
  int context = 128, steps = -1, reps = -1, warmup = -1, mib = 1024, seconds = 300;
  double budget_s = 0;
};

bool budget_spent(const Options& o) {
  return o.budget_s > 0 && std::chrono::duration<double>(Clock::now() - kStart).count() >= o.budget_s;
}

#ifdef LLM_HAVE_CUDA
std::string device_json(const llm::DeviceInfo& d) {
  return "{\"name\":" + str(d.name) + ",\"sm_count\":" + num(d.sm_count) +
         ",\"peak_bandwidth_gbs\":" + num(d.peak_bandwidth_gbs()) + ",\"l2_cache_bytes\":" + num(d.l2_cache_bytes) +
         ",\"memory_clock_khz\":" + num(d.memory_clock_khz) + ",\"bus_width_bits\":" + num(d.memory_bus_width_bits) +
         ",\"driver_version\":" + num(d.driver_version) + ",\"runtime_version\":" + num(d.runtime_version) +
         ",\"nvcc\":" + str(llm::nvcc_version()) + "}";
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
#endif

// Logical CPUs (nproc). MinGW g++ 7.3 (win32 thread model) has no <thread>.
long hardware_threads() {
#ifdef _WIN32
  const char* n = std::getenv("NUMBER_OF_PROCESSORS");
  return n ? std::atol(n) : 0;
#else
  return sysconf(_SC_NPROCESSORS_ONLN);
#endif
}

std::string host_json() {
  const char* env = std::getenv("OMP_NUM_THREADS");
  return "{\"omp_max_threads\":" + num(llm::cpu::max_threads()) +
         ",\"logical_cpus\":" + num(static_cast<double>(hardware_threads())) +
         ",\"omp_num_threads_env\":" + str(env ? env : "") + "}";
}

// A loaded model on one backend, and the JSON fields every record of it carries.
struct Loaded {
  std::string backend;
  std::unique_ptr<llm::WeightFile> host_file;  // CPU: the weights the model points into
  std::unique_ptr<llm::CpuModel> cpu;
#ifdef LLM_HAVE_CUDA
  std::unique_ptr<llm::GpuModel> gpu;
#endif
  llm::LanguageModel* model = nullptr;
  std::string json;
};

std::string model_json(const std::string& path, const llm::ModelConfig& c, uint64_t file_data_bytes, int max_seq) {
  return "\"model\":{\"path\":" + str(path) + ",\"dim\":" + num(c.dim) + ",\"n_layers\":" + num(c.n_layers) +
         ",\"vocab\":" + num(c.vocab_size) + ",\"file_data_bytes\":" + num(static_cast<double>(file_data_bytes)) +
         ",\"weight_bytes\":" + num(static_cast<double>(weight_bytes(c))) +
         ",\"kv_bytes_per_position\":" + num(static_cast<double>(kv_bytes_per_position(c))) +
         ",\"max_seq\":" + num(max_seq) + "}";
}

void print_model(const std::string& path, const llm::ModelConfig& c, uint64_t file_data_bytes) {
  std::printf("model: %s, %d layers; weights read per token %.4f GB (file data %.4f GB); KV %llu bytes per position\n",
              path.c_str(), c.n_layers, weight_bytes(c) / 1e9, file_data_bytes / 1e9,
              static_cast<unsigned long long>(kv_bytes_per_position(c)));
}

Loaded load_cpu(const std::string& path, int max_seq) {
  Loaded L;
  L.backend = "cpu";
  L.host_file = std::make_unique<llm::WeightFile>(llm::WeightFile::load(path));
  L.cpu = std::make_unique<llm::CpuModel>(L.host_file->weights(), max_seq);
  L.model = L.cpu.get();
  const llm::ModelConfig& c = L.model->config();
  L.json = "\"backend\":\"cpu\",\"host\":" + host_json() + "," + model_json(path, c, L.host_file->data_size(), max_seq);
  print_model(path, c, L.host_file->data_size());
  std::printf("cpu: %d OpenMP threads, %ld logical CPUs\n", llm::cpu::max_threads(), hardware_threads());
  return L;
}

#ifdef LLM_HAVE_CUDA
Loaded load_gpu(const std::string& path, const llm::DeviceInfo& dev) {
  Loaded L;
  L.backend = "gpu";
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  uint64_t file_data_bytes = 0;
  {
    const llm::WeightFile file = llm::WeightFile::load(path);  // host copy freed after the upload
    file_data_bytes = file.data_size();
    L.gpu = std::make_unique<llm::GpuModel>(file, llm::GpuModel::kMaxSeq);
  }
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  L.model = L.gpu.get();
  const llm::ModelConfig& c = L.model->config();
  const size_t footprint = free0 - free1;
  L.json = "\"backend\":\"gpu\",\"device\":" + device_json(dev) + "," +
           model_json(path, c, file_data_bytes, L.gpu->max_seq()) +
           ",\"device_footprint_bytes\":" + num(static_cast<double>(footprint)) +
           ",\"device_total_bytes\":" + num(static_cast<double>(total));
  print_model(path, c, file_data_bytes);
  std::printf("device footprint %.1f MiB\n", footprint / 1048576.0);
  return L;
}
#endif

std::vector<int32_t> prompt_ids(int T, int vocab) {
  std::vector<int32_t> ids(T);
  for (int t = 0; t < T; ++t) ids[t] = static_cast<int32_t>((7919ll * t + 17) % vocab);
  return ids;
}

// One timed step: forward() of one token, then the host argmax. GPU time from CUDA events
// on the GPU backend; 0 on the CPU.
struct Stepper {
  Loaded& L;
  std::vector<float> logits;
#ifdef LLM_HAVE_CUDA
  std::unique_ptr<EventPair> ev;
#endif
  explicit Stepper(Loaded& loaded) : L(loaded), logits(loaded.model->config().vocab_size) {
#ifdef LLM_HAVE_CUDA
    if (L.gpu) ev = std::make_unique<EventPair>();
#endif
  }
  int32_t argmax() const { return static_cast<int32_t>(llm::argmax(logits.data(), static_cast<int>(logits.size()))); }

  // forward of T tokens at start_pos, then argmax; fills GPU and wall ms if asked.
  int32_t run(const int32_t* tokens, int T, int start_pos, double* gpu_ms, double* wall_ms) {
    const auto t0 = Clock::now();
#ifdef LLM_HAVE_CUDA
    if (ev) CUDA_CHECK(cudaEventRecord(ev->a, 0));
#endif
    L.model->forward(tokens, T, start_pos, logits.data(), false);
#ifdef LLM_HAVE_CUDA
    if (ev) CUDA_CHECK(cudaEventRecord(ev->b, 0));
#endif
    const int32_t next = argmax();
    if (wall_ms) *wall_ms = since_ms(t0);
    if (gpu_ms) {
      *gpu_ms = 0.0;
#ifdef LLM_HAVE_CUDA
      if (ev) *gpu_ms = ev->ms();
#endif
    }
    return next;
  }

  // Reset and prefill L prompt tokens (untimed); returns the first generated token.
  int32_t prefill(int n) {
    L.model->reset();
    const std::vector<int32_t> ids = prompt_ids(n, L.model->config().vocab_size);
    return run(ids.data(), n, 0, nullptr, nullptr);
  }
};

void check_room(const llm::LanguageModel& m, int L, int steps) {
  if (L < 1 || L + steps > m.max_seq()) {
    usage("context " + std::to_string(L) + " + " + std::to_string(steps) + " steps exceeds max_seq " +
          std::to_string(m.max_seq()));
  }
}

void write(std::ofstream& f, const std::string& json) {
  f << json << "\n";
  f.flush();
}

void write_skipped(std::ofstream& f, const Loaded& L, const char* mode, const char* key, int value) {
  write(f, std::string("{\"mode\":") + str(mode) + ",\"" + key + "\":" + num(value) +
               ",\"skipped\":\"time budget\"," + L.json + "}");
  std::printf("%s %s=%d: skipped (time budget)\n", mode, key, value);
}

void run_decode(const Options& o, Loaded& L, std::ofstream& f, bool breakdown) {
  llm::LanguageModel& m = *L.model;
  Stepper st(L);
  const bool cpu = L.backend == "cpu";
#ifdef LLM_HAVE_CUDA
  llm::EventRecorder rec;
#endif
  const int steps = o.steps > 0 ? o.steps : (breakdown ? 8 : 32);
  const int warmup = o.warmup >= 0 ? o.warmup : 5;
  for (const int ctx : o.contexts) {
    check_room(m, ctx, std::max(steps, warmup));
    if (budget_spent(o)) {
      write_skipped(f, L, breakdown ? "breakdown" : "decode", "context", ctx);
      continue;
    }
#ifdef LLM_HAVE_CUDA
    if (L.gpu) L.gpu->set_recorder(breakdown ? &rec : nullptr);
#endif
    // CPU: one prefill, saved; restored before the warmup's end and each repetition (D28).
    int32_t tok0 = st.prefill(ctx);
    llm::KVCache saved = cpu ? L.cpu->save_cache() : llm::KVCache(1, 1, 1, 1);
    int32_t tok = tok0;
    for (int s = 0; s < warmup; ++s) tok = st.run(&tok, 1, ctx + s, nullptr, nullptr);
    std::vector<std::vector<double>> gpu, wall;
    std::vector<Window> windows;
    std::vector<int32_t> tokens;
    bool budget_hit = false;
    std::string ops_json = "[";  // breakdown: per rep, per step, {op: [ms summed over layers, count]}
    for (int r = 0; r < o.reps; ++r) {
      if (r > 0 && budget_spent(o)) {
        budget_hit = true;
        break;
      }
      if (cpu) {
        L.cpu->restore_cache(saved);
        tok = tok0;
      } else {
        tok = st.prefill(ctx);
      }
      if (r == 0) tokens.push_back(tok);
      gpu.emplace_back();
      wall.emplace_back();
      ops_json += (r ? ",[" : "[");
      Window w;
      w.start = epoch_s();
      for (int s = 0; s < steps; ++s) {
        double g = 0, wl = 0;
        tok = st.run(&tok, 1, ctx + s, &g, &wl);
        if (r == 0) tokens.push_back(tok);
        gpu.back().push_back(g);
        wall.back().push_back(wl);
#ifdef LLM_HAVE_CUDA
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
#endif
      }
      w.end = epoch_s();
      windows.push_back(w);
      ops_json += "]";
    }
    ops_json += "]";
#ifdef LLM_HAVE_CUDA
    if (L.gpu) L.gpu->set_recorder(nullptr);
#endif
    std::vector<double> med;
    for (const auto& v : (cpu ? wall : gpu)) med.push_back(median(v));
    std::string rec_json = std::string("{\"mode\":") + str(breakdown ? "breakdown" : "decode") + ",\"context\":" +
                           num(ctx) + ",\"steps\":" + num(steps) + ",\"reps\":" + num(static_cast<double>(wall.size())) +
                           ",\"reps_requested\":" + num(o.reps) + ",\"warmup_steps\":" + num(warmup) +
                           ",\"budget_hit\":" + (budget_hit ? "true" : "false") + "," + L.json +
                           ",\"wall_ms\":" + arr2(wall) + ",\"windows\":" + windows_json(windows) +
                           ",\"tokens\":" + arr(tokens);
    if (!cpu) rec_json += ",\"gpu_ms\":" + arr2(gpu);
    if (breakdown) rec_json += ",\"ops\":" + ops_json;
    write(f, rec_json + "}");
    std::printf("%s %s L=%d: median %s time per step %.3f ms (per-rep medians %.3f .. %.3f)%s\n",
                L.backend.c_str(), breakdown ? "breakdown" : "decode", ctx, cpu ? "wall" : "GPU", median(med),
                *std::min_element(med.begin(), med.end()), *std::max_element(med.begin(), med.end()),
                budget_hit ? " [time budget hit]" : "");
  }
}

void run_prefill(const Options& o, Loaded& L, std::ofstream& f) {
  llm::LanguageModel& m = *L.model;
  Stepper st(L);
  const bool cpu = L.backend == "cpu";
  for (const int T : o.lengths) {
    check_room(m, T, 0);
    if (budget_spent(o)) {
      write_skipped(f, L, "prefill", "length", T);
      continue;
    }
    const std::vector<int32_t> ids = prompt_ids(T, m.config().vocab_size);
    std::vector<double> gpu, wall;
    std::vector<Window> windows;
    bool budget_hit = false;
    for (int r = -1; r < o.reps; ++r) {  // r = -1: warmup
      if (r > 0 && budget_spent(o)) {
        budget_hit = true;
        break;
      }
      m.reset();
      double g = 0, w = 0;
      Window win;
      win.start = epoch_s();
      (void)st.run(ids.data(), T, 0, &g, &w);
      win.end = epoch_s();
      if (r >= 0) {
        gpu.push_back(g);
        wall.push_back(w);
        windows.push_back(win);
      }
    }
    std::string rec = "{\"mode\":\"prefill\",\"length\":" + num(T) + ",\"reps\":" +
                      num(static_cast<double>(wall.size())) + ",\"reps_requested\":" + num(o.reps) +
                      ",\"budget_hit\":" + (budget_hit ? "true" : "false") + "," + L.json + ",\"wall_ms\":" + arr(wall) +
                      ",\"windows\":" + windows_json(windows);
    if (!cpu) rec += ",\"gpu_ms\":" + arr(gpu);
    write(f, rec + "}");
    std::printf("%s prefill T=%d: median TTFT %.2f ms%s\n", L.backend.c_str(), T, median(wall),
                budget_hit ? " [time budget hit]" : "");
  }
}

#ifdef LLM_HAVE_CUDA
void run_profile(const Options& o, Loaded& L, std::ofstream& f) {
  Stepper st(L);
  check_room(*L.model, o.context, 2);
  int32_t tok = st.prefill(o.context);
  tok = st.run(&tok, 1, o.context, nullptr, nullptr);
  (void)st.run(&tok, 1, o.context + 1, nullptr, nullptr);
  tok = st.prefill(o.context);
  CUDA_CHECK(cudaProfilerStart());
  (void)st.run(&tok, 1, o.context, nullptr, nullptr);
  CUDA_CHECK(cudaProfilerStop());
  write(f, "{\"mode\":\"profile\",\"context\":" + num(o.context) + "," + L.json + "}");
  std::printf("profile: one decode step at position %d between cudaProfilerStart and cudaProfilerStop\n", o.context);
}

void run_heat(const Options& o, Loaded& L, std::ofstream& f) {
  Stepper st(L);
  const int start = 128, span = 1024;
  check_room(*L.model, start, span);
  const auto t0 = Clock::now();
  const double w0 = epoch_s();
  long steps = 0;
  while (since_ms(t0) < 1000.0 * o.seconds) {
    int32_t tok = st.prefill(start);
    for (int s = 0; s < span && since_ms(t0) < 1000.0 * o.seconds; ++s, ++steps) {
      tok = st.run(&tok, 1, start + s, nullptr, nullptr);
    }
  }
  write(f, "{\"mode\":\"heat\",\"steps\":" + num(static_cast<double>(steps)) + ",\"windows\":[[" + epoch_num(w0) + "," +
               epoch_num(epoch_s()) + "]]," + L.json + "}");
  std::printf("heat: %ld decode steps in %.1f s\n", steps, since_ms(t0) / 1000.0);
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
  Window win;
  for (int r = -warmup; r < o.reps; ++r) {
    if (r == 0) win.start = epoch_s();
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
  win.end = epoch_s();
  write(f, "{\"mode\":\"bandwidth\",\"bytes\":" + num(static_cast<double>(bytes)) + ",\"reps\":" + num(o.reps) +
               ",\"blocks\":" + num(blocks) + ",\"threads\":" + num(threads) + ",\"device\":" + device_json(dev) +
               ",\"read_ms\":" + arr(read_ms) + ",\"copy_ms\":" + arr(copy_ms) + ",\"windows\":" +
               windows_json({win}) + "}");
  std::printf("bandwidth: read-only kernel %.1f GB/s, device-to-device copy %.1f GB/s (read + write), peak %.1f GB/s\n",
              bytes / median(read_ms) / 1e6, 2.0 * bytes / median(copy_ms) / 1e6, dev.peak_bandwidth_gbs());
}
#endif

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
    else if (a == "--backend") o.backend = v;
    else if (a == "--contexts") o.contexts = parse_list(v, "--contexts");
    else if (a == "--lengths") o.lengths = parse_list(v, "--lengths");
    else if (a == "--context") o.context = parse_int(v, "--context");
    else if (a == "--steps") o.steps = parse_int(v, "--steps");
    else if (a == "--reps") o.reps = parse_int(v, "--reps");
    else if (a == "--warmup") o.warmup = parse_int(v, "--warmup");
    else if (a == "--mib") o.mib = parse_int(v, "--mib");
    else if (a == "--seconds") o.seconds = parse_int(v, "--seconds");
    else if (a == "--budget-s") {
      try {
        o.budget_s = std::stod(v);
      } catch (const std::exception&) {
        usage("bad --budget-s '" + v + "'");
      }
      if (o.budget_s < 0) usage("--budget-s must be >= 0");
    }
    else usage("unknown option " + a);
  }
  if (o.out.empty()) usage("--out is required");
  if (o.reps == 0 || o.reps < -1) usage("--reps must be >= 1");
#ifdef LLM_HAVE_CUDA
  if (o.backend.empty()) o.backend = "gpu";
#else
  if (o.backend.empty()) o.backend = "cpu";
  if (o.backend == "gpu") usage("this llm_bench was built without CUDA: only --backend cpu");
#endif
  if (o.backend != "gpu" && o.backend != "cpu") usage("--backend must be gpu or cpu");
  const bool model_mode = mode == "decode" || mode == "prefill" || mode == "breakdown" || mode == "profile" ||
                          mode == "heat";
  if (!model_mode && mode != "bandwidth") usage("unknown mode " + mode);
  if (o.backend == "cpu" && mode != "decode" && mode != "prefill") usage(mode + " needs --backend gpu");
  if (model_mode && o.model.empty()) usage("--model is required for " + mode);
  if (o.contexts.empty()) o.contexts = mode == "breakdown" ? std::vector<int>{128, 2016} : std::vector<int>{128, 512, 1024, 2016};
  if (o.lengths.empty()) o.lengths = {16, 128, 512, 1024, 2048};
  if (o.reps < 0) o.reps = mode == "bandwidth" ? 300 : 5;  // bandwidth (D28): about 4 s, so the clock sampler covers it
  try {
    std::ofstream f(o.out, std::ios::app);
    if (!f) throw std::runtime_error("cannot open " + o.out);
    if (o.backend == "cpu") {
      // The cache only needs the largest configuration (D28), not 2048 positions.
      const int steps = o.steps > 0 ? o.steps : 32, warmup = o.warmup >= 0 ? o.warmup : 5;
      const int need = mode == "decode" ? *std::max_element(o.contexts.begin(), o.contexts.end()) + std::max(steps, warmup)
                                        : *std::max_element(o.lengths.begin(), o.lengths.end());
      Loaded L = load_cpu(o.model, std::max(need, 1));
      if (mode == "decode") run_decode(o, L, f, false);
      else run_prefill(o, L, f);
      return 0;
    }
#ifdef LLM_HAVE_CUDA
    const llm::DeviceInfo dev = llm::query_device(0);
    std::printf("device 0: %s, %d SMs, peak %.1f GB/s (from specs)\n", dev.name.c_str(), dev.sm_count,
                dev.peak_bandwidth_gbs());
    if (mode == "bandwidth") {
      if (o.mib < 1) usage("--mib must be >= 1");
      run_bandwidth(o, dev, f);
      return 0;
    }
    Loaded L = load_gpu(o.model, dev);
    if (mode == "decode") run_decode(o, L, f, false);
    else if (mode == "breakdown") run_decode(o, L, f, true);
    else if (mode == "prefill") run_prefill(o, L, f);
    else if (mode == "profile") run_profile(o, L, f);
    else run_heat(o, L, f);
#endif
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
