// llm_generate: text generation from the command line (DESIGN.md D17, D18).
//
//   llm_generate --model weights/llama-3.2-1b-f32.bin
//                --tokenizer weights/llama-3.2-1b.tokenizer.bin
//                --tokens 128000,791,6864,315,9822,374 [--max-new 32] [--max-seq 2048]
//                [--temperature 0.6 --top-k 50 --top-p 0.9 --seed 1] [--gpu]
//   (one command line; no trailing backslashes here, they would continue this comment)
//
// --gpu runs the forward pass on the GPU (llm::GpuModel, D26; needs a build with
// -DLLM_CUDA=ON, and --max-seq at most 2048). The sampler runs on the host either way.
//
// Greedy by default (--temperature 0). With --temperature > 0 it samples: temperature,
// then top-k (0 = off), then top-p (1 = off), as HF does. Llama 3.2's own defaults are
// 0.6 / 50 / 0.9. The same --seed gives the same output.
//
// The prompt is given as token ids: encoding is still done in Python for Phase 1 (D3),
// e.g. AutoTokenizer.from_pretrained(...).encode("The capital of France is").
// Generated text streams to stdout as each token is chosen; the generated ids go to
// stderr at the end. Stops at max-new tokens or at the tokenizer's EOS.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/cpu_model.h"
#include "model/language_model.h"
#include "model/tokenizer.h"
#include "model/weights.h"
#include "runtime/generate.h"
#ifdef LLM_HAVE_CUDA
#include "model/gpu_model.h"
#endif

namespace {

[[noreturn]] void usage(const char* msg) {
  std::fprintf(stderr,
               "error: %s\nusage: llm_generate --model M.bin --tokenizer T.bin --tokens ID,ID,... "
               "[--max-new N] [--max-seq N] [--temperature T] [--top-k K] [--top-p P] [--seed S] [--gpu]\n",
               msg);
  std::exit(2);
}

std::vector<int32_t> parse_ids(const std::string& s) {
  std::vector<int32_t> ids;
  size_t pos = 0;
  while (pos <= s.size()) {
    const size_t comma = s.find(',', pos);
    const std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    try {
      size_t used = 0;
      const long v = std::stol(item, &used);
      if (used != item.size() || v < 0 || v > 0x7FFFFFFF) throw std::invalid_argument(item);
      ids.push_back(static_cast<int32_t>(v));
    } catch (const std::exception&) {
      usage(("bad token id '" + item + "'").c_str());
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return ids;
}

// Raw bytes to stdout (fwrite, not fputs: a token may contain a NUL byte).
void write_out(const std::string& s) { std::fwrite(s.data(), 1, s.size(), stdout); }

int parse_int(const std::string& s, const char* what) {
  try {
    size_t used = 0;
    const int v = std::stoi(s, &used);
    if (used == s.size()) return v;
  } catch (const std::exception&) {
  }
  usage((std::string("bad ") + what + " '" + s + "'").c_str());
}

double parse_double(const std::string& s, const char* what) {
  try {
    size_t used = 0;
    const double v = std::stod(s, &used);
    if (used == s.size()) return v;
  } catch (const std::exception&) {
  }
  usage((std::string("bad ") + what + " '" + s + "'").c_str());
}

uint64_t parse_u64(const std::string& s, const char* what) {
  try {
    size_t used = 0;
    // stoull accepts "-1" (and wraps it), so reject a sign explicitly.
    if (!s.empty() && s[0] != '-' && s[0] != '+') {
      const unsigned long long v = std::stoull(s, &used, 10);
      if (used == s.size()) return static_cast<uint64_t>(v);
    }
  } catch (const std::exception&) {
  }
  usage((std::string("bad ") + what + " '" + s + "'").c_str());
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, tokenizer_path, tokens;
  int max_new = 32, max_seq = 2048;
  llm::SampleOptions sampling;
  sampling.params.temperature = 0.0f;  // greedy unless asked
  bool gpu = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--gpu") {  // the only option without a value
      gpu = true;
      continue;
    }
    if (i + 1 >= argc) usage(("missing value for " + a).c_str());
    const std::string v = argv[++i];
    if (a == "--model") model_path = v;
    else if (a == "--tokenizer") tokenizer_path = v;
    else if (a == "--tokens") tokens = v;
    else if (a == "--max-new") max_new = parse_int(v, "--max-new");
    else if (a == "--max-seq") max_seq = parse_int(v, "--max-seq");
    else if (a == "--temperature") sampling.params.temperature = static_cast<float>(parse_double(v, "--temperature"));
    else if (a == "--top-k") sampling.params.top_k = parse_int(v, "--top-k");
    else if (a == "--top-p") sampling.params.top_p = parse_double(v, "--top-p");
    else if (a == "--seed") sampling.seed = parse_u64(v, "--seed");
    else usage(("unknown option " + a).c_str());
  }
  if (model_path.empty() || tokenizer_path.empty() || tokens.empty()) {
    usage("--model, --tokenizer and --tokens are required");
  }
  try {
    const std::vector<int32_t> prompt = parse_ids(tokens);
    const llm::Tokenizer tok = llm::Tokenizer::load(tokenizer_path);
    const llm::WeightFile file = llm::WeightFile::load(model_path);
    if (file.config().vocab_size != tok.n_tokens()) {
      throw std::runtime_error("model has " + std::to_string(file.config().vocab_size) +
                               " tokens but the tokenizer has " + std::to_string(tok.n_tokens()));
    }
    std::unique_ptr<llm::LanguageModel> model;
    if (gpu) {
#ifdef LLM_HAVE_CUDA
      model = std::make_unique<llm::GpuModel>(file, max_seq);
      std::fprintf(stderr, "device: GPU\n");
#else
      throw std::runtime_error("--gpu: this llm_generate was built without CUDA (configure with -DLLM_CUDA=ON)");
#endif
    } else {
      model = std::make_unique<llm::CpuModel>(file.weights(), max_seq);
      std::fprintf(stderr, "device: CPU\n");
    }

    write_out(tok.decode(prompt.data(), static_cast<int>(prompt.size()), true));
    llm::StreamDecoder stream(tok, true);
    llm::GenerateOptions opt;
    opt.max_new_tokens = max_new;
    opt.stop_ids = tok.eos_ids();
    const auto on_token = [&](int32_t id) {
      write_out(stream.push(id));
      std::fflush(stdout);
    };
    const bool greedy = sampling.params.temperature == 0.0f;
    if (greedy) {
      std::fprintf(stderr, "sampling: greedy\n");
    } else {
      std::fprintf(stderr, "sampling: temperature %g, top-k %d, top-p %g, seed %llu\n",
                   sampling.params.temperature, sampling.params.top_k, sampling.params.top_p,
                   static_cast<unsigned long long>(sampling.seed));
    }
    const int n_prompt = static_cast<int>(prompt.size());
    const llm::GenerateResult r = greedy
        ? llm::generate_greedy(*model, prompt.data(), n_prompt, opt, on_token)
        : llm::generate_sample(*model, prompt.data(), n_prompt, opt, sampling, on_token);
    write_out(stream.flush());
    std::fputs("\n", stdout);
    // stdout is buffered when it is a pipe or file, stderr is not: flush, so that when both
    // go to one log the text's newline comes before the "generated N tokens" line.
    std::fflush(stdout);

    std::fprintf(stderr, "generated %zu tokens%s:", r.tokens.size(), r.stopped ? " (stopped at EOS)" : "");
    for (int32_t id : r.tokens) std::fprintf(stderr, " %d", id);
    std::fprintf(stderr, "\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
