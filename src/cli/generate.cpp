// llm_generate: greedy generation from the command line (DESIGN.md D17).
//
//   llm_generate --model weights/llama-3.2-1b-f32.bin
//                --tokenizer weights/llama-3.2-1b.tokenizer.bin
//                --tokens 128000,791,6864,315,9822,374 [--max-new 32] [--max-seq 2048]
//   (one command line; no trailing backslashes here, they would continue this comment)
//
// The prompt is given as token ids: encoding is still done in Python for Phase 1 (D3),
// e.g. AutoTokenizer.from_pretrained(...).encode("The capital of France is").
// Generated text streams to stdout as each token is chosen; the generated ids go to
// stderr at the end. Stops at max-new tokens or at the tokenizer's EOS.
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "model/cpu_model.h"
#include "model/tokenizer.h"
#include "model/weights.h"
#include "runtime/generate.h"

namespace {

[[noreturn]] void usage(const char* msg) {
  std::fprintf(stderr,
               "error: %s\nusage: llm_generate --model M.bin --tokenizer T.bin --tokens ID,ID,... "
               "[--max-new N] [--max-seq N]\n",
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

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, tokenizer_path, tokens;
  int max_new = 32, max_seq = 2048;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) usage(("missing value for " + a).c_str());
    const std::string v = argv[++i];
    if (a == "--model") model_path = v;
    else if (a == "--tokenizer") tokenizer_path = v;
    else if (a == "--tokens") tokens = v;
    else if (a == "--max-new") max_new = parse_int(v, "--max-new");
    else if (a == "--max-seq") max_seq = parse_int(v, "--max-seq");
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
    llm::CpuModel model(file.weights(), max_seq);

    write_out(tok.decode(prompt.data(), static_cast<int>(prompt.size()), true));
    llm::StreamDecoder stream(tok, true);
    llm::GenerateOptions opt;
    opt.max_new_tokens = max_new;
    opt.stop_ids = tok.eos_ids();
    const llm::GenerateResult r =
        llm::generate_greedy(model, prompt.data(), static_cast<int>(prompt.size()), opt, [&](int32_t id) {
          write_out(stream.push(id));
          std::fflush(stdout);
        });
    write_out(stream.flush());
    std::fputs("\n", stdout);

    std::fprintf(stderr, "generated %zu tokens%s:", r.tokens.size(), r.stopped ? " (stopped at EOS)" : "");
    for (int32_t id : r.tokens) std::fprintf(stderr, " %d", id);
    std::fprintf(stderr, "\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
