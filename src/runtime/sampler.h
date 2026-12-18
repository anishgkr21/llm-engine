// Choosing the next token from logits (DESIGN.md D15, D17, D18).
#pragma once

#include <cstdint>
#include <vector>

namespace llm {

// Index of the largest of logits[0..n). Ties go to the lowest index, as torch.argmax.
// Throws std::runtime_error on a NaN logit (it always means a bug upstream).
int argmax(const float* logits, int n);

// Largest minus second-largest logit (>= 0; 0 for a tie). A small gap means a tiny
// numerical difference could change the greedy choice; tests report it at every step.
float top2_gap(const float* logits, int n);

// Sampling settings (D18). The defaults switch every filter off.
struct SamplingParams {
  float temperature = 1.0f;  // > 0 for filter_logits; 0 means greedy in sample_token
  int top_k = 0;             // keep the k most likely (ties at the cutoff all kept); <= 0: off
  double top_p = 1.0;        // nucleus mass in [0, 1]; 1: off. A double, as HF computes 1 - top_p
};

// The tokens that survive filtering, most likely first. Equal logits are ordered by
// token id, lower first (D18: torch's sort leaves that order undefined).
struct FilteredLogits {
  std::vector<int32_t> ids;
  std::vector<double> probs;  // probabilities over the kept tokens only, in double; sum to 1
};

// out[i] = logits[i] / temperature in fp32: bit-identical to HF's TemperatureLogitsWarper.
// out may equal logits. Throws on temperature <= 0 or not finite.
void apply_temperature(const float* logits, int n, float temperature, float* out);

// HF's sampling chain: temperature, then top-k, then top-p, in that order (D18).
//   temperature: as apply_temperature.
//   top-k: keep every token whose scaled logit is >= the k-th largest.
//   top-p: over the top-k survivors, with probabilities computed in double, remove each
//     token (least likely first) whose cumulative probability, itself included, is
//     <= float32(1 - top_p); the most likely token is always kept. This is HF's rule;
//     only the probabilities are more accurate than torch's fp32 softmax.
// A token whose scaled logit is -inf has probability 0 and is never kept. Throws on a
// NaN or +inf scaled logit, if every logit is -inf, or on parameters out of range.
void filter_logits(const float* logits, int n, const SamplingParams& params, FilteredLogits* out);

// One token from a filtered distribution by inverse CDF: walking the kept tokens in
// their order (most likely first), the first whose cumulative probability exceeds u.
// u must be in [0, 1). If rounding leaves u at or above the last cumulative sum, the
// last token with nonzero probability is chosen, so a zero-probability token never is.
int32_t sample_filtered(const FilteredLogits& f, double u);

struct Draw {
  int32_t token;
  double prob;  // the token's probability after filtering (1 for greedy)
  int n_kept;   // tokens that survived filtering (1 for greedy)
};

// The sampler (D18). temperature == 0: greedy, argmax of the raw logits. Otherwise
// filter_logits, then sample_filtered with u = philox_uniform(seed, stream, step): the
// draw depends only on the logits and (seed, stream, step), never on earlier calls.
Draw sample_token(const float* logits, int n, const SamplingParams& params, uint64_t seed,
                  uint64_t stream, uint64_t step);

}  // namespace llm
