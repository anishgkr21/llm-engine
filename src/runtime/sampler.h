// Choosing the next token from logits (DESIGN.md D15, D17). Greedy only for now;
// top-p sampling comes next.
#pragma once

namespace llm {

// Index of the largest of logits[0..n). Ties go to the lowest index, as torch.argmax.
// Throws std::runtime_error on a NaN logit (it always means a bug upstream).
int argmax(const float* logits, int n);

// Largest minus second-largest logit (>= 0; 0 for a tie). A small gap means a tiny
// numerical difference could change the greedy choice; tests report it at every step.
float top2_gap(const float* logits, int n);

}  // namespace llm
