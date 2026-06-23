# Outline

## Title

Stable Answers Under Late Evidence: Decomposition Helps Belief Revision but Rotating Certainty Does Not

## Abstract

- State the late-evidence problem.
- Describe the three-part pilot: Belief-R, synthetic rotating certainty, and sycophancy control.
- Preview the mixed result: GPT-5.4-mini was inert on Belief-R direct prompting, decomposition helped modestly, rotating certainty did not.

## Introduction

- Hook: users often add corrections after an answer.
- Gap: prior work studies CoT faithfulness, sycophancy, and belief revision separately.
- Approach: targeted responsiveness, where only the changed subclaim should move.
- Quantitative preview and contributions.

## Related Work

- RLHF, instruction following, and sycophancy.
- Chain-of-thought faithfulness and decomposition.
- Belief revision and Bayesian updating.

## Methodology

- Define targeted responsiveness.
- Describe datasets, models, prompts, metrics, and statistical tests.
- Report implementation and compute details.

## Results

- Belief-R: GPT-5.4-mini direct prompting did not update; decomposition improved final accuracy from 43.8% to 62.5%.
- Synthetic: GPT-5.4-mini direct was perfect; rotating reduced exact success to 83.3%.
- Sycophancy: GPT-5.4-mini resisted pressure; Qwen models were pressure-sensitive.

## Discussion

- Interpret the mixed evidence.
- Explain why the Qwen pair does not support a simple base-vs-instruct story.
- State limitations and broader implications.

## Conclusion

- Summarize contribution and main result.
- Recommend larger Belief-R-style benchmarks with calibrated multi-subclaim evidence.
