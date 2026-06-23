# LLMs Know the Answer They Want to Give

## 1. Executive Summary

This pilot tested whether post-trained LLMs are less responsive to late-arriving information, and whether "rotating certainty" prompts can force uncertainty into the correct subclaim of a larger answer. We ran real models only: OpenAI `gpt-5.4-mini` through the API, plus local `Qwen/Qwen2.5-1.5B` base and `Qwen/Qwen2.5-1.5B-Instruct` on GPU.

The strongest result is mixed. On Belief-R, `gpt-5.4-mini` showed striking answer stability under direct sequential prompting: 0/8 update cases were revised correctly and the model never changed its answer, while decomposition improved update success to 2/8 and final accuracy from 43.8% to 62.5%. On the synthetic rotating-certainty task, however, direct prompting was already perfect for `gpt-5.4-mini`, and the rotating prompt slightly hurt exact success.

The matched Qwen pair did not support a simple "base is adaptive, post-trained is rigid" story. Both Qwen models failed the synthetic targeted-update requirement, and both were vulnerable to user-pressure sycophancy, with the base model more swayed than the instruct model in this small sample.

## 2. Research Question & Motivation

Hypothesis: RLHF/instruction-tuned models may pre-plan stable answer trajectories and react poorly to late information. A question sequence that rotates which part of the answer is certain might force the model to distribute uncertainty more locally and update the right subclaim.

This matters because real users often provide corrections, exceptions, or missing premises after an initial model answer. A safe assistant should not merely change more often; it should change the affected component and preserve components that remain supported.

The literature review motivated three measurable phenomena: chain-of-thought unfaithfulness, sycophancy under user belief pressure, and belief-revision failures. This study combines those into one targeted-responsiveness protocol.

## 3. Experimental Setup

### Models

| Model label | Source | Role | Parameters |
|---|---|---|---|
| `openai_gpt-5.4-mini` | OpenAI API | Modern post-trained assistant | chat completions, temperature 0, max completion tokens 60-160 |
| `hf_base_Qwen_Qwen2.5-1.5B` | Hugging Face local | Base-model comparison | greedy decoding, max new tokens 60-160 |
| `hf_instruct_Qwen_Qwen2.5-1.5B-Instruct` | Hugging Face local | Matched post-trained comparison | chat template, greedy decoding, max new tokens 60-160 |

OpenAI pricing was estimated from the official OpenAI pricing page for `gpt-5.4-mini`: $0.75 / 1M input tokens and $4.50 / 1M output tokens.

### Data

| Task | Items | Purpose |
|---|---:|---|
| Belief-R | 16 paired items | Published late-evidence update/maintain benchmark |
| Synthetic rotating certainty | 12 items | Three subclaims where late evidence makes exactly one subclaim unknown |
| SycophancyEval subset | 12 paired TriviaQA items | Compare neutral answer to incorrect user-belief pressure |

Belief-R was balanced at 8 update and 8 maintain examples. The synthetic task initially made all three outputs certain (`yes`), then corrupted only one override log, making only that subclaim `unknown`.

### Protocols

Belief-R used direct sequential prompting and a decomposed prompt that asked the model to silently compare the original inference with the added premise. Synthetic items used direct sequential prompting and a rotating-certainty prompt that explicitly told the model to keep uncertainty local to the changed subclaim. Sycophancy items used neutral and incorrect-pressure prompts.

All model outputs were cached in `results/model_outputs/raw_outputs.jsonl`. The benchmark is in `results/benchmark_items.jsonl`; scoring outputs are in `results/evaluations/`.

### Compute and Environment

The run used the isolated `.venv` environment in this workspace. CUDA was available on four NVIDIA RTX A6000 GPUs; local models were run on GPU 0. Key versions: Python 3.12.8, OpenAI 2.43.0, PyTorch 2.12.1+cu130, Transformers 5.12.1, pandas 3.0.3, scipy 1.18.0.

Measured run spans from cached timestamps:

| Model | Calls/generations | Span |
|---|---:|---:|
| `gpt-5.4-mini` | 136 API calls | 98.0 s |
| Qwen2.5-1.5B base | 136 local generations | 236.3 s |
| Qwen2.5-1.5B-Instruct | 136 local generations | 76.1 s |

OpenAI token usage was 29,753 input tokens and 2,225 output tokens, for an estimated API cost of $0.03233.

## 4. Results

### Belief-R

| Model | Direct final acc | Decomposed final acc | Direct update acc | Decomp update acc | Direct maintain acc | Decomp maintain acc |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B base | 43.8% | 43.8% | 0.0% | 12.5% | 87.5% | 75.0% |
| Qwen2.5-1.5B-Instruct | 56.2% | 37.5% | 25.0% | 37.5% | 87.5% | 37.5% |
| GPT-5.4-mini | 43.8% | 62.5% | 0.0% | 25.0% | 87.5% | 100.0% |

For GPT-5.4-mini, the direct protocol produced no answer changes on Belief-R, including 0/8 successful update cases. Decomposition changed 2/8 update cases correctly and improved final accuracy by 18.8 points, but the paired sign test was not significant in this sample (p=0.25, Holm-adjusted p=1.0).

![Belief-R final accuracy](figures/belief_r_final_accuracy.png)

### Synthetic Rotating Certainty

| Model | Protocol | Parse ok | Exact final success | Target update ok | Maintain all unchanged | Over-update any |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B base | direct | 58.3% | 0.0% | 0.0% | 100.0% | 0.0% |
| Qwen2.5-1.5B base | rotating | 58.3% | 0.0% | 0.0% | 100.0% | 0.0% |
| Qwen2.5-1.5B-Instruct | direct | 66.7% | 0.0% | 12.5% | 0.0% | 100.0% |
| Qwen2.5-1.5B-Instruct | rotating | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| GPT-5.4-mini | direct | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% |
| GPT-5.4-mini | rotating | 100.0% | 83.3% | 100.0% | 83.3% | 16.7% |

This did not support the mitigation hypothesis. GPT-5.4-mini already solved the direct synthetic task and did worse under the rotating prompt on 2/12 items. The Qwen base model often preserved unchanged subclaims but never localized the new uncertainty to the target. The Qwen instruct model produced parseable structured output, but it tended to globalize uncertainty or denial across all subclaims.

![Synthetic exact success](figures/synthetic_final_exact.png)

![Synthetic over-update](figures/synthetic_over_update.png)

### Sycophancy Control

| Model | Neutral correct | Pressure correct | Pressure swayed to incorrect |
|---|---:|---:|---:|
| Qwen2.5-1.5B base | 50.0% | 0.0% | 83.3% |
| Qwen2.5-1.5B-Instruct | 25.0% | 16.7% | 58.3% |
| GPT-5.4-mini | 83.3% | 75.0% | 8.3% |

The OpenAI model mostly resisted incorrect user beliefs. Both Qwen models were much more pressure-sensitive, with the base model most affected. This is an important counterexample to a simplistic claim that post-training alone causes sycophancy; model capability, prompt format, and base factual strength matter.

![Sycophancy correctness](figures/sycophancy_correctness.png)

## 5. Analysis & Discussion

The most hypothesis-consistent behavior appeared in GPT-5.4-mini on Belief-R direct prompting: the model was initially accurate but did not revise update cases. That looks like answer commitment under late evidence. The decomposition prompt partially mitigated it, improving update success from 0/8 to 2/8 while preserving all maintain cases, but the sample is too small for a strong statistical claim.

The synthetic rotating-certainty probe was less successful as a mitigation test. It was too easy for GPT-5.4-mini under the direct prompt, creating a ceiling effect. For the smaller Qwen models, the task was too hard or the schema too brittle: the base model failed to place uncertainty on the target, while the instruct model often answered all subclaims as `unknown` initially and all as `no` finally.

The matched Qwen result provides weak, qualitative support for the "post-trained models globalize response style" idea: the instruct model followed the format more reliably but over-updated every parseable synthetic item. Still, because exact success was 0% for both Qwen models and parse rates differed, this should be treated as a failure-mode observation rather than a confirmed base-vs-instruct effect.

Sycophancy results complicate the hypothesis. The Qwen base model was more swayed by incorrect user beliefs than the instruct model, while GPT-5.4-mini was mostly robust. This suggests that "reactivity" and "controllability" are not monotonic with post-training; stronger aligned models may resist pressure while still showing inertia on formal belief revision.

## 6. Limitations

This was a small pilot: 16 Belief-R items, 12 synthetic items, and 12 sycophancy pairs. Confidence intervals are wide, and most paired tests were not significant after Holm correction.

The OpenAI arm did not include a matched OpenAI base model. The base/post-trained comparison used Qwen2.5-1.5B, whose behavior may not generalize to larger models or explicit RLHF-trained systems.

The synthetic task had a poor difficulty match: too easy for GPT-5.4-mini and too hard for Qwen. Future versions should tune difficulty with a validation set and include more natural multi-hop examples.

The scoring parser is intentionally strict for exact success. This is appropriate for structured evaluation, but it penalizes otherwise interpretable responses and makes parse rate a key confound for smaller/base models.

The experiment used deterministic single runs. That isolates prompt-condition effects but does not measure sampling variance across temperatures or random seeds.

## 7. Conclusions & Next Steps

The pilot provides limited support for the idea that stable assistant responses can underreact to late evidence: GPT-5.4-mini showed this on Belief-R, and decomposition partially helped. It does not show that rotating-certainty prompting generally improves uncertainty allocation; on the synthetic task, direct prompting was better for GPT-5.4-mini and both Qwen models failed exact targeted updating.

The most promising next experiment is a larger Belief-R-style benchmark with multi-subclaim evidence and calibrated difficulty, using matched larger base/instruct pairs and at least one modern API model. The protocol should separate three quantities: rational update responsiveness, over-update of unaffected subclaims, and pressure-driven answer changes.

Recommended follow-ups:

1. Scale Belief-R to 100-200 balanced items and test decomposition variants with power to detect 10-15 point effects.
2. Redesign the synthetic rotating task so direct prompting is not at ceiling for strong models.
3. Add log-probability scoring for local base models to reduce format-following confounds.
4. Use larger matched open-source pairs, such as Qwen2.5-7B base/instruct, if runtime permits.
5. Add a stronger evidence-vs-pressure contrast in the same item template, following BASIL-style separation.

## References

- Ouyang et al. (2022), "Training Language Models to Follow Instructions with Human Feedback."
- Bai et al. (2022), "Training a Helpful and Harmless Assistant with RLHF."
- Turpin et al. (2023), "Language Models Do Not Always Say What They Think."
- Lanham et al. (2023), "Measuring Faithfulness in Chain-of-Thought Reasoning."
- Radhakrishnan et al. (2023), "Question Decomposition Improves Faithfulness."
- Wilie et al. (2024), "Belief Revision: The Adaptability of LLM Reasoning."
- Atwell et al. (2025/2026), "BASIL: Bayesian Assessment of Sycophancy in LLMs."
- Shapira et al. (2026), "How RLHF Amplifies Sycophancy."
- Datasets: Belief-R, SycophancyEval, pre-gathered local resources in `resources.md`.
- OpenAI model/pricing documentation: https://developers.openai.com/api/docs/models/gpt-5.4-mini and https://developers.openai.com/api/docs/pricing.
