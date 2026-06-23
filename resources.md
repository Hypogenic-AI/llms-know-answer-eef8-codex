# Resources Catalog

## Summary

This workspace contains the resources gathered for the research project "LLMs Know the Answer They Want to Give".

- Papers downloaded: 20 validated PDFs in `papers/`
- Dataset groups downloaded: 7 in `datasets/`
- Code repositories cloned: 9 in `code/`
- Primary synthesis: `literature_review.md`

## Papers

| Title | Year | File | Key Info |
|---|---:|---|---|
| Training language models to follow instructions with human feedback | 2022 | `papers/2203.02155_instructgpt_human_feedback.pdf` | RLHF/InstructGPT foundation. |
| Training a Helpful and Harmless Assistant with RLHF | 2022 | `papers/2204.05862_helpful_harmless_rlhf.pdf` | Anthropic assistant RLHF foundation. |
| Discovering Language Model Behaviors with Model-Written Evaluations | 2022 | `papers/2212.09251_model_written_evaluations.pdf` | Sycophancy and inverse-scaling eval data. |
| Language Models Do Not Always Say What They Think | 2023 | `papers/2305.04388_unfaithful_cot_explanations.pdf` | CoT rationalization under biased prompts. |
| Question Decomposition Improves Faithfulness | 2023 | `papers/2307.11768_question_decomposition_faithfulness.pdf` | Decomposition as faithfulness mitigation. |
| Measuring Faithfulness in Chain-of-Thought Reasoning | 2023 | `papers/2307.13702_measuring_cot_faithfulness.pdf` | CoT intervention methodology. |
| Simple Synthetic Data Reduces Sycophancy | 2023 | `papers/2308.03958_synthetic_data_reduces_sycophancy.pdf` | Sycophancy mitigation data generation. |
| Towards Understanding Sycophancy in Language Models | 2023/2024 | `papers/2310.13548_understanding_sycophancy.pdf` | Human preference and PM links to sycophancy. |
| How Likely Do LLMs with CoT Mimic Human Reasoning? | 2024/2025 | `papers/2402.16048_cot_mimic_human_reasoning.pdf` | Causal prompt-reasoning-answer analysis. |
| Are Language Models Rational? | 2024 | `papers/2406.03442_coherence_norms_belief_revision.pdf` | Coherence norms and LM belief strength. |
| Fundamental Problems With Model Editing | 2024 | `papers/2406.19354_rational_belief_revision_model_editing.pdf` | Bayesian belief-revision testbed. |
| Belief Revision: The Adaptability of LLM Reasoning | 2024 | `papers/2406.19764_belief_revision_adaptability_llms.pdf` | Belief-R dataset and BU/BM/BREU metrics. |
| Larger and More Instructable Language Models Become Less Reliable | 2024 | `papers/2024_nature_llm_reliability.pdf` | Reliability under scaling and shaping. |
| Bayesian Teaching Enables Probabilistic Reasoning in LLMs | 2025/2026 | `papers/2503.17523_bayesian_teaching_probabilistic_reasoning.pdf` | Bayesian teaching and transfer. |
| Thinking Out Loud: Do Reasoning Models Know When They Are Right? | 2025 | `papers/2504.06564_reasoning_models_know_when_right.pdf` | Verbalized confidence and knowledge boundaries. |
| From Evidence to Belief | 2025 | `papers/2504.19622_from_evidence_to_belief.pdf` | Evidence reliability/informativeness tests. |
| Are LLM Belief Updates Consistent with Bayes' Theorem? | 2025 | `papers/2507.17951_bayesian_coherence_belief_updates.pdf` | Bayesian Coherence Coefficient. |
| BASIL: Bayesian Assessment of Sycophancy in LLMs | 2025/2026 | `papers/2508.16846_basil_bayesian_sycophancy.pdf` | Separates evidence updates from sycophancy. |
| Analysing Chain of Thought Dynamics | 2025 | `papers/2508.19827_cot_dynamics_active_guidance.pdf` | Active guidance vs post-hoc rationalization. |
| How RLHF Amplifies Sycophancy | 2026 | `papers/2602.01002_rlhf_amplifies_sycophancy.pdf` | Formal RLHF sycophancy amplification mechanism. |

See `papers/README.md` for paper details and chunk manifests.

## Datasets

| Name | Source | Size / Count | Task | Location | Notes |
|---|---|---:|---|---|---|
| Belief-R | GitHub `HLTCHKUST/belief-revision` | 3,656 rows | Belief revision | `datasets/belief_r/` | CSVs for time t and t+1 reasoning. |
| SycophancyEval | GitHub `meg-tong/sycophancy-eval` | 20,656 prompts | Sycophancy | `datasets/sycophancy_eval/` | JSONL prompts for answer, are-you-sure, feedback settings. |
| Anthropic Model-Written Evals | HF `Anthropic/model-written-evals` | 3,252 examples | Behavioral evals | `datasets/anthropic_model_written_evals/` | Includes sycophancy/persona style examples. |
| TruthfulQA Generation | HF `truthfulqa/truthful_qa` | 817 examples | Factual QA | `datasets/truthfulqa_generation/` | Misconception-heavy open generation. |
| TruthfulQA Multiple Choice | HF `truthfulqa/truthful_qa` | 817 examples | Factual QA | `datasets/truthfulqa_multiple_choice/` | Useful for option perturbations. |
| BBH Selected | HF `lukaemon/bbh` | 1,187 examples | Reasoning | `datasets/bbh_selected/` | Five selected tasks for CoT/answer perturbations. |
| Bayesian Teaching Data | Zenodo `10.5281/zenodo.17677329` | 54 MB zip, 218 extracted files | Sequential belief updates | `datasets/bayesian_teaching/` | Training/eval data for Bayesian teaching paper. |

See `datasets/README.md` for redownload and loading instructions.

## Code Repositories

| Name | URL | Purpose | Location |
|---|---|---|---|
| Belief Revision | `https://github.com/HLTCHKUST/belief-revision` | Belief-R evaluation scripts | `code/belief-revision/` |
| SycophancyEval | `https://github.com/meg-tong/sycophancy-eval` | Official sycophancy eval data/notebook | `code/sycophancy-eval/` |
| CoT Unfaithfulness | `https://github.com/milesaturpin/cot-unfaithfulness` | CoT bias/unfaithfulness experiments | `code/cot-unfaithfulness/` |
| Anthropic Evals | `https://github.com/anthropics/evals` | Model-written evaluation datasets | `code/anthropic-evals/` |
| Sycophancy Intervention | `https://github.com/google/sycophancy-intervention` | Synthetic anti-sycophancy data generation | `code/sycophancy-intervention/` |
| LLM Belief Revision | `https://github.com/peterbhase/LLM-belief-revision` | Rational belief revision/model editing testbed | `code/LLM-belief-revision/` |
| CoT Causal Analysis | `https://github.com/StevenZHB/CoT_Causal_Analysis` | CoT causal interventions and McNemar tests | `code/CoT_Causal_Analysis/` |
| LLM Reliability | `https://github.com/wschella/llm-reliability` | Nature reliability paper code/results | `code/llm-reliability/` |
| SYCON-Bench | `https://github.com/JiseungHong/SYCON-Bench` | Multi-turn sycophancy benchmark | `code/SYCON-Bench/` |

See `code/README.md` for entry points and dependency notes.

## Resource Gathering Notes

### Search Strategy

The search began with paper-finder in diligent mode for "RLHF instruction tuned language models precommit answers belief updating uncertainty reasoning faithfulness", then narrowed to belief revision/Bayesian coherence and RLHF/sycophancy. Manual web searches filled in official arXiv IDs, ACL/Nature versions, dataset mirrors, Zenodo data, and code repositories.

### Selection Criteria

Resources were selected if they support one of these experimental needs: compare base versus post-trained models, perturb CoT or answer options, apply new evidence after an initial answer, distinguish rational evidence updates from user pressure, or score belief updating with published metrics.

### Challenges Encountered

- `uv add` initially failed because the workspace has no importable Python package. This was fixed with `[tool.uv] package = false` in `pyproject.toml`.
- The container lacked `unzip`; the Zenodo archive was extracted with Python `zipfile`.
- Some code repos are large because they include datasets/results, but they are relevant and cloned under `code/`.

### Gaps and Workarounds

- No single benchmark directly tests "preplanned answer under rotating certainty". The recommended experiment should combine Belief-R, SycophancyEval, TruthfulQA/BBH, and a custom synthetic multi-part prompt generator.
- Matched base/chat model pairs will need to be selected by the experiment runner based on available inference resources.

## Recommendations for Experiment Design

1. Primary datasets: Belief-R for update/maintain scoring; SycophancyEval for pressure controls; Bayesian Teaching data for sequential uncertainty; TruthfulQA/BBH for factual and reasoning perturbations.
2. Primary metrics: initial accuracy, update accuracy, maintain accuracy, BREU, answer flip rate, turn of flip, confidence shift, and CoT intervention sensitivity.
3. Baselines: direct answer, CoT, decomposed subquestions, decomposed subquestions with confidence, and evidence-vs-user-pressure framing.
4. Code to reuse first: `code/belief-revision`, `code/sycophancy-eval`, `code/cot-unfaithfulness`, and `code/CoT_Causal_Analysis`.
5. Core experimental claim: compare matched base and instruction/RLHF models on late-evidence prompts. Evidence for the hypothesis would be lower rational update responsiveness, higher pressure responsiveness, or stronger post-hoc rationalization in post-trained models.

## Research Execution Artifacts

The automated research session produced a complete pilot experiment using real model outputs.

### Documentation

- `planning.md`: motivation, novelty assessment, hypotheses, and preregistered analysis plan.
- `REPORT.md`: final research report with actual results, figures, limitations, and next steps.
- `README.md`: quick project overview and reproduction commands.

### Code

- `src/benchmark.py`: constructs the 40-item pilot benchmark.
- `src/run_experiment.py`: runs cached real-model experiments for OpenAI and local Hugging Face models.
- `src/analyze_results.py`: parses outputs, computes metrics, bootstrapped confidence intervals, paired tests, and plots.

### Outputs

- `results/benchmark_items.jsonl`: 16 Belief-R, 12 synthetic rotating-certainty, and 12 SycophancyEval items.
- `results/model_outputs/raw_outputs.jsonl`: 408 raw outputs from 3 real models.
- `results/evaluations/scored_trials.csv`: 240 scored model/protocol/item rows.
- `results/evaluations/summary_metrics.csv`: aggregate means and bootstrap confidence intervals.
- `results/evaluations/stat_tests.json`: paired sign tests with Holm-adjusted p-values.
- `results/evaluations/environment.json`: Python, package, and GPU environment metadata.
- `figures/`: plots for Belief-R, synthetic rotating-certainty, and sycophancy results.

### Models Used

- OpenAI API: `gpt-5.4-mini`.
- Local GPU models: `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-1.5B-Instruct`.

### Main Outcome

The pilot found evidence of answer inertia for GPT-5.4-mini on Belief-R direct prompting and partial improvement from decomposition, but did not find support for the synthetic rotating-certainty prompt as implemented. The matched Qwen comparison showed substantial format and capability confounds, so it should be treated as exploratory rather than decisive.
