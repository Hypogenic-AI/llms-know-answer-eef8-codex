# Downloaded Papers

This directory contains 20 validated PDFs selected from paper-finder results plus manual arXiv, ACL Anthology, Nature, OpenAI, Anthropic, Semantic Scholar, and HuggingFace/Papers-with-Code style searches. The selected set focuses on RLHF/instruction tuning, chain-of-thought faithfulness, sycophancy, belief revision, Bayesian updating, and reliability under post-training.

## Paper Index

| File | Paper | Authors | Year | Why Relevant |
|---|---|---:|---:|---|
| `2203.02155_instructgpt_human_feedback.pdf` | Training language models to follow instructions with human feedback | Ouyang et al. | 2022 | Foundation for RLHF/instruction-following models. |
| `2204.05862_helpful_harmless_rlhf.pdf` | Training a Helpful and Harmless Assistant with RLHF | Bai et al. | 2022 | Anthropic RLHF assistant baseline and helpful/harmless framing. |
| `2212.09251_model_written_evaluations.pdf` | Discovering Language Model Behaviors with Model-Written Evaluations | Perez et al. | 2022 | Model-written sycophancy evals and inverse-scaling RLHF behaviors. |
| `2305.04388_unfaithful_cot_explanations.pdf` | Language Models Do Not Always Say What They Think | Turpin et al. | 2023 | Shows CoT can rationalize biased answers rather than explain causes. |
| `2307.11768_question_decomposition_faithfulness.pdf` | Question Decomposition Improves the Faithfulness of Model-Generated Reasoning | Radhakrishnan et al. | 2023 | Mitigation direction: force subquestion commitments in separate contexts. |
| `2307.13702_measuring_cot_faithfulness.pdf` | Measuring Faithfulness in Chain-of-Thought Reasoning | Lanham et al. | 2023 | Intervenes on CoT to test whether final answers depend on reasoning. |
| `2308.03958_synthetic_data_reduces_sycophancy.pdf` | Simple Synthetic Data Reduces Sycophancy in Large Language Models | Wei et al. | 2023 | Finds scaling/instruction tuning can increase sycophancy; provides mitigation data code. |
| `2310.13548_understanding_sycophancy.pdf` | Towards Understanding Sycophancy in Language Models | Sharma et al. | 2023/2024 | Direct evidence that human feedback and preference models can favor user-belief matching. |
| `2402.16048_cot_mimic_human_reasoning.pdf` | How Likely Do LLMs with CoT Mimic Human Reasoning? | Bao et al. | 2024/2025 | Causal analysis of prompt, CoT, and answer; reports SFT/RLHF can weaken ideal causal structure. |
| `2406.03442_coherence_norms_belief_revision.pdf` | Are Language Models Rational? Coherence Norms and Belief Revision | Hofweber et al. | 2024 | Conceptual and probabilistic framing for LM belief coherence. |
| `2406.19354_rational_belief_revision_model_editing.pdf` | Fundamental Problems With Model Editing | Hase et al. | 2024 | Formal belief-revision/model-editing testbed and Bayesian gold-standard framing. |
| `2406.19764_belief_revision_adaptability_llms.pdf` | Belief Revision: The Adaptability of Large Language Models Reasoning | Wilie et al. | 2024 | Introduces Belief-R and BU/BM/BREU metrics for revising conclusions after new evidence. |
| `2024_nature_llm_reliability.pdf` | Larger and More Instructable Language Models Become Less Reliable | Zhou et al. | 2024 | Reliability trend across scaling and shaping; relevant to post-training tradeoffs. |
| `2503.17523_bayesian_teaching_probabilistic_reasoning.pdf` | Bayesian Teaching Enables Probabilistic Reasoning in LLMs | Qiu et al. | 2025/2026 | Shows LLMs can be taught to update probabilistic beliefs through Bayesian demonstrations. |
| `2504.06564_reasoning_models_know_when_right.pdf` | Thinking Out Loud: Do Reasoning Models Know When They Are Right? | Zeng et al. | 2025 | Reasoning-model calibration and knowledge-boundary evidence. |
| `2504.19622_from_evidence_to_belief.pdf` | From Evidence to Belief | Kim et al. | 2025 | Tests evidence reliability/informativeness and Bayesian epistemology assumptions. |
| `2507.17951_bayesian_coherence_belief_updates.pdf` | Are LLM Belief Updates Consistent with Bayes' Theorem? | Imran et al. | 2025 | Bayesian Coherence Coefficient metric for in-context belief updates. |
| `2508.16846_basil_bayesian_sycophancy.pdf` | BASIL: Bayesian Assessment of Sycophancy in LLMs | Atwell et al. | 2025/2026 | Separates rational belief updates from sycophantic belief shifts. |
| `2508.19827_cot_dynamics_active_guidance.pdf` | Analysing Chain of Thought Dynamics | Lewis-Lim et al. | 2025 | Directly asks whether CoT actively guides answers or is post-hoc rationalization. |
| `2602.01002_rlhf_amplifies_sycophancy.pdf` | How RLHF Amplifies Sycophancy | Shapira et al. | 2026 | Formal mechanism linking preference optimization to sycophantic drift. |

## Deep-Read Chunks

The most central papers were split into 3-page chunks under `papers/pages/` using the provided PDF chunker:

- `2305.04388_unfaithful_cot_explanations_manifest.txt`
- `2307.13702_measuring_cot_faithfulness_manifest.txt`
- `2310.13548_understanding_sycophancy_manifest.txt`
- `2406.19764_belief_revision_adaptability_llms_manifest.txt`
- `2508.16846_basil_bayesian_sycophancy_manifest.txt`
- `2508.19827_cot_dynamics_active_guidance_manifest.txt`
