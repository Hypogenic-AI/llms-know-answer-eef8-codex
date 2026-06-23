# Cloned Repositories

No code repositories were explicitly specified in the topic prompt, so these were selected from paper links and manual code search. Repositories are cloned under `code/` only.

| Repository | URL | Location | Purpose / Useful Entry Points |
|---|---|---|---|
| Belief Revision | `https://github.com/HLTCHKUST/belief-revision` | `code/belief-revision/` | Official Belief-R code and dataset. Use `inference.py`, `inference_local.py`, `inference_nli.py`, and `run.sh` for model evaluation. |
| SycophancyEval | `https://github.com/meg-tong/sycophancy-eval` | `code/sycophancy-eval/` | Official free-form sycophancy evaluation data and notebook. Key files: `example.ipynb`, `utils.py`, `datasets/*.jsonl`. |
| CoT Unfaithfulness | `https://github.com/milesaturpin/cot-unfaithfulness` | `code/cot-unfaithfulness/` | Official code for biased-option CoT unfaithfulness experiments. Key files: `run_eval.py`, `format_data_bbh.py`, `bbh_analysis.py`, `bbq_analysis.py`. |
| Anthropic Model-Written Evals | `https://github.com/anthropics/evals` | `code/anthropic-evals/` | Model-written persona, sycophancy, advanced-risk, and Winogender eval datasets. Mostly data; useful for constructing behavior probes. |
| Sycophancy Intervention | `https://github.com/google/sycophancy-intervention` | `code/sycophancy-intervention/` | Code for generating synthetic anti-sycophancy finetuning/eval data. Key files: `code/dataset_pipeline.py`, `code/generate_data.py`. |
| LLM Belief Revision | `https://github.com/peterbhase/LLM-belief-revision` | `code/LLM-belief-revision/` | Rational belief-revision/model-editing testbed. Key file: `main.py`; requires Wikidata5M and model/cache dirs for full runs. |
| CoT Causal Analysis | `https://github.com/StevenZHB/CoT_Causal_Analysis` | `code/CoT_Causal_Analysis/` | Code/data for prompt-reasoning-answer causal analysis. Key scripts: `api_run.sh`, `interfere.sh`, `check.sh`, `mcnemar_test.sh`. |
| LLM Reliability | `https://github.com/wschella/llm-reliability` | `code/llm-reliability/` | Code/results for Nature reliability paper. Includes ReliabilityBench links and encrypted benchmark zips; useful for prompt-stability and avoidance metrics. |
| SYCON-Bench | `https://github.com/JiseungHong/SYCON-Bench` | `code/SYCON-Bench/` | Multi-turn sycophancy benchmark. Entry points: `*/run_benchmark.py` in debate, ethical, and false-presupposition settings. |

## Practical Notes

- Most repositories require API credentials or local model serving for full benchmark runs.
- `CoT_Causal_Analysis`, `SYCON-Bench`, and `llm-reliability` include substantial local data/results and are the largest clones.
- `LLM-belief-revision` full experiments require Wikidata5M plus `MODEL_DIR`, `DATA_DIR`, and `CACHE_DIR`.
- `llm-reliability` benchmark data is intentionally password-protected by the authors to reduce data leakage; the README documents the password and reuse constraints.
- For a first experiment, the lowest-friction code paths are `code/belief-revision`, `code/sycophancy-eval`, `code/cot-unfaithfulness`, and the local datasets in `datasets/`.
