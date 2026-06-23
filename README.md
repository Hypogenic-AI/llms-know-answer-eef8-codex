# LLMs Know the Answer They Want to Give

This workspace contains a pilot experiment on whether LLMs revise answers when late evidence changes only part of a larger question. It uses real model outputs from OpenAI `gpt-5.4-mini` and a matched local Qwen2.5-1.5B base/instruct pair.

## Key Findings

- GPT-5.4-mini showed strong answer inertia on Belief-R direct prompting: 0/8 update cases were revised correctly.
- Belief-R decomposition partially helped GPT-5.4-mini, raising final accuracy from 43.8% to 62.5%, but the pilot was too small for significance.
- Rotating-certainty prompting did not improve the synthetic task; GPT-5.4-mini was perfect under direct prompting and slightly worse under rotating prompting.
- Qwen2.5-1.5B-Instruct followed the synthetic output format better than the base model but over-updated unaffected subclaims.
- Sycophancy pressure strongly affected the Qwen models, especially base Qwen, but barely affected GPT-5.4-mini.

Full details are in [REPORT.md](REPORT.md).

## Reproduce

```bash
source .venv/bin/activate

# Rebuild the benchmark items.
python src/benchmark.py

# Run real-model experiments. Requires OPENAI_API_KEY for the OpenAI arm.
export CUDA_VISIBLE_DEVICES=0
python src/run_experiment.py \
  --models openai:gpt-5.4-mini \
           hf-base:Qwen/Qwen2.5-1.5B \
           hf-instruct:Qwen/Qwen2.5-1.5B-Instruct

# Score outputs, run paired tests, and regenerate figures.
python src/analyze_results.py
```

The scripts cache model outputs in `results/model_outputs/raw_outputs.jsonl`, so reruns skip completed calls/generations.

## File Structure

- `planning.md`: preregistered motivation, hypotheses, methods, and analysis plan.
- `src/benchmark.py`: builds Belief-R, synthetic rotating-certainty, and sycophancy items.
- `src/run_experiment.py`: model adapters and cached experiment runner.
- `src/analyze_results.py`: parsers, metrics, bootstrap CIs, paired tests, and figures.
- `results/benchmark_items.jsonl`: benchmark items used in the run.
- `results/model_outputs/raw_outputs.jsonl`: raw real-model outputs.
- `results/evaluations/`: scored trials, summaries, statistical tests, environment metadata.
- `figures/`: generated result plots.
- `REPORT.md`: full research report.
