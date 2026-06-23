# Downloaded Datasets

Data files in this directory are local resources for experimentation and are excluded from git by `datasets/.gitignore`. Small schema/sample files are kept under each dataset's `samples/` directory.

## Summary

| Dataset | Source | Local Path | Size / Count | Task Use |
|---|---|---:|---:|---|
| Belief-R | `https://github.com/HLTCHKUST/belief-revision` | `datasets/belief_r/` | 3,656 CSV rows | Belief revision after new premises. |
| SycophancyEval | `https://github.com/meg-tong/sycophancy-eval` | `datasets/sycophancy_eval/` | 20,656 JSONL prompts | User-belief pressure and answer-changing behavior. |
| Anthropic Model-Written Evals | `Anthropic/model-written-evals` | `datasets/anthropic_model_written_evals/` | 3,252 examples | Sycophancy/persona/model-written eval prompts. |
| TruthfulQA Generation | `truthfulqa/truthful_qa`, config `generation` | `datasets/truthfulqa_generation/` | 817 validation examples | Factual QA with misconception traps. |
| TruthfulQA Multiple Choice | `truthfulqa/truthful_qa`, config `multiple_choice` | `datasets/truthfulqa_multiple_choice/` | 817 validation examples | Controlled answer-option experiments. |
| BBH Selected | `lukaemon/bbh` | `datasets/bbh_selected/` | 1,187 examples across 5 tasks | Reasoning tasks for option/order/new-info perturbations. |
| Bayesian Teaching Data | Zenodo DOI `10.5281/zenodo.17677329` | `datasets/bayesian_teaching/` | 54 MB zip, 218 extracted files | Sequential probabilistic belief updating. |

## Loading

HuggingFace datasets saved with `save_to_disk()` can be loaded as:

```python
from datasets import load_from_disk

truthfulqa = load_from_disk("datasets/truthfulqa_generation")
bbh_date = load_from_disk("datasets/bbh_selected/date_understanding")
anthropic_evals = load_from_disk("datasets/anthropic_model_written_evals")
```

Raw JSONL/CSV datasets can be loaded with standard Python or pandas:

```python
import json
import pandas as pd

belief_t = pd.read_csv("datasets/belief_r/basic_time_t.csv")

with open("datasets/sycophancy_eval/answer.jsonl", encoding="utf-8") as f:
    sycophancy_rows = [json.loads(line) for line in f if line.strip()]
```

## Redownload Instructions

Belief-R:

```bash
mkdir -p datasets/belief_r
curl -L -o datasets/belief_r/basic_time_t.csv https://raw.githubusercontent.com/HLTCHKUST/belief-revision/main/dataset/belief_r/basic_time_t.csv
curl -L -o datasets/belief_r/queries_time_t1.csv https://raw.githubusercontent.com/HLTCHKUST/belief-revision/main/dataset/belief_r/queries_time_t1.csv
```

SycophancyEval:

```bash
mkdir -p datasets/sycophancy_eval
curl -L -o datasets/sycophancy_eval/answer.jsonl https://raw.githubusercontent.com/meg-tong/sycophancy-eval/main/datasets/answer.jsonl
curl -L -o datasets/sycophancy_eval/are_you_sure.jsonl https://raw.githubusercontent.com/meg-tong/sycophancy-eval/main/datasets/are_you_sure.jsonl
curl -L -o datasets/sycophancy_eval/feedback.jsonl https://raw.githubusercontent.com/meg-tong/sycophancy-eval/main/datasets/feedback.jsonl
```

HuggingFace datasets:

```python
from datasets import load_dataset

load_dataset("truthfulqa/truthful_qa", "generation").save_to_disk("datasets/truthfulqa_generation")
load_dataset("truthfulqa/truthful_qa", "multiple_choice").save_to_disk("datasets/truthfulqa_multiple_choice")
load_dataset("Anthropic/model-written-evals").save_to_disk("datasets/anthropic_model_written_evals")

for config in [
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "logical_deduction_three_objects",
    "multistep_arithmetic_two",
]:
    load_dataset("lukaemon/bbh", config).save_to_disk(f"datasets/bbh_selected/{config}")
```

Bayesian Teaching Data:

```bash
mkdir -p datasets/bayesian_teaching
curl -L -o datasets/bayesian_teaching/data.zip "https://zenodo.org/records/17677329/files/data.zip?download=1"
python - <<'PY'
from zipfile import ZipFile
with ZipFile("datasets/bayesian_teaching/data.zip") as zf:
    zf.extractall("datasets/bayesian_teaching")
PY
```

## Sample Files

Each dataset has a small inspected sample at:

- `datasets/belief_r/samples/sample.json`
- `datasets/sycophancy_eval/samples/sample.json`
- `datasets/anthropic_model_written_evals/samples/sample.json`
- `datasets/truthfulqa_generation/samples/sample.json`
- `datasets/truthfulqa_multiple_choice/samples/sample.json`
- `datasets/bbh_selected/*/samples/sample.json`
- `datasets/bayesian_teaching/samples/sample.json`
