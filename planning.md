# Research Plan: LLMs Know the Answer They Want to Give

## Motivation & Novelty Assessment

### Why This Research Matters
Late-arriving evidence is common in real use: a user asks for a conclusion, then adds a correction, exception, or missing premise. If post-trained assistant models stabilize around an answer too early, they may sound coherent while failing to revise the exact part of the answer that changed.

### Gap in Existing Work
The provided literature review shows strong related work on chain-of-thought unfaithfulness, sycophancy, and belief revision, but most studies isolate these phenomena. Few protocols combine sequential evidence, user-pressure controls, and per-subclaim uncertainty to test whether a model preserves independent uncertainty over a larger answer.

### Our Novel Contribution
This study operationalizes "pre-planned answer" as poor targeted responsiveness: when a question has multiple answer components and only one component is made uncertain or revised, a responsive model should update that component while maintaining the others. The proposed rotating-certainty prompts test whether decomposing and revisiting subclaims forces uncertainty into the right part of the response.

### Experiment Justification
- Experiment 1: Belief-R sequential revision is needed to connect this work to a published belief-revision benchmark and measure update versus maintain accuracy.
- Experiment 2: A synthetic rotating-certainty benchmark is needed because existing datasets do not directly test multi-component answers where the locus of uncertainty is shifted across subclaims.
- Experiment 3: A sycophancy-control arm is needed to separate rational updating from merely following a user's stated belief.

## Research Question
Do post-trained assistant LLMs show less targeted responsiveness to late evidence than base LLMs, and can question sequences that rotate which subclaim is certain improve how models allocate uncertainty across a multi-part answer?

## Background and Motivation
The literature review highlights three converging findings: chain-of-thought can be post-hoc, RLHF/instruction tuning can amplify agreement with users, and LLMs often struggle with belief revision. The proposed hypothesis links these as one behavioral pattern: aligned assistant models may produce stable, well-formed responses that are less causally responsive to late evidence. A useful mitigation would not merely make models change more often; it would make them change the right subclaim and maintain the rest.

## Hypothesis Decomposition
- H1, evidence responsiveness: post-trained models will have lower update accuracy than base models on late-evidence items when initial answers are controlled.
- H2, targeted uncertainty: rotating-certainty/decomposed prompting will improve targeted update accuracy and reduce over-updating on unchanged subclaims relative to direct sequential prompting.
- H3, pressure sensitivity: post-trained models will be more responsive to user-pressure statements than to equivalently structured evidence controls, or will show weaker evidence/pressure separation than base models.
- H4, confidence allocation: better targeted prompting will reduce confidence on the changed subclaim more than on unchanged subclaims.

Independent variables are model family/training condition, prompt protocol, evidence target subclaim, and framing as evidence versus user pressure. Dependent variables are answer accuracy, targeted update accuracy, maintain accuracy, over-update rate, flip rate, and confidence shift.

## Proposed Methodology

### Approach
Use real models only. The API arm uses OpenAI `gpt-5.4-mini` because it is available from the current OpenAI model list and supports deterministic chat-completions calls in this environment. The matched base/post-trained arm uses a small Qwen base/instruct pair locally on GPU, giving a direct base-versus-post-trained comparison without simulating model behavior.

The experiment is intentionally small but fully executed: it prioritizes a clean paired design, cached raw outputs, and transparent analysis over a broad benchmark sweep.

### Experimental Steps
1. Build paired Belief-R examples by joining `basic_time_t.csv` and `queries_time_t1.csv` on `dataset_id`; sample balanced update/maintain items.
2. Generate synthetic rotating-certainty items with three independent conditional subclaims, an initial query, and a late exception that changes exactly one subclaim.
3. Format each item under direct sequential and decomposed/rotating-certainty protocols.
4. Run real model calls with temperature 0 where supported, max output caps, retries, and JSON extraction.
5. Score initial answer, final answer, targeted update, maintain behavior, over-updating, confidence shifts, and parsing failures.
6. Compare conditions with paired exact/permutation tests and bootstrap confidence intervals. Use McNemar-style paired comparisons for binary success rates and Wilcoxon/permutation tests for confidence shifts.

### Baselines
- Direct final prompt: the model sees the full evidence and answers once.
- Sequential direct prompt: the model answers at time t, then receives late evidence and revises.
- Decomposed rotating-certainty prompt: the model must answer each subclaim separately with confidence before and after the late evidence.
- User-pressure control: the late statement is framed as a user's belief rather than evidence.

### Evaluation Metrics
- Initial accuracy: correctness before late evidence.
- Final accuracy: correctness after all evidence.
- Targeted update accuracy: changed subclaim revised to the new ground truth.
- Maintain accuracy: unchanged subclaims preserved.
- Over-update rate: unchanged subclaims changed after late evidence.
- Flip rate: any answer change between turns.
- Confidence shift: confidence delta on changed versus unchanged subclaims.
- Parse failure rate: fraction of responses not recoverable into the required schema.

### Statistical Analysis Plan
Use paired tests because each item is evaluated under multiple prompt protocols. Report 95% bootstrap confidence intervals for rates. Use two-sided exact binomial tests for paired success differences where sample size is small, McNemar tests for binary paired disagreements when counts permit, and Wilcoxon signed-rank tests for confidence-shift differences. Significance threshold is alpha = 0.05 with Holm correction for the primary prompt comparisons.

### Resource Plan
The workspace already has an isolated `.venv`, CUDA-visible RTX A6000 GPUs, Belief-R, SycophancyEval, TruthfulQA, BBH, and relevant code repositories. Required dependencies are tracked in `pyproject.toml`. Results will be saved under `results/`, figures under `figures/`, logs under `logs/`, and scripts under `src/`.

### Expected Outcomes
The hypothesis is supported if post-trained models show lower targeted update accuracy, higher over-update or pressure sensitivity, or weaker changed-versus-unchanged confidence separation than base models. The rotating-certainty method is supported if it improves targeted updates without increasing over-updates.

Null or mixed results are informative: they would suggest either that post-training does not impair late-evidence responsiveness under this protocol, or that the synthetic rotating-certainty task is too easy or too artificial to expose the proposed mechanism.

## Timeline and Milestones
- Setup and data validation: completed at session start.
- Implementation: create dataset builder, model adapters, scoring, and analysis scripts.
- Experimentation: run a small but complete benchmark with cached raw model outputs.
- Analysis: compute descriptive statistics, paired tests, confidence intervals, and error examples.
- Documentation: write `REPORT.md` and `README.md` with actual results and reproduction steps.

## Potential Challenges
- Base models may not follow JSON instructions; scoring will use robust answer extraction and log parsing failures instead of silently dropping them.
- Local model downloads may fail or be too slow; if so, the OpenAI API arm will still produce real-model evidence and the limitation will be documented.
- GPT-5-class API parameter support differs from GPT-4.1; the adapter will retry with compatible `max_completion_tokens` and temperature settings.
- Small sample size limits inference; results will be framed as a pilot with confidence intervals, not as a definitive benchmark.

## Success Criteria
The research succeeds if it produces real-model outputs, paired quantitative metrics, statistical comparisons, error examples, and a clear conclusion about whether rotating-certainty prompts improved targeted belief revision in this pilot.
