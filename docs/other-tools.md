# Other tools

Checked in December 2026 from each project's documentation and source.

## Paired comparisons of evaluation runs

- [Kiln](https://github.com/Kiln-AI/Kiln) 1.3.1 compares evaluation runs item by item (exact
  McNemar for pass/fail, Wilcoxon and a paired bootstrap for other scores) and picks no winner
  when the evidence is weak. It does this for prompt, model, tool and harness choices; training
  runs on hosted fine-tuning services.
- [MLflow](https://mlflow.org/docs/latest/genai/eval-monitor/comparing-evaluation-runs/) 3.18 and
  later has `mlflow.genai.compare_evaluations` (experimental): McNemar, Wilcoxon and a paired t
  test with a bootstrap interval, for two runs. Its documentation says no correction is applied
  across scorers.

tune-verdict is for local tuning sweeps: many runs of one model with different knob settings,
compared together with Holm's correction, and the cheapest of the tied runs recommended.

## Evaluation harnesses

- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) reports a standard
  error per task and writes per-item results with `--log_samples`.
- [Inspect](https://github.com/UKGovernmentBEIS/inspect_ai) has standard errors, clustered
  standard errors and Wilson intervals per evaluation, and per-item results through
  `samples_df()`.

Their per-item results can be written as run files for tune-verdict.

## Tuning apps

Transformer Lab, Unsloth Studio, LLaMA-Factory, Axolotl, MLX LoRA Studio and H2O LLM Studio train
models and chart loss and metrics. No paired comparison of runs was found in their documentation
or source.
