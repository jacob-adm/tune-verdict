# For agents

Call tune-verdict before you tell someone that one tuning run is better than another.

## When to call it

- You have scored two or more runs, or a tuned model and its base, on the same eval items and
  are about to say which is better or which to keep.
- You are about to pick a run from a sweep by its loss or by its score alone.
- You are about to say one setting of the knobs is better than another. One run per setting
  cannot show that: the seed alone can move a run as far as the knobs do.

Before downloading a model, `tune-verdict check --json --hub ORG/NAME` reads its repo without
the weights. Before the first run on a model folder, check it: `tune-verdict check --json MODEL` (or the
`check_model` tool) reads the folder without loading it. If `ok` is false, tell the person each
finding at level `problem` and do not start a run; say what each `warning` limits. Pass the
knobs you plan to sweep at their largest (`--batch-size`, `--max-seq-length`, `--rank`,
`--layers`); on `may-not-fit`, give the person the `memory.training` range and the knobs that
bring it down before you start.

`tune-verdict verdict` does not train or score; give it the per-item scores you already have.
With an engine installed (mlx-lm on a Mac, or PyTorch with Transformers, PEFT and TRL),
`tune-verdict run` trains one run from knob settings (or, with `--base`, scores the untuned
model) and writes the run file for you:

```sh
tune-verdict run --model MODEL --eval eval.jsonl --out runs/base --base
tune-verdict run --model MODEL --data data --eval eval.jsonl --out runs/r8 --rank 8 --lora-alpha 16
```

To compare settings, sweep them; each knob takes a comma list, and the sweep ends with the
verdict against the base. To judge settings rather than single runs, give several seeds:

```sh
tune-verdict sweep --model MODEL --data data --eval eval.jsonl --out sweep --rank 4,8 --learning-rate 1e-4,3e-4 --seed 0,1,2,3 --json
```

For a person watching, `tune-verdict serve sweep` shows the same folder as a page on
127.0.0.1; `/api/state` on it returns one `tune-verdict-board/1` object.

Through MCP (`tune-verdict mcp`, see [MCP server](mcp.md)), `start_sweep` returns at once and
the sweep runs in the background. Call `sweep_status` now and then, not in a tight loop: a run
takes seconds to hours. A sweep ends when `process.running` is false or `finished` is true.

Exit 2 from `run` or `sweep` means the input was refused before any training, with the reason on
standard error. Exit 1 from `run` means the blow-up alarm stopped the run. The exit code of
`sweep` is the verdict's; `sweep.json` lists runs that were stopped or failed.

To hand over the pick as a model, `tune-verdict export SWEEP --eval eval.jsonl --out export`
fuses it and scores the result against the run. Exit 1 means the export is not the model the
verdict judged; for an MLX run, try `--dequantize`. Do not give the person an export that exited 1
as the recommended run. Through MCP, `start_export` returns at once; follow it with
`export_status` until `stage` is `done`, and treat `result.differs` true as exit 1. Once the
person has loaded the model into Ollama or LM Studio, `tune-verdict compare SWEEP --eval
eval.jsonl --ollama MODEL` (or `--openai MODEL` for LM Studio and other OpenAI-compatible
servers) checks the served copy the same way; exit 1 means it is not the judged model.

When a GGUF does worse than its original model, above all at tool calls, `tune-verdict template
GGUF --against TEMPLATE --eval eval.jsonl --json` tells whether its chat template is the cause.
Exit 1 means one template scores better beyond the noise. `same_template` true
means the template is not the cause: look elsewhere. `scored` false means the model gets the same
prompts from both; for a model that reasons, the server can still separate the reasoning from the
answer differently, so look at a raw reply before ruling the template out. Exit 0 with `scored` true does
not show the two are equally good.

## How to call it

Write one `tune-verdict-run/1` file per run (see [Commands](commands.md)), then:

```sh
tune-verdict verdict --json --base base.json run-a.json run-b.json
```

Read `supported`, `recommended` and `reason`. Exit code 0 means one run is supported, 1 means it
is not, 2 means the input was refused and nothing was judged.

When the question is whether a changed prompt, model or app is better than the original, run each
version at least 3 times on the same items, one results file per run and one folder per version,
and call `tune-verdict changes --json ORIGINAL CHANGE...`. It reads the files DeepEval saves.
For a metric where lower is better, such as a cost, add `--lower-is-better`. Say
`better` only for the names in `better`; `can't tell` is not evidence that two versions are equal.

## What to tell the person

- If `supported` is false, say so. Do not call a run better because its score is higher.
- If runs are tied, name the tied runs and the recommended one, and say why it was picked.
- If `recommended` is the base's name, no tuned run beat the base: say to keep the untuned
  model.
- Quote the `notes` when the eval set is small: they say how large a gap the set can show.
- `settings` is the claim about knobs, `recommended` the run to keep. Call a setting better
  only when `settings` says so. With fewer than 4 seeds per setting it never will: say how many
  seeds its `reason` asks for, rather than reading the settings' mean scores as a ranking.
