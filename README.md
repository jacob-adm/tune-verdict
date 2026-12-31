# tune-verdict

[![Release](https://img.shields.io/github/v/release/jacob-adm/tune-verdict?style=flat-square&color=0F6378&label=release)](https://github.com/jacob-adm/tune-verdict/releases/latest) [![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https://raw.githubusercontent.com/jacob-adm/tune-verdict/main/pyproject.toml&style=flat-square&color=0F6378&label=python)](https://github.com/jacob-adm/tune-verdict/blob/main/pyproject.toml) [![Licence](https://img.shields.io/github/license/jacob-adm/tune-verdict?style=flat-square&color=0F6378&label=licence)](https://github.com/jacob-adm/tune-verdict/blob/main/LICENSE)

tune-verdict fine-tunes open-weight models on a Mac with MLX or on Linux with PyTorch, sweeps the
knobs, and tells you which runs really did better on your own eval set, item by item, instead of
which had the lowest loss.

Tuning a model means trying knob settings (learning rate, LoRA rank, epochs) and keeping the run
that did best. Tuning tools show a loss chart for that. In a sweep of six LoRA runs of a small
model on a date-formatting task, the lowest validation loss was 0.242, against 0.243 for three
other runs, and those four runs scored 99.5% to 100% on 200 held-out items. The chart's pick was
the run with the largest adapter, and on the eval set it did no better than a run a quarter of
its size.

tune-verdict compares runs item by item on your own eval set. It names a winner only when the gap
is larger than the noise, and when runs are tied it recommends the cheapest of them. With the
untuned model as a base, it also says whether tuning helped at all.

## Example output

The demo sweep: six LoRA runs of Gemma 3 270M learning to rewrite dates, recorded from the page
`tune-verdict serve` shows while they trained on a Mac, sped up. [Quick start](#quick-start) runs it.

<p align="center"><img src="https://raw.githubusercontent.com/jacob-adm/tune-verdict/main/docs/screenshots/board.gif" alt="tune-verdict's page following a sweep of six LoRA runs: the verdict, each run's score with its 95% interval against the untuned model, and the loss curves"></p>

The verdict on the six runs of the study above and the untuned model, from the files in
`tests/data/study`:

<p align="center"><img src="https://raw.githubusercontent.com/jacob-adm/tune-verdict/main/docs/screenshots/tune-verdict.svg" alt="tune-verdict verdict on six LoRA runs and the untuned model"></p>

The cost column is each run's trainable LoRA parameters. It exits 1 because no single run is
supported.

## Requirements

- Python 3.11 or later, on macOS, Linux or Windows.
- The verdict, `changes`, `check`, `plan` and `compare` use only the standard library. `template`
  also needs llama.cpp's `llama-server`.
- To train and export: the MLX engine on Apple Silicon, or the PyTorch engine. CI trains a real
  model with PyTorch on Linux and Windows on the CPU on every change and once a week. CUDA and the
  Apple GPU have not been tested. The MLX engine has been tested on an M4 Pro, not in CI. Each extra
  installs a library from the version tested up to, but not including, its next release series
  that may change its interface: mlx-lm 0.32.2 to 0.33, mlx 0.32.5 to 0.34, PyTorch 2.16 to 3,
  Transformers 5.27 to 6, PEFT 0.22 to 0.23, TRL 1.20 to 2 and Datasets 5.2 to 6.

## Install

Into a virtual environment: Homebrew's Python and many Linux distributions refuse `pip install`
outside one, and the `python3` that comes with macOS is older than 3.11.

From GitHub:

```sh
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install git+https://github.com/jacob-adm/tune-verdict
python3 -m pip install "tune-verdict[mlx] @ git+https://github.com/jacob-adm/tune-verdict"   # with the MLX engine
python3 -m pip install "tune-verdict[torch] @ git+https://github.com/jacob-adm/tune-verdict" # with the PyTorch engine
```

On Windows, activate with `.venv\Scripts\activate` and write `python` for `python3`.

From a clone, as in [Quick start](#quick-start). On a Linux machine without a GPU, install
PyTorch's CPU build first, which is much smaller:
`python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## How it works

Each run is one JSON file of per-item scores keyed by item id, so the runs are compared on the
same items. Pass/fail scores use an exact McNemar test, which looks only at the items one run
gets right and the other gets wrong. Other scores use a paired permutation test with a fixed
seed. The best run is compared with every other run, and Holm's correction keeps the chance of
any false win at the chosen level for the comparisons together. Runs the best one does not beat
are tied with it. Each score gets a Wilson interval (pass/fail) or a normal interval (other
scores).

When runs differ only by seed, the verdict also judges each setting of the knobs over its
seeds. A setting is called worse than the best only when the gap is beyond both the seed noise
(an exact permutation test that splits the two settings' runs between them every way) and the
item noise (the paired test on each setting's average over its seeds). Those tests assume
nothing about how a setting's runs spread, so they need seeds: at least 4 in each setting to
tell two settings apart, and 6 to beat the base, at alpha 0.05 for one comparison. Holm's
correction across several settings asks for more, and the verdict says how many.

`changes` judges each change against an original that was itself run several times. It adds the
noise between items to any shift that whole runs share, such as a judge that is stricter for one
run, and applies Holm's correction for the number of changes.

The command exits 0 when one run is supported: it beats every other run and, with `--base`, it
beats the base. It exits 1 when no run is supported and 2 on an error.

## Commands

```
tune-verdict verdict [--json] [--base FILE] [--alpha A] RUN_FILE...
tune-verdict run --model M --eval FILE --out DIR (--data DIR | --base) [KNOB...] [--json]
tune-verdict sweep --model M --data DIR --eval FILE --out DIR [--KNOB V1,V2...] [--json]
tune-verdict serve [--port N] DIR
tune-verdict mcp
tune-verdict check [--json] [--hub [--revision R]] [--batch-size N ...] MODEL
tune-verdict export RUN_OR_SWEEP --eval FILE --out DIR [--dequantize] [--json]
tune-verdict compare RUN_OR_SWEEP --eval FILE (--ollama|--openai) MODEL [--host H] [--json]
tune-verdict plan (--eval FILE | --items N) [--changed P1,P2...] [--runs K] [--gain G] [--json]
tune-verdict template GGUF --against TEMPLATE --eval FILE [--json]
tune-verdict changes [--metric NAME] [--lower-is-better] [--alpha A] [--json] ORIGINAL CHANGE...
tune-verdict --version
```

- `verdict` judges runs from their per-item scores, from tune-verdict or any other trainer.
- `check` reads a model folder or Hugging Face repo for what would stop a run, and estimates the
  memory an MLX run needs.
- `plan` says how small a gain an eval set can show, before any training.
- `run` trains and scores one run, and `sweep` a grid of knob values. Both first count what
  `--max-seq-length` would cut from the training data.
- `serve` shows a sweep on a local page while it trains.
- `export` fuses the pick into its base model and checks that it still scores the same.
- `compare` does the same check for a copy that Ollama or LM Studio serves.
- `template` says whether the chat template in a GGUF gives the model other prompts than its
  original's template, and whether that changes the score. It runs llama.cpp's `llama-server`.
- `changes` says which changes to a prompt, model or app beat the original, from repeated runs of
  each. It reads the results DeepEval saves, or run files.
- `mcp` offers most of these commands to a coding agent: `claude mcp add tune-verdict -- tune-verdict mcp`.

## Quick start

The demo, from a clone on a Mac with Apple Silicon. The sweep downloads Gemma 3 270M from Hugging
Face the first time (about 500 MB) and took about five minutes on an M4 Pro:

```sh
git clone https://github.com/jacob-adm/tune-verdict && cd tune-verdict
python3 -m venv .venv && . .venv/bin/activate   # Python 3.11 or later
python3 -m pip install ".[mlx]"
python3 demo/make_data.py demo/data
tune-verdict sweep --model lmstudio-community/gemma-3-270m-it-MLX-8bit \
  --data demo/data --eval demo/data/eval.jsonl --out demo/sweep \
  --rank 4,16 --learning-rate 1e-5,1e-4,1e-3 --iters 200 --batch-size 8 --layers 16 \
  --max-seq-length 256 --seed 18 --steps-per-report 10 --steps-per-eval 50 --max-tokens 16
# in a second terminal, once the sweep prints its first line:
. .venv/bin/activate && tune-verdict serve demo/sweep
```

[The demo](https://github.com/jacob-adm/tune-verdict/blob/main/demo/README.md) describes the task and what the sweep printed.

## Documentation

- [For coding agents](https://github.com/jacob-adm/tune-verdict/blob/main/docs/AGENTS.md): when an agent should call tune-verdict, and how to read
  its JSON.
- [Commands](https://github.com/jacob-adm/tune-verdict/blob/main/docs/commands.md): arguments, knobs, the board, the eval file, the run file and
  the JSON output.
- [Guide](https://github.com/jacob-adm/tune-verdict/blob/main/docs/guide.md): checking a model, training on a Mac or Linux, sizing the eval set,
  sweeping, watching, exporting and comparing a served copy.
- [MCP server](https://github.com/jacob-adm/tune-verdict/blob/main/docs/mcp.md): setting it up, the protocol and the tools.
- [Demo](https://github.com/jacob-adm/tune-verdict/blob/main/demo/README.md): the task, the commands and what the sweep printed.
- [Limitations and security](https://github.com/jacob-adm/tune-verdict/blob/main/docs/limitations-and-security.md): what the verdict cannot say,
  and what each engine and command reads, writes and runs.
- [Other tools](https://github.com/jacob-adm/tune-verdict/blob/main/docs/other-tools.md): what else compares runs, side by side.
- [Contributing](https://github.com/jacob-adm/tune-verdict/blob/main/CONTRIBUTING.md): running the tests, including the live engine tests.
- [Reporting a vulnerability](https://github.com/jacob-adm/tune-verdict/blob/main/SECURITY.md)

## License

Apache License 2.0; see [LICENSE](https://github.com/jacob-adm/tune-verdict/blob/main/LICENSE).
