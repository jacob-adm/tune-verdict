# Contributing

## Tests

```sh
python3 -m unittest discover -s tests
```

The suite runs the real statistics and command on the per-item results of six LoRA runs and the
untuned model under `tests/data/study`, and on runs built to have a known answer. It checks the
textbook values of each test, the input that is refused, and that the example in the README is
what the command prints. Nothing is mocked and nothing uses a network.

The engine tests assemble run files from the recorded events and outputs of a real MLX run
(`tests/data/mlx-run`). The live engine test trains and scores for real; it runs where mlx-lm is
installed and `TUNE_VERDICT_MLX_MODEL` names a local MLX model folder:

```sh
TUNE_VERDICT_MLX_MODEL=/path/to/gemma-3-270m-it-MLX-8bit python3 -m unittest discover -s tests
```

The PyTorch engine has the same two kinds of test: recorded events and outputs of real runs on
Linux (`tests/data/torch-run`), and live tests that run where PyTorch, Transformers, PEFT, TRL and
Datasets are installed and `TUNE_VERDICT_TORCH_MODEL` names a local Transformers model folder:

```sh
TUNE_VERDICT_TORCH_MODEL=/path/to/SmolLM2-135M-Instruct python3 -m unittest discover -s tests
```

The MCP live tests start, follow and stop real sweeps with the first engine whose variable is
set.

CI runs the PyTorch live tests on every change and once a week, on Linux on the CPU with
SmolLM2-135M-Instruct at a fixed revision, and fails if any of them is skipped. The MLX live
tests run only where an MLX model is set.

The MLX live tests train about ten short runs (about two minutes on an M4 Pro). The TensorBoard test
reads the event files with TensorBoard's own reader; it runs where the `tensorboard` package is
installed.

## Changes

The engine extras cap each library below its next release series. To raise a cap, run that
engine's live tests with the new series installed, then change `pyproject.toml` and the README's
Requirements together; the tests compare them.

Keep the verdict in the standard library. A change to the output changes the README example and
[Commands](docs/commands.md) in the same commit; the tests compare them.
