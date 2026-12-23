# Guide

From a model folder to the run you keep. [Commands](commands.md) has every argument, file format and exit status.

## Check a model first

`tune-verdict check` reads a local model folder without loading the weights. It counts the
parameters from the safetensors headers, names the tokenizer files and where the chat template
is, reads the license from the model card, and lists what would stop or limit a run: no
config, pickle weights, a missing shard, a missing chat template, or code that ships with the
model. It estimates the memory an MLX LoRA run needs, for the run knobs you give it (`--batch-size`,
`--max-seq-length`, `--rank`, `--layers`, `--grad-checkpoint`), and warns when that may not fit
this machine.

```console
$ tune-verdict check SmolLM2-135M-Instruct
Model: SmolLM2-135M-Instruct
  llama (LlamaForCausalLM)
  30 layers, hidden 576, 9 heads (3 key-value), head size 64, MLP 1536
  vocabulary 49152, context 8192, dtype bfloat16, tied embeddings
Weights: 134,515,008 parameters in 1 file, 269.0 MB (BF16 269.0 MB), 16.0 bits per weight
Tokenizer: tokenizer.json, tokenizer_config.json, vocab.json, merges.txt, special_tokens_map.json; chat template in tokenizer_config.json
License: apache-2.0
Memory to train (MLX, LoRA rank 8 on 16 layers, batch 4 x 2,048 tokens): 5.4 GB to 12.2 GB, estimate 8.9 GB
  weights 269.0 MB, LoRA state 20.8 MB (1,302,528 trainable), activations 8.3 GB (1.0 MB a token), fixed 235.0 MB
KV cache to generate: 23.0 MB per 1,000 tokens, 188.7 MB at the full context of 8,192
0 problems: nothing found that stops a run.
```

It exits 1 when it finds a problem. `--json` prints the same as one `tune-verdict-check/1`
object; see [Commands](commands.md#tune-verdict-check). With `--hub`, it checks a Hugging
Face repo before you download it, reading only its small files and the safetensors headers:

```sh
tune-verdict check --hub HuggingFaceTB/SmolLM2-135M-Instruct
```

## Train and score on a Mac

`tune-verdict run` trains one run from knob settings with mlx-lm, scores your eval set item by
item and writes a run file for the verdict. With `--base` it scores the untuned model. One run
on an M4 Pro, with the small date task in `tests/data/dates` and gemma-3-270m-it (MLX, 8-bit):

```console
$ tune-verdict run --model MODEL --eval dates/eval.jsonl --out runs/base --base
base: scored without training in 3.7 s.
6 of 24 right (exact match). Run file: runs/base/run.json
$ tune-verdict run --model MODEL --data dates --eval dates/eval.jsonl --out runs/r4 --rank 4 --lora-alpha 8 --iters 30
r4-a8-lr0.0001-i30: trained 30 iterations in 8.7 s, validation loss 0.413, 843,776 trainable parameters.
23 of 24 right (exact match). Run file: runs/r4/run.json
$ tune-verdict verdict --base runs/base/run.json runs/r4/run.json
24 items, scored pass/fail; alpha 0.05 for the comparisons together.
Base (base): score 0.250 (95% interval 0.120-0.449).
run                 score  95% interval  vs best  cost     vs base
r4-a8-lr0.0001-i30  0.958  0.798-0.993   best     843,776  better (p<0.0001)

r4-a8-lr0.0001-i30 is the only run. It beats the base beyond the noise.
Recommended: r4-a8-lr0.0001-i30.
An exact paired test needs at least 6 items that one run gets right and the other gets wrong, all the same way, before p falls below 0.05.
With 24 items a score near 50% has a 95% interval about 37 points wide.
```

The knob is LoRA alpha, as in PEFT; the engine gives mlx-lm `scale = alpha / rank`, and alpha is
2 x rank unless you set it. mlx-lm's own default scale of 20 at rank 8 is alpha 160. The run
folder keeps the adapter, the training log, every loss report as JSON lines (`events.jsonl`),
the same losses for TensorBoard, and each model output (`outputs.jsonl`).

## Train and score on Linux

`--engine torch` runs the same commands with PyTorch, PEFT and TRL; with `--engine auto`, the
default, it is used wherever mlx-lm is not installed. The same task on Linux, on the CPU in a
container with no network, with SmolLM2-135M-Instruct. `--mask-prompt` trains on the answers
only:

```console
$ tune-verdict run --engine torch --model MODEL --eval dates/eval.jsonl --out runs/base --base
base: scored without training in 31 s.
0 of 24 right (exact match). Run file: runs/base/run.json
$ tune-verdict run --engine torch --model MODEL --data dates --eval dates/eval.jsonl --out runs/r4 --rank 4 --lora-alpha 8 --iters 30 --learning-rate 1e-3 --mask-prompt
r4-a8-lr0.001-i30: trained 30 iterations in 195.5 s, validation loss 0.003, 651,264 trainable parameters.
21 of 24 right (exact match). Run file: runs/r4/run.json
$ tune-verdict verdict --base runs/base/run.json runs/r4/run.json
24 items, scored pass/fail; alpha 0.05 for the comparisons together.
Base (base): score 0.000 (95% interval 0.000-0.138).
run                score  95% interval  vs best  cost     vs base
r4-a8-lr0.001-i30  0.875  0.690-0.957   best     651,264  better (p<0.0001)

r4-a8-lr0.001-i30 is the only run. It beats the base beyond the noise.
Recommended: r4-a8-lr0.001-i30.
An exact paired test needs at least 6 items that one run gets right and the other gets wrong, all the same way, before p falls below 0.05.
With 24 items a score near 50% has a 95% interval about 37 points wide.
```

The run file's `engine` records the device and the versions of PyTorch, Transformers, PEFT, TRL
and Datasets.

## Size the eval set first

`tune-verdict plan` says, before any training, how small a gain the eval set can show. Two runs
give the same answer on most items; the verdict can only judge them on the items that change.
On 400 items, with alpha 0.05 and 80% power:

```console
$ tune-verdict plan --items 400 --gain 3
400 items. A run beats another when the exact paired test gives p <= 0.05; the power asked is 80%.

Items changed   Smallest gain found  Items for a 3-point gain
5% (20 items)   3.3 points           463
10% (40 items)  4.6 points           920
20% (80 items)  6.5 points           1800
```

`--runs 8` splits alpha over a sweep's eight runs against the base. See
[Commands](commands.md#tune-verdict-plan).

## Sweep the knobs

`tune-verdict sweep` takes comma lists of knob values, scores the base once, trains and scores
every combination, and ends with the verdict. The same task, four runs:

```console
$ tune-verdict sweep --model MODEL --data dates --eval dates/eval.jsonl --out sweep --rank 4,8 --learning-rate 1e-4,3e-4 --iters 30 --steps-per-eval 10
base: 6 of 24 right, scored in 3.2 s
[1/4] r4-lr0.0001: 23 of 24 right, validation loss 0.408, 8.5 s
[2/4] r4-lr0.0003: 21 of 24 right, validation loss 0.295, 9 s
[3/4] r8-lr0.0001: 23 of 24 right, validation loss 0.358, 8.8 s
[4/4] r8-lr0.0003: 18 of 24 right, validation loss 0.302, 8.5 s

24 items, scored pass/fail; alpha 0.05 for the comparisons together.
Base (base): score 0.250 (95% interval 0.120-0.449).
run          score  95% interval  vs best          cost       vs base
r4-lr0.0001  0.958  0.798-0.993   best             843,776    better (p<0.0001)
r4-lr0.0003  0.875  0.690-0.957   tied (p=0.5000)  843,776    better (p=0.0003)
r8-lr0.0001  0.958  0.798-0.993   tied (p=1.0000)  1,687,552  better (p<0.0001)
r8-lr0.0003  0.750  0.551-0.880   tied (p=0.0625)  1,687,552  better (p=0.0018)

No single winner: 4 runs are tied with the best within the noise. r4-lr0.0001 is the cheapest of them. It beats the base beyond the noise.
Recommended: r4-lr0.0001.
An exact paired test needs at least 6 items that one run gets right and the other gets wrong, all the same way, before p falls below 0.05.
With 24 items a score near 50% has a 95% interval about 37 points wide.
Losses for TensorBoard: tensorboard --logdir sweep
```

The run with the lowest validation loss, `r4-lr0.0003` at 0.295, is not the run with the most
right answers: it got 21 of 24 against 23 of 24. With 24 items the verdict cannot tell the four
runs apart, so it says so and recommends the cheapest of them.

`tensorboard --logdir sweep` shows the losses of every run side by side, while they train. A run
whose loss blows up is stopped early and left out of the verdict: with alpha 80 at rank 4,
batch size 8 and learning rate 1e-3, the training loss on this task reached 17.2 at step 10,
against 5.7 before training, and the run was stopped there.

## Watch it on a page

```sh
tune-verdict serve sweep
```

prints `Board for sweep: http://127.0.0.1:8765/ (Ctrl-C to stop)`. The page shows the verdict
in a sentence, each run's score with its 95% interval drawn against the base's, the validation
or training loss of every run, and a table of the runs with the knobs that differ. When runs
differ only by seed, a Settings section shows each setting's seeds as dots against the base,
with the setting's mean, and the verdict on the settings. Hover a mark
for its numbers; click a run in the legend to pick out its line. Started while a sweep trains,
the page follows it: losses as they are reported, and the verdict over the runs finished so
far. It serves only 127.0.0.1 and loads nothing from the network.

## Export the pick

`tune-verdict export` fuses the run a sweep's verdict recommends (or any run folder) into its
base model, then scores the result on the same eval items and compares it with the run item by
item. Fusing can change a model: on a sweep of Gemma 3 270M (8-bit), the plain fuse
re-quantized the weights and lost 8 of 400 items the run got right (exact McNemar p = 0.008);
with `--dequantize` the export scored the same as the run.

```sh
tune-verdict export sweep --eval eval.jsonl --out export --dequantize
```

It exits 1 when the export differs from the run beyond the noise. The model is in
`export/model`.

## Compare what Ollama or LM Studio serves

`tune-verdict compare` scores the run's eval items through a model that Ollama, LM Studio or
another OpenAI-compatible server (such as llama.cpp's `llama-server`) serves, and compares the
answers with the run's, as `export` does. A served copy is a different program running the
model, often with its own chat template. On a SmolLM2-135M run (93.5%), the MLX export gave the
same 400 answers:

| Served copy | Score | Identical answers | Lost / gained |
|:--|--:|--:|--:|
| LM Studio, the MLX export | 93.25% | 398 | 1 / 0 |
| LM Studio, Q4_K_M GGUF | 92.25% | 392 | 5 / 0 |
| llama-server, Q4_K_M GGUF | 92.25% | 392 | 5 / 0 |
| Ollama, bf16 GGUF | 93.25% | 390 | 3 / 2 |
| Ollama, Q4_K_M GGUF | 92.0% | 390 | 7 / 1 |
| Ollama, Q2_K GGUF | 83.8% | 344 | 47 / 8 (exit 1) |

```sh
tune-verdict compare sweep --eval eval.jsonl --ollama my-pick
tune-verdict compare sweep --eval eval.jsonl --openai my-pick      # LM Studio on 127.0.0.1:1234
```

It exits 1 when the served copy differs from the run beyond the noise, and lists the changed
answers. [Commands](commands.md#tune-verdict-compare) has the steps to put an export into
Ollama or LM Studio.

## Use it from a coding agent

```sh
claude mcp add tune-verdict -- tune-verdict mcp
```

`tune-verdict mcp` is an MCP server over standard input and output. An agent can judge run files
(`verdict`), see which engines are installed (`engines`), plan the eval set size (`plan`), and
start a sweep, follow it and stop
it (`start_sweep`, `sweep_status`, `stop_sweep`). It can also export the pick and read whether
it still answers like the run (`start_export`, `export_status`). A sweep or an export is
checked as the command checks it, then runs in the background, so a long one does not hold the
agent's call open. The server speaks the 2026-07-28 protocol and serves clients that open with
`initialize`.
