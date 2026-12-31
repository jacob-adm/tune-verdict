# Commands

## tune-verdict verdict

```
tune-verdict verdict [--json] [--base FILE] [--alpha A] RUN_FILE...
```

Compares runs item by item and names a winner only beyond the noise. When runs differ only by
seed, the text ends with a table of the settings, each judged over its seeds (`settings`
below).

| Argument | Meaning |
|:--|:--|
| `RUN_FILE` | One `tune-verdict-run/1` file per run. Give two or more, or one with `--base`. |
| `--base FILE` | The untuned model's run file. Every run is also compared with it. |
| `--alpha A` | Significance level for the comparisons together, 0.0001 to 0.2. Default 0.05. |
| `--json` | Print one `tune-verdict-verdict/1` object instead of text. |

Exit codes: 0 when one run is supported (it beats every other run beyond the noise and, with
`--base`, it beats the base), 1 when no run is supported, 2 on an error. On an error nothing is
printed to standard output and the message names the file.

## tune-verdict run

```
tune-verdict run --model M --eval FILE --out DIR (--data DIR | --base) [KNOB...] [--json]
```

Trains one run, scores the eval set item by item and writes `run.json` in `--out` for
`tune-verdict verdict`. With `--base` it scores the untuned model and trains nothing. Two
engines train: MLX (mlx-lm, Apple Silicon), `python3 -m pip install "tune-verdict[mlx]"`, and
PyTorch (Transformers, PEFT and TRL; Linux, or any machine PyTorch runs on),
`python3 -m pip install "tune-verdict[torch]"`.

| Argument | Meaning |
|:--|:--|
| `--model M` | A local model folder or a Hugging Face repo id: an MLX model for `mlx`, a Transformers model for `torch`. |
| `--eval FILE` | The eval set (below). |
| `--out DIR` | A new or empty folder for the run. |
| `--data DIR` | A folder with `train.jsonl` and `valid.jsonl` in an mlx-lm data format (chat, completions or text). Both engines read the same files. |
| `--engine` | `mlx`, `torch` or `auto` (default): MLX when mlx-lm is installed, else PyTorch. |
| `--base` | Score the untuned model; train nothing. |
| `--name NAME` | The run's name. Default: from the knobs, such as `r4-a8-lr0.0001-i30`, or `base`. |
| `--match` | `exact` (default): the first non-empty line of the output equals the answer. `contains`: the answer appears anywhere in the output. `json`: the output's JSON value equals the answer's (see [JSON answers](#json-answers)). |
| `--max-tokens N` | Longest answer generated, 1 to 8192. Default 64. |
| `--json` | Print the run file instead of the two-line summary. |

Knobs, with their defaults. They are mlx-lm's defaults except `--lora-alpha` (2 x rank) and
`--learning-rate` (mlx-lm's 1e-5 is low for LoRA).

| Knob | Default | Meaning |
|:--|:--|:--|
| `--fine-tune-type` | `lora` | `lora`, `dora` or `full`. |
| `--rank` | 8 | LoRA rank, 1 to 1024. |
| `--lora-alpha` | 2 x rank | LoRA alpha. mlx-lm gets `scale = alpha / rank`; PEFT gets alpha. |
| `--dropout` | 0 | LoRA dropout, 0 to 0.9. |
| `--learning-rate` | 1e-4 | |
| `--iters` | 1000 | Training steps; one step is one optimizer update, of `--grad-accumulation` batches. |
| `--batch-size` | 4 | |
| `--layers` | 16 | Layers trained, counted from the last; -1 for all. |
| `--max-seq-length` | 2048 | Longer examples are cut; see [the data check](#the-data-check). |
| `--optimizer` | `adam` | `adam`, `adamw`, `sgd`, `adafactor` or `muon` (MLX only). |
| `--lr-schedule` | `constant` | `constant`, `cosine` or `linear`: after the warmup the learning rate holds, or falls towards 0 by the last step along a half cosine or a straight line. |
| `--warmup` | 0 | Steps over which the learning rate rises in a straight line from 0 to `--learning-rate`; less than `--iters`. |
| `--grad-accumulation` | 1 | Batches whose gradients are averaged into one optimizer step, 1 to 1024: the step sees `--batch-size` times this many examples, with the memory of one batch. |
| `--mask-prompt` | off | Train on the answers only (chat and completions data). |
| `--grad-checkpoint` | off | Less memory, slower. |
| `--seed` | 0 | |
| `--steps-per-eval` | 200 | Validation loss every this many steps, and at the first and last. |
| `--steps-per-report` | 10 | Training loss every this many steps. |
| `--stop-above` | 2 | The blow-up alarm (below). 0 turns it off; otherwise 1 to 1000. |

`--iters`, `--warmup`, `--steps-per-eval` and `--steps-per-report` count optimizer steps on both
engines, as the training reports and TensorBoard do: each report is numbered by the optimizer
steps done when it was taken. mlx-lm counts its own `iters` in batches, so with
`--grad-accumulation 4` tune-verdict gives it four times `--iters`. mlx-lm validates before a
step's update, so its validation at the 20th step comes after 19 updates (labelled 19) and none
comes after the last update; transformers validates after the update (labelled 20). The schedules are each
engine's own: mlx-lm's `linear_schedule` and `cosine_decay` after its linear warmup, and
transformers' `constant_with_warmup`, `cosine` and `linear`. Both give the first step a
rate of 0, and on the same knobs their curves differ by one step: mlx-lm holds the peak rate for
one more step after the warmup.

### The data check

Before training, every example in `train.jsonl` and `valid.jsonl` is counted with the model's
own tokenizer and chat template, the way mlx-lm builds it. The row format comes from the first
row: a chat row is the template of all its messages, and its answer starts after the template of
all but the last; a prompt and completion row is a user turn and an assistant turn; a text row
is its tokens and an end token. Both engines keep the start of an example longer than
`--max-seq-length` and cut the rest.

With `--mask-prompt` only the answer trains, so an example whose answer starts at or past
`--max-seq-length` trains on nothing. mlx-lm keeps such an example in its batches; TRL drops it
without saying so. tune-verdict leaves these examples out of a copy of the data in the run
folder (`data/train.jsonl`, `data/valid.jsonl`) and trains on the copy, so both engines get the
same examples. When anything is cut, the run prints one line, for example:

```
At --max-seq-length 128: 100 of 200 train examples cut (longest 433 tokens), 100 left out with no answer token left; 20 of 40 valid examples cut (longest 433 tokens), 20 left out with no answer token left.
```

A run or sweep where every training example, or every validation example, would keep no answer
token is refused before any work, with the shortest prompt in tokens. Without `--mask-prompt`
nothing is left out: the prompt tokens still train. The counts are in the run file's
`data_check`. TRL counts an example's tokens its own way (the prompt and completion apart, with
an end token), so at the limit its count can differ from mlx-lm's by a token or two.

Exit codes: 0 when the run was trained and scored, 1 when the blow-up alarm stopped it, 2 on an
error. Input is checked before any work: an eval file that breaks the rules below, a `--out`
that is not empty, a `--data` folder without `train.jsonl` and `valid.jsonl`, an engine that is
not installed or a knob value the engine cannot do is refused with the reason, and nothing is
written.

**The PyTorch engine.** It trains with TRL's `SFTTrainer` and gives the knobs the meaning they
have on MLX: LoRA or DoRA through PEFT on every linear layer of the last `--layers` decoder
blocks; for `full`, those blocks train and the embeddings and head do not; a constant learning
rate with no warm-up; `adam` is AdamW with no weight decay, `adamw` has weight decay 0.01. A
chat example whose last message is the assistant's is split into prompt and answer, so
`--mask-prompt` trains on the answer only. It trains on CUDA when PyTorch finds it, in bfloat16
when the card supports it, else on the Apple GPU (MPS), else on the CPU, in float32. The run
file's `engine` names the device and the library versions.

The run folder holds `run.json`, `adapter/` (the trained adapter, or the model for `full` on
PyTorch), `train.log` (the engine's own output), `events.jsonl` (one JSON object per loss
report: `train` events with `iteration`, `train_loss`, `learning_rate`, and from MLX
`tokens_per_second` and `peak_memory`; `val` events with
`iteration` and `val_loss`; a `stopped` event with `iteration` and `reason`), an
`events.out.tfevents.*` file for TensorBoard, `outputs.jsonl` (each item's id and the model's
output) and `job.json` (what the worker was given).

**The blow-up alarm.** A run is stopped as soon as a training or validation loss is not finite,
or rises above `--stop-above` times the validation loss measured before training. A stopped run
is not scored and gets no `run.json`; its folder keeps the logs. Two runs in the first study
of this tool, with learning rate 1e-3, started at validation loss 5.660 and reported training
losses of 16.628 and 12.395 at step 50; both then scored 0%. At the default of 2 the alarm
stops both at that report.

**TensorBoard.** Each trained run writes the scalars `loss/train`, `loss/val` and
`train/learning_rate` at each report, while it trains, and on MLX also
`train/tokens_per_second` and `train/peak_memory_gb`. `tensorboard --logdir DIR` on a sweep folder shows every run side by side.

## tune-verdict sweep

```
tune-verdict sweep --model M --data DIR --eval FILE --out DIR [--KNOB V1,V2...] [--json]
```

Scores the untuned model once, then trains and scores one run for every combination of the knob
values given, each in its own folder under `--out`, and ends with the verdict over the finished
runs against the base. Each knob of `tune-verdict run` from `--fine-tune-type` to `--seed`
takes a comma list, such as `--rank 4,8 --learning-rate 1e-4,3e-4` (four runs). The other
arguments are those of `tune-verdict run`, plus:

| Argument | Meaning |
|:--|:--|
| `--alpha A` | Significance level for the verdict, 0.0001 to 0.2. Default 0.05. |
| `--json` | Print one `tune-verdict-sweep/1` object; the progress lines go to standard error. |

A run is named after the knobs that vary, such as `r4-lr0.0001`. At most 64 combinations. A
value given twice, a value out of range or too many combinations is refused before any work, as
are the input errors of `tune-verdict run`. Runs run one after another. A run the alarm stops,
or one that fails, is listed and left out of the verdict; the sweep goes on.

Exit codes: those of `tune-verdict verdict` for the finished runs (0 when one run is supported,
1 when none is, or no run finished), 2 on an error before the runs.

`sweep.json` in `--out`:

| Field | Meaning |
|:--|:--|
| `format` | `tune-verdict-sweep/1`. |
| `base` | The base run's folder, `base`. |
| `runs` | One entry per combination, in order: `run`, `folder`, `status` (`done`, `stopped` or `failed`); `score`, `val_loss` and `seconds` when done; `iteration` and `reason` when stopped; `reason` when failed. |
| `verdict` | The `tune-verdict-verdict/1` object for the finished runs, or null when none finished. |

## tune-verdict serve

```
tune-verdict serve [--port N] DIR
```

Serves a read-only page for a sweep folder, or any folder of run folders made with
`tune-verdict run`, at `http://127.0.0.1:N/`. The page shows the verdict (the reason, the
recommended run, and each run's score with its 95% interval drawn against the base), the
validation or training loss of every run on a log scale, and a table of the runs with their
status and the knobs that differ. When the verdict has `settings`, a Settings section shows its
reason, one row per setting with a dot for each finished seed's score and a tick at the
setting's mean, a table of the settings against the best and the base (naming whether the seed
noise or the item noise limits each p), and its notes. While a sweep is training, the page asks again every two
seconds: a run without `run.json` shows as training with its losses so far, and the verdict
covers the runs finished so far, marked "so far". Once `sweep.json` exists the page shows the
sweep's own verdict and stops asking. Ctrl-C stops the server.

| Argument | Meaning |
|:--|:--|
| `DIR` | A sweep folder, or a folder whose subfolders are runs. |
| `--port N` | Port on 127.0.0.1, 0 to 65535. Default 8765; 0 picks a free port. |

Exit codes: 0 when stopped with Ctrl-C, 2 when `DIR` is not a folder, holds no runs, or the
port cannot be used.

The page gets everything from one address, `/api/state`, a `tune-verdict-board/1` object:

| Field | Meaning |
|:--|:--|
| `format` | `tune-verdict-board/1`. |
| `folder` | The folder's name. |
| `finished` | True once `sweep.json` exists. |
| `final` | True when `verdict` is the sweep's own; false when it covers the runs finished so far. |
| `verdict` | A `tune-verdict-verdict/1` object, or null before two runs (or one and the base) are done. |
| `verdict_error` | Why there is no verdict, when the run files do not fit together; else null. |
| `runs` | The base first, then the runs in the sweep's order (or the order they started): `folder`, `run`, `base`, `status` (`done`, `training`, `stopped` or `failed`), `knobs`, `train` and `val` (lists of `[iteration, loss]`, null where the loss was not finite); when done also `right`, `items`, `cost`, `val_loss` and `seconds`; when stopped `iteration` and `reason`. |

## tune-verdict mcp

```
tune-verdict mcp
```

An MCP server over standard input and output for a coding agent: judge run files, check a
model folder, list the engines, start, follow and stop sweeps, and start and follow an
export. It ends when its input ends. See [MCP server](mcp.md).

## tune-verdict check

```
tune-verdict check [--json] [--hub [--revision R]] [--batch-size N] [--max-seq-length N]
                   [--rank N] [--layers N] [--fine-tune-type T] [--grad-checkpoint] MODEL
```

Reads a local model folder without loading the weights and says what it holds and what would
stop a run. Exits 0 when it finds no problem, 1 when it finds one, 2 when `MODEL_DIR` is not a
folder.

- **Weights.** Every `*.safetensors` file, or with `model.safetensors.index.json` the shards
  it names. Only each file's header is read: its length, then the JSON list of tensors, each
  checked to lie inside the file. MLX-quantized weights (a `quantization` entry in
  `config.json`) are stored packed in `U32`; they count as the parameters they hold, by the
  model's bits or a module's own entry, and their scales and biases count as storage only.
  Weights packed by other methods (`quantization_config.quant_method`, such as GPTQ or AWQ) are
  not counted.
- **Architecture.** From `config.json`, or its `text_config` for a multimodal model.
- **Tokenizer.** The tokenizer files present, where the chat template is
  (`chat_template.jinja`, `chat_template.json` or `tokenizer_config.json`), and the largest id
  in `tokenizer.json`'s vocabulary, checked against `vocab_size`.
- **License.** `license`, `license_name` and `license_link` from the front matter of
  `README.md` (the model card), and any `LICENSE`, `LICENCE` or `COPYING` file.
- **A Hugging Face repo.** With `--hub`, MODEL is a repo id (ORG/NAME) and the check reads the
  repo instead of a folder, at the commit `--revision` (default `main`) resolves to; the answer
  names that commit. The file list (top-level files) and the card's license come from the
  repo's API record; `config.json`, `model.safetensors.index.json` and `tokenizer_config.json` are read
  whole, up to 64 MiB each; each safetensors header is read with
  HTTP range requests: the first 64 KiB, then the rest of a longer header, and never more than
  was asked for, even from a server that ignores the range. `tokenizer.json` is not fetched, so
  token ids are not checked. The token is `HF_TOKEN`, else the file huggingface_hub writes
  (`HF_TOKEN_PATH`, or `token` in `HF_HOME`, default `~/.cache/huggingface`); it is sent only to
  the Hub (`HF_ENDPOINT`, default `https://huggingface.co`), only over https or to this machine,
  and never with a redirect to the download servers. A repo that is not found, is private
  without access, or a rate limit exits 2 with the reason. Without `--hub` the check uses no
  network.
- **Memory to train.** The MLX engine's peak memory for a LoRA run with the knobs given (the
  run defaults for the rest), for a batch that fills `--max-seq-length`: mlx-lm cuts every
  sequence there, so no batch holds more than `--batch-size` x `--max-seq-length` tokens. The
  parts: the weights as stored; the trainable LoRA parameters (rank x the inputs plus outputs of
  every linear weight in the last `--layers` blocks, the layers mlx-lm adapts) at 16 bytes each
  for the value, its gradient and two Adam moments; the activations, per token 5.349 bytes per
  vocabulary entry plus 22.31 bytes per adapted layer per hidden-plus-intermediate width (with
  `--grad-checkpoint`, one layer's worth plus 20.30 bytes per layer per hidden); and 235 MB the
  MLX runtime holds. These constants were fitted on measured peaks of two models and tested on
  a third (see [Limitations](limitations-and-security.md#the-model-check)). The range is 0.615
  to 1.379 times the estimate. With shorter data a run uses less.
- **KV cache to generate.** Two values (a key and a value) of `kv_heads` x `head_dim` per token
  per layer, 2 bytes each (4 for float32), for 1,000 tokens and at the full context, every
  token in every layer. Layers with a sliding window (`sliding_window`, by `layer_types` when
  given, none when `use_sliding_window` is false) are counted in full too: while MLX reads a
  prompt it keeps every token of the chunk in them. MLX allocates the cache in steps of 256
  tokens.

With `--json` it prints one `tune-verdict-check/1` object:

| Field | Meaning |
|:--|:--|
| `format` | `tune-verdict-check/1`. |
| `model` | The folder or repo id as given. |
| `source` | Null for a folder. For a repo: `hub` (the id), `revision` (the commit read), `endpoint`, `gated` (false, `auto` or `manual`) and `hub_parameters` (the Hub's own count, or null when it gives none). |
| `ok` | False when a finding is a problem. |
| `architecture` | Null without `config.json`. Else `model_type`, `architectures`, `multimodal`, `layers`, `hidden_size`, `intermediate_size`, `heads`, `kv_heads`, `head_dim`, `vocab_size`, `context`, `tied_embeddings`, `dtype`, `experts`, `experts_per_token` and `sliding_window`; null when the config does not give one. |
| `weights` | `files` (the safetensors files read), `tensors`, `bytes`, `dtypes` (bytes per stored dtype), `parameters` (null when not counted), `bits_per_weight` (stored bits over parameters) and `quantization` (MLX's `bits`, `group_size` and `mode`, the `quant_method` of another, or null). |
| `tokenizer` | `files`, `chat_template` (the file it is in, or null), `largest_token_id` and `added_tokens` (how many). |
| `license` | `id`, `name`, `link` (null when the card has none) and `files`. |
| `memory` | `machine` (this machine's memory in bytes, or null), `training` and `kv_cache`. |
| `memory.training` | Null when not estimated (a note says why). Else `engine`, the knobs (`fine_tune_type`, `rank`, `layers`, `batch_size`, `max_seq_length`, `grad_checkpoint`), `tokens` (batch x length), and in bytes `weights`, `trainable` (a count), `training_state`, `fixed`, `per_token`, `activations`, `estimate`, `low` and `high`. |
| `memory.kv_cache` | Null without the sizes. Else `per_1000_tokens`, `context`, `full_context` (bytes), `sliding_layers`, `window` and `bytes_per_value`. |
| `findings` | Each with `level` (`problem`, `warning` or `note`, in that order), `code` and `message`. |

A problem stops a run; a warning limits one; a note is for you to know.

| Level | Code | When |
|:--|:--|:--|
| problem | `no-config`, `bad-config` | `config.json` is missing or is not a JSON object. |
| problem | `no-weights` | No safetensors weights. |
| problem | `pickle-weights` | The weights are only in pickle files (`.bin`, `.pt`, `.pth`, `.pkl`, `.pickle`, `.ckpt`). |
| problem | `bad-index`, `missing-shard`, `bad-header` | The index cannot be read, names a file that is not there, or a header is broken. |
| problem | `no-tokenizer` | No tokenizer file. |
| problem | `tokens-past-embeddings` | The vocabulary has ids past `vocab_size`. |
| problem | `gated-repo` | A gated repo the token has no access to; the message says how to get it. The other fields are null. |
| problem | `layers-past-model` | `--layers` is more than the model has; the MLX engine refuses it. |
| warning | `no-chat-template` | No chat template: chat data and items with messages cannot be used. |
| warning | `pickle-file` | A pickle file beside safetensors weights. |
| warning | `remote-code`, `python-files` | `auto_map` in `config.json` or `tokenizer_config.json`, or `.py` files. |
| warning | `bad-tokenizer`, `bad-tokenizer-config` | A tokenizer file cannot be read. |
| warning | `may-not-fit` | The memory estimate's upper end is above this machine's memory; the message names the knobs that bring it down. |
| note | `added-tokens-past-embeddings` | Added tokens past `vocab_size`, such as an image token in a text model. |
| note | `lm-head-stored` | The output layer is stored beside input embeddings of the same shape, so the count is higher than one for the model with the two tied. |
| note | `packed` | Weights packed by a method other than MLX's, not counted. |
| note | `gguf` | GGUF files, which tune-verdict does not train. |
| note | `no-license`, `license-other` | No license found, or the card's license is `other`. |
| note | `tokenizer-not-read` | With `--hub`, `tokenizer.json` is not fetched. |
| note | `memory-not-estimated` | Training memory is not estimated (not LoRA, a model with experts, or sizes missing), with the reason. |

## tune-verdict export

```
tune-verdict export RUN_OR_SWEEP --eval FILE --out DIR [--dequantize] [--json]
```

Fuses a run's LoRA or DoRA adapter into its base model and shows whether the result answers
like the run. Given a sweep folder, it exports the run the verdict recommends, and refuses when
the verdict recommends the untuned model or no run. `--eval` must be the eval file the run was
scored on: the same item ids, or it refuses before writing anything. `--out` must be new or
empty. Exits 0 when the export does not differ from the run beyond the noise, 1 when it does, 2
on refused input or a failed step.

- **Fuse.** MLX runs: `mlx_lm.fuse`, which re-quantizes a quantized base after adding the
  adapter; `--dequantize` writes the fused model unquantized instead (larger, no re-quantizing).
  PyTorch runs: PEFT's `merge_and_unload`, saved as safetensors in the base's own dtype with its
  tokenizer. The model goes to `DIR/model`, the fuse log to `DIR/fuse.log`.
- **Score.** The export is scored as the untuned model is, on the same items with the run's
  match rule and `--max-tokens`, in `DIR/score` (a run folder).
- **Compare.** Item by item with the run: identical answer text, the items each one gets right
  that the other does not, and the paired test the verdict uses (exact McNemar for pass/fail
  scores, a sign-flip permutation test otherwise) at 0.05.

`DIR/export.json` (and `--json`) is one `tune-verdict-export/1` object: `run`, `run_folder`,
`base_model`, `engine`, `model` (the exported folder), `dequantized`, `eval`, `items`,
`score_run`, `score_export`, `identical_answers` of `answers_compared`, `better_in_run`,
`better_in_export`, `test`, `p`, `alpha` and `differs`.

## tune-verdict compare

```
tune-verdict compare RUN_OR_SWEEP --eval FILE (--ollama|--openai) MODEL [--host H] [--json]
```

Scores a run's eval items through a model a server serves and compares the answers with the
run's: `--ollama MODEL` for Ollama, `--openai MODEL` for an OpenAI-compatible server such as LM
Studio or llama.cpp's `llama-server`. Give exactly one. Given a sweep folder, it compares
the run the verdict recommends, the untuned model's run included. `--eval` must be the eval file
the run was scored on. `--host` is the server's `host:port` or URL; every eval item is sent
there. For Ollama the default is `OLLAMA_HOST`, else `127.0.0.1:11434`; for an OpenAI-compatible
server it is `127.0.0.1:1234`, LM Studio's, and `/v1` is added unless the URL ends in it. Exits 0
when the served copy does not differ from the run beyond the noise, 1 when it does, 2 when the
input is refused, the server cannot be reached or does not have the model.

- **Send to Ollama.** Chat items go to `/api/chat`, through the chat template Ollama has for the
  model. Prompt items go to `/api/generate` raw, with no template, as the engines score them.
  Greedy: `temperature` 0, `repeat_penalty` 1 (Ollama's default is 1.1), `seed` 0, and
  `num_predict` the run's `--max-tokens`; these override the Modelfile's values for the same
  parameters.
- **Send to an OpenAI-compatible server.** `MODEL` must be listed at `/v1/models`. Chat items go
  to `/v1/chat/completions`, through the server's chat template for the model; prompt items to
  `/v1/completions`. Greedy: `temperature` 0, `seed` 0, `max_tokens` the run's `--max-tokens`,
  `frequency_penalty` and `presence_penalty` 0, and `repeat_penalty` 1 for the servers that read
  it. No API key is sent.
- **Score and compare.** With the run's match rule, then as `export` compares: identical answer
  text, the items each one gets right that the other does not, and the paired test at 0.05.

The `tune-verdict-compare/1` object (`--json`) has `run`, `run_folder`, `base_model`, `engine`,
`eval`, `match`, `max_tokens`, `served` (`runtime`, `host`, `version`, `model`, `digest`,
`format`, `quantization`, from Ollama's model list; from an OpenAI-compatible server, `model`,
and `format`, `quantization` and `lmstudio_key` when it is LM Studio), `items`, `score_run`, `score_served`,
`identical_answers` of `answers_compared`, `better_in_run`, `better_in_served`, `test`, `p`,
`alpha`, `differs`, and `changed`: each item whose answer or score differs, with `run_output`,
`served_output`, `run_score` and `served_score`. The text report lists the first five.

To make the model Ollama serves from an export, with llama.cpp (its converter needs torch and
the packages in its `requirements/requirements-convert_hf_to_gguf.txt`):

```sh
python llama.cpp/convert_hf_to_gguf.py export/model --outtype bf16 --outfile pick-bf16.gguf
llama-quantize pick-bf16.gguf pick-q4_k_m.gguf Q4_K_M    # optional
printf 'FROM ./pick-q4_k_m.gguf\n' > Modelfile && ollama create my-pick -f Modelfile
tune-verdict compare sweep --eval eval.jsonl --ollama my-pick
```

To serve an export from LM Studio: on a Mac, copy the MLX model folder into LM Studio's models
folder as `PUBLISHER/NAME`, which LM Studio runs with its MLX engine, or import a GGUF with
`lms import`. Then start its server; it loads a model on its first request:

```sh
cp -R export/model ~/.lmstudio/models/my-runs/my-pick
lms import pick-q4_k_m.gguf --copy --yes --user-repo my-runs/my-pick-gguf
lms server start
tune-verdict compare sweep --eval eval.jsonl --openai my-pick
```

`--openai` takes the id `/v1/models` lists (`curl 127.0.0.1:1234/v1/models`); for the GGUF above
LM Studio listed it by the file name's stem, without the quantization.

## tune-verdict plan

```
tune-verdict plan (--eval FILE | --items N) [--changed P1,P2...] [--runs K] [--gain G] [--json]
```

Before any training: how small a gain the eval set can show. It reads no model and trains
nothing. Two runs give the same answer on most items, and the verdict judges them on the items
that change, those one run gets right and the other wrong. For each share of changed items,
`plan` gives the smallest gain, in points, that the verdict's exact paired test finds with the
power asked; with `--gain`, the items that gain needs.

| Argument | Meaning |
|:--|:--|
| `--eval FILE` | The eval file; its items are counted after the [eval file](#the-eval-file) checks. |
| `--items N` | An item count, 1 to 100,000, for an eval set not written yet. Exactly one of `--eval` and `--items`. |
| `--changed P1,P2` | Percents of items that change between two runs, 0.1 to 100 (default `5,10,20`). |
| `--runs K` | Comparisons the verdict makes, 1 to 10,000 (default 1), such as a sweep's runs against the base. Alpha is split as Holm's strictest step, alpha / K. |
| `--alpha A` | Significance level, 0.0001 to 0.2 (default 0.05). |
| `--power P` | Chance of finding the gain, 0.5 to 0.99 (default 0.8). |
| `--gain G` | A gain in points, 0.1 to 100: each row also gives the items it needs. |
| `--json` | Print the `tune-verdict-plan/1` object. |

**How it is worked out.** Of N items, each changes with the probability given, and a changed
item goes to the better run often enough to make the gain. The verdict names the better run
when the two-sided exact binomial test on the changed items gives p at or below alpha, and the
better run has more of them. The power is that probability, summed exactly over the binomial
number of changed items and their split; no simulation. The smallest gain is found to 0.1
point. The items a gain needs come from a bisection on the item count: exact power wobbles a
little from one count to the next, so a few more items than that are a margin. When even a gain
as large as the share changed is not found that often, the row says `none`.

**What share changes.** For runs you already have, a verdict's `only_first` plus `only_second`
over its `items` is the share. In one 7-seed sweep of Gemma 3 270M on 400 items, runs with rank
4 and rank 16 at the same learning rate and seed changed 4.8 to 11% of the items, and 2 of the 7
pairs differed beyond the noise. On random 100-item subsets of those items, the same two
differences were found 25% of the time; on 200 items, 59%; on 300, 76%.

This is the item noise of one pair of runs. A sweep's settings are also judged over their seeds,
which adds the seed noise: the last line gives the fewest seeds a setting needs to be told apart
from another setting and to beat the base. Exit codes: 0, or 2 on an error.

The JSON: `format`, `eval` (the path, or null), `items`, `alpha`, `runs`,
`alpha_per_comparison`, `power`, `gain_points` (or null), `fewest_one_way`, `fewest_seeds`, and
`rows`, one per share: `changed_percent`, `changed_items`, `smallest_gain_points` (null for
none) and, with `--gain`, `items_needed` (null when the gain is larger than the share changed,
or more than 100,000 items are needed).

## tune-verdict template

```
tune-verdict template GGUF --against TEMPLATE --eval FILE [--json]
```

A GGUF carries its own chat template, and it is not always the one of the model it was made from.
This command serves the GGUF with llama.cpp's `llama-server`, once with the template in the file
and once with another, and compares the prompts the server builds for your eval items. When they
match and no item has `tools` it stops there. Otherwise it shows where they differ, scores the
items with both, and compares them item by item.

| Argument | Meaning |
|:--|:--|
| `GGUF` | A local GGUF file. |
| `--against TEMPLATE` | A chat template file, or a model folder: its `chat_template.jinja` (with `additional_chat_templates`), `chat_template.json` or `tokenizer_config.json`, in that order. Of several named templates, `tool_use` when the items have `tools`, else `default`; a file that mixes both kinds of item is then refused. |
| `--eval FILE` | The eval file. Every item needs `messages`; items may have `tools`. |
| `--match` | `exact`, `contains` or `json`, as for `run`. Default `exact`. Items with a `call` do not use it. |
| `--max-tokens` | Tokens for one answer, any reasoning included. Default 2048. |
| `--ctx-size` | The server's context, prompt and answer together. Default 8192. |
| `--llama-server PATH` | The `llama-server` program. Default: the one on `PATH`. |
| `--json` | Print one `tune-verdict-template/1` object instead of text. |

Exits 0 when the scores do not differ beyond the noise or nothing had to be scored, 1 when the
scores differ, 2 on an error. A GGUF with no chat template is an error: `llama-server` would use a
built-in one without saying so. Progress goes to standard error.

- **The prompts are the server's own.** Two templates can differ in text and still give the same
  prompt. The Qwen3.5-4B template in one GGUF has thinking off by default and the original has it
  on, but `llama-server` sets thinking itself, and both gave the same prompt.
- **Items with tools are always scored**, unless the two templates are the same text.
  `llama-server` also uses the template to read a tool call out of the reply, so two templates
  that build the same prompt can still give different calls.
- **One server at a time.** It listens on a free port of 127.0.0.1 with one slot, and is stopped
  when the command ends. The model is loaded twice, or three times when the prompts differ.
  `LLAMA_ARG_*` variables are not passed on, so every other setting is the server's default.
- **Greedy**, with the settings `compare` uses. An item without tools whose prompt is the same
  with both templates is asked once.
- **Refused conversations.** A template can refuse a conversation, such as one with a system
  message. That item counts as wrong for that template. An item both refuse has no prompt to
  compare, and the report says how many there are.
- **Items that cannot be answered.** An item whose prompt fills the context is refused before
  any is scored. When the server gives an error in place of an answer, such as a tool call it
  could not read, the item counts as wrong and the report says how many there were.

The object has `gguf`, `against`, `eval`, `match`, `max_tokens`, `ctx_size`, `items`,
`same_template` (the text is the same, so nothing was run), `prompts_differ`, `refused_embedded`, `refused_other`, `first_difference` (null, or `id`,
`embedded_prompt`, `other_prompt`, `embedded_refusal`, `other_refusal` and the differing
`lines`), `scored` and `differs`. When the items were scored it also has `score_embedded`,
`score_other`, `better_in_embedded`, `better_in_other`, `identical_answers` of
`answers_compared`, `test`, `p`, `alpha`, `cut_embedded` and `cut_other` (answers cut
off by `max_tokens` or a full context), `failed_embedded` and `failed_other` (errors in place of an answer), and `changed`: each item whose reply differs, with `embedded_reply`,
`other_reply`, `embedded_score` and `other_score`.

Qwen's own Q4_K_M GGUF of Qwen2.5-1.5B-Instruct shows the model a tool call with doubled braces.
On 154 tool requests it made the right call on 134, and on 142 with the original model's
template (p = 0.008). All 8 were requests to one of the four tools.

## tune-verdict changes

```
tune-verdict changes [--metric NAME] [--lower-is-better] [--alpha A] [--json] ORIGINAL CHANGE...
```

Says which changes to a prompt, a model or an app beat the original. Give one folder per version,
the original first; every `.json` file in a folder is one repeat of that version on the same
items. The folder's name is the version's name. Run every version at least 3 times.

| Argument | Meaning |
|:--|:--|
| `ORIGINAL` | The original's folder. |
| `CHANGE` | A change's folder; one or more. |
| `--metric NAME` | The DeepEval metric to judge. Needed when the files hold several. |
| `--lower-is-better` | Lower scores are better, such as a cost or an error rate. Without it higher is better. |
| `--alpha A` | Significance level for the comparisons together, 0.0001 to 0.2. Default 0.05. |
| `--json` | Print one `tune-verdict-changes/1` object instead of text. |

Exit codes: 0 when at least one change is better, 1 when none is, 2 on an error.

**From DeepEval.** Give each version its own results folder and evaluate it several times:

```python
for repeat in range(6):
    evaluate(test_cases(prompt), metrics=[metric],
             display_config=DisplayConfig(results_folder="results/short"))
```

Then `tune-verdict changes results/original results/short`. Generate new answers for every repeat,
or the repeats show only the judge's noise. Test cases are matched by their `input`, which must be
different for each. A test case without a score for the metric, and conversational test cases, are
refused, and so is a metric whose own pass marks say the other direction is better. Read with the files DeepEval 4.3.7 saves. A folder can hold
`tune-verdict-run/1` files instead ([The run file](#the-run-file)).

**The test.** Each item's scores are averaged over a version's repeats and compared with the
original's. The noise of the gap is the noise between items, plus whatever the runs of one version
move together beyond what items varying on their own explain. `p` is Student's t on that noise with
Satterthwaite's degrees of freedom, or the paired test `verdict` uses (exact McNemar for pass/fail,
else a permutation test) when that gives the larger p, as it does with very few items. With one
repeat of a version only the paired test runs. Holm's correction covers the changes together.

| Field | Meaning |
|:--|:--|
| `format` | `tune-verdict-changes/1`. |
| `items`, `metric`, `alpha`, `lower_is_better` | Items compared, the DeepEval metric or null, the significance level, the direction asked for. |
| `original` | `name`, `repeats`, `score` (mean) and `spread` (lowest and highest run). |
| `changes` | One entry per change: those fields, `difference` (its score less the original's), `p`, `shift` (the share of the noise from whole runs moving together, 0 to 1; null with one repeat) and `result`: `better`, `worse` or `can't tell`. |
| `better` | The names of the changes that are better. Matches exit code 0 when not empty. |
| `notes` | The correction applied, and what too few repeats leave open. |

## The eval file

One JSON object per line:

```json
{"id": "date-01", "messages": [{"role": "user", "content": "Write this date as YYYY-MM-DD. ..."}], "answer": "2014-03-16"}
```

| Field | Meaning |
|:--|:--|
| `id` | Unique, 1 to 200 printable characters. |
| `messages` or `prompt` | Exactly one. `messages` is put through the model's chat template; `prompt` is given as it is. |
| `answer` | The expected answer, non-empty. With `--match json`, JSON text. |
| `tools` | Only for `template`: the tools the model is offered, in the OpenAI format. |
| `call` | Only for `template`, in place of `answer`: the one tool call expected, `{"name", "arguments"}`. |

At most 100,000 items and 64 MiB.

### Tool calls

```json
{"id": "timer-01", "messages": [{"role": "user", "content": "Start a timer for 5 minutes."}], "tools": [{"type": "function", "function": {"name": "set_timer", "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}}}}}], "call": {"name": "set_timer", "arguments": {"minutes": 5}}}
```

The item is right when the model makes exactly one call, to that tool, with equal arguments: the
same ones, none missing and none extra, compared as JSON values (see below). `run`, `sweep`,
`export` and `compare` refuse a file with such items, because they cannot give a model tools;
`plan` counts them.

### JSON answers

With `--match json`, each `answer` is JSON text, such as `"{\"year\": 2014, \"month\": 3}"`; an
answer that is not JSON is refused before any training, with its item id. The model's output is
read as JSON in this order: the first fenced code block (```` ``` ````) if there is one, else
the whole output, else the first object or array in it. The item is right when the two values
are equal:

- objects have the same keys with equal values, in any order;
- arrays have equal values in the same order;
- numbers are equal by value (`2014` and `2014.0`), and a number never equals a string
  (`2014` and `"2014"`);
- `true`, `false` and `null` equal only themselves, not `1`, `0` or `""`.

A scalar answer (a number, a string or `true`) must be the whole output or the whole code
block: `The answer is 42` does not match `42`, and `Paris` does not match `"Paris"`, because
`Paris` without quotes is not JSON. Spacing, key order and the code fence do not count, so the
verdict judges the values. On 400 number items asked as `{"value": N}`, untuned Gemma 3 270M put
every answer in a `json` code fence: `exact` scored 0 of 400, `json` 26 of 400.

## The run file

```json
{
 "format": "tune-verdict-run/1",
 "run": "r4-lr1e-5",
 "knobs": {"rank": 4, "learning_rate": 1e-05},
 "cost": 844000,
 "scores": {"item-001": 1, "item-002": 1, "item-003": 0}
}
```

| Field | Meaning |
|:--|:--|
| `format` | Always `tune-verdict-run/1`. |
| `run` | The run's name, 1 to 200 printable characters, unique among the files. |
| `scores` | Item id to score. Every run must score the same items. Scores of only 0 and 1 are pass/fail; any other number makes every run continuous. |
| `cost` | Optional. Any number of 0 or more where lower is cheaper, such as trainable parameters or seconds. Used to pick among tied runs. |
| `knobs` | Optional. The settings of the run, copied to the output. |
| others | `tune-verdict run` also writes `model`, `engine` (name, device and library versions), `match`, `seconds`, `train_loss` and `val_loss`, and, for a trained run, `data_check`: `max_seq_length`, `mask_prompt`, `format`, and for `train` and `valid` the `examples`, `cut`, `answer_partly_cut`, `answer_cut`, `dropped` and `longest` (tokens). The verdict ignores them. |

A file may be at most 64 MiB and hold at most 1,000,000 items.

## The JSON output

| Field | Meaning |
|:--|:--|
| `format` | `tune-verdict-verdict/1`. |
| `items` | Number of items compared. |
| `scores` | `pass/fail` or `continuous`. |
| `alpha` | The significance level used. |
| `runs` | One entry per run: `run`, `score` (mean), `interval` (95%), `cost`, `knobs`, `status` (`best`, `tied` or `worse`), `vs_best` (all but the best run) and `vs_base` (with `--base`). |
| `base` | The base run's `run`, `score`, `interval`, `cost` and `knobs`, or null. |
| `best` | The run with the highest score; ties go to the cheaper, then to the name first in order. |
| `tied` | The best run and every run it does not beat beyond the noise. |
| `winner` | The best run if no other run is tied with it, else null. It compares the runs with each other only: a winner can still fail to beat the base. |
| `recommended` | What to keep. The winner, else the cheapest tied run when every tied run has a cost, else the best run; with `--base`, the base's name instead when that run does not beat the base. |
| `supported` | True when there is a winner and, with `--base`, it beats the base. Matches exit code 0. |
| `reason` | The verdict in one or two sentences. |
| `notes` | For pass/fail scores: how many one-way items a test needs, and how wide an interval the number of items allows. |
| `settings` | The runs grouped into settings and judged over their seeds (below), or null when a run has no `seed` knob or no two runs share a setting. |

A comparison (`vs_best`, `vs_base`) has `p`. For pass/fail scores it also has `only_first` and
`only_second`: the items only the first run (the best run, or the run against the base) gets
right, and the items only the second gets right. For continuous scores it has
`mean_difference`. `vs_base` also has `result`: `better`, `same` or `worse`, after Holm's
correction across the runs.

**Settings.** When every run's `knobs` has a `seed` and two or more runs share all their other
knobs, `settings` judges each setting over its seeds. It has `knobs` (the knobs that differ
between settings), `rows`, `best`, `tied`, `winner`, `supported` (there is a winner and, with
`--base`, it beats the base over its seeds), `reason` and `notes`. Each row has `setting` (a
name from the knobs that differ, such as `learning_rate=0.0003 rank=4`, or `every run` when
there is one setting), `knobs`, `runs` and `seeds` (its finished runs), `stopped` (its runs the
blow-up alarm stopped, each `run` and `seed`), `score` (the mean of its runs' scores),
`spread` (their lowest and highest), `cost` (the mean over its finished runs, or null),
`status`, `vs_best` and, with `--base`, `vs_base`.

A sweep, and the board when it judges the runs so far, pass the runs the alarm stopped to the
verdict. With pass/fail scores each counts in its setting as a run that got every item wrong:
it left no model to use. In the score, the spread and both tests, a setting with 3 finished
seeds and 4 stopped ones has 7 seeds, 4 of them at 0. With other scores a stopped run is not
counted. A stopped run lands in the setting of its finished seeds because both are recorded
with the same knobs: those of the run file, worked out from `job.json` for a stopped run.
`tune-verdict verdict` and the MCP `verdict` tool read run files only, so they see no stopped
runs.

A setting is worse than the best only when the gap is beyond both the seed noise and the item
noise. In `vs_best`, `p_seeds` is the share of the ways to split the two settings' runs between
them that give a gap in mean score at least as large as the one seen (every split when there
are at most 100,000, else 10,000 drawn with a fixed seed), and `p_items` is the paired test on
the two settings' averages over their seeds, item by item. `p` is the larger of the two, and
Holm's correction runs over `p` across the settings. In `vs_base`, `p_seeds` is an exact sign
test: how many of the setting's runs score above the base and how many below. The text names
the larger p's source, `seeds` or `items`.

These tests make no assumption about how a setting's runs spread, so they need seeds: two
settings can be told apart only with at least 4 seeds in each, and a setting can beat the base
only with at least 6, at alpha 0.05 before Holm's correction. With several settings Holm's
correction asks for more: with 4 settings against the base, 8 seeds. When every setting has
fewer seeds than the verdict's own comparisons need, the `reason` says how many they need. `settings` is added to the verdict and changes nothing else in it: the exit
code, `recommended` and `supported` at the top are the runs'.
