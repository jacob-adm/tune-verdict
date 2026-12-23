# MCP server

`tune-verdict mcp` lets a coding agent judge run files, start, follow and stop sweeps, and
export a sweep's pick. It speaks MCP over standard input and output and needs nothing beyond tune-verdict; the tools that
train need an engine, as the commands do.

## Set it up

For Claude Code:

```sh
claude mcp add tune-verdict -- tune-verdict mcp
```

Any other client: register the command `tune-verdict mcp`, with no arguments, as a stdio server.
Use the Python where tune-verdict and the engine are installed, for example
`/path/to/venv/bin/tune-verdict mcp`.

## Protocol

The server answers both protocol eras:

- **2026-07-28.** Every request carries `io.modelcontextprotocol/protocolVersion` and
  `io.modelcontextprotocol/clientCapabilities` in `_meta`. `server/discover` returns the
  supported version, the `tools` capability, the instructions and the server's name and
  version. Every result has `resultType: "complete"`; `server/discover` and `tools/list` also
  have `ttlMs` (one hour) and `cacheScope: "public"`, because the tool list never changes.
- **2025-11-25 and 2025-06-18.** A client that opens with `initialize` gets the revision it asked
  for, or 2025-11-25 when it asked for another, and that revision's format for the rest of the
  process. `ping` is answered.

| Answer | When |
|:--|:--|
| `-32022` with `data.supported` and `data.requested` | `_meta` names a version other than 2026-07-28. |
| `-32602` | A request names no version before any `initialize`, `_meta` lacks the client capabilities, the tool is unknown, or `tools/list` gets a cursor. |
| `-32601` | Any other method, and `ping` in the 2026-07-28 era. |
| `-32600`, `-32700` | A message that is not a JSON-RPC 2.0 object, or not JSON. |
| `isError: true` | The tool ran but refused its arguments or its input; the text says why. |

Notifications get no answer. The server ends when its input ends.

## Tools

Each result is in `structuredContent` and, as JSON text, in `content`.

### verdict

Compares run files item by item. Read-only.

| Argument | Meaning |
|:--|:--|
| `runs` | Run files (`tune-verdict-run/1`); two or more, or one with `base`. |
| `base` | Optional. The untuned model's run file. |
| `alpha` | Optional. Significance level, 0.0001 to 0.2. Default 0.05. |

Returns the `tune-verdict-verdict/1` object that `tune-verdict verdict --json` prints (see
[Commands](commands.md#the-json-output)). A file that breaks the rules gives `isError` with the
file and the reason.

### engines

No arguments. Read-only. Returns `engines`, one entry per engine with `name`, `installed`,
`versions` (each library's version, or null when it is not installed), `install` (the install
line) and `refuses` (knob values the engine cannot do), and `auto`: the engine `auto` picks, or
null when none is installed.

### check_model

Reads a local model folder, or a Hugging Face repo, as `tune-verdict check` does. Read-only.

| Argument | Meaning |
|:--|:--|
| `model` | Path of the local model folder. |
| `fine_tune_type`, `rank`, `layers`, `batch_size`, `max_seq_length` | Optional. The run knobs for the memory estimate, as `tune-verdict check` takes them; the run defaults for any not given. |
| `grad_checkpoint` | Optional. Estimate memory with grad checkpointing. |
| `hub` | Optional. true: `model` is a Hugging Face repo id, read over the network as `--hub` does. |
| `revision` | Optional, with `hub`. Branch, tag or commit; default `main`. |

Returns the `tune-verdict-check/1` object that `tune-verdict check --json` prints (see
[Commands](commands.md#tune-verdict-check)). `ok` is false when a finding is a problem. A path
that is not a folder, a repo that cannot be read, or `revision` without `hub` gives `isError`.

### plan

Plans the eval set size before any training, as `tune-verdict plan` does. Read-only; reads no
model.

| Argument | Meaning |
|:--|:--|
| `eval` | The eval file; its items are counted after the eval file's checks. Give `eval` or `items`. |
| `items` | An item count, 1 to 100,000, for an eval set not written yet. |
| `changed` | Optional. A list of percents of items that change between two runs, 0.1 to 100; default `[5, 10, 20]`. |
| `runs` | Optional. Comparisons the verdict makes, 1 to 10,000; default 1. |
| `alpha` | Optional. Significance level, 0.0001 to 0.2; default 0.05. |
| `power` | Optional. Chance of finding the gain, 0.5 to 0.99; default 0.8. |
| `gain` | Optional. A gain in points, 0.1 to 100: each row also gives the items it needs. |

Returns the `tune-verdict-plan/1` object that `tune-verdict plan --json` prints (see
[Commands](commands.md#tune-verdict-plan)). Both or neither of `eval` and `items`, an eval file
that breaks the rules, or a value out of range gives `isError`.

### start_sweep

Checks a sweep exactly as `tune-verdict sweep` does, starts it in the background and returns at
once. Input it refuses gives `isError` with the reason, and nothing is started or written.

| Argument | Meaning |
|:--|:--|
| `model`, `data`, `eval`, `out` | As for `tune-verdict sweep`. `out` must be new or empty. |
| `engine` | `auto` (default), `mlx` or `torch`. |
| `fine_tune_type`, `rank`, `lora_alpha`, `dropout`, `learning_rate`, `iters`, `batch_size`, `layers`, `max_seq_length`, `optimizer`, `lr_schedule`, `warmup`, `grad_accumulation`, `seed` | A list of values to try; one value for a fixed setting. Defaults and ranges as for `tune-verdict run`. |
| `mask_prompt`, `grad_checkpoint` | true or false. |
| `steps_per_eval`, `steps_per_report`, `stop_above`, `match`, `max_tokens`, `alpha` | One value each, as for `tune-verdict sweep`. |

Returns `out` (the folder, as an absolute path), `engine`, `runs` (`base`, then the planned
runs by name), `pid` and `log`, a file that holds the sweep's progress lines and any error.

The sweep is a `tune-verdict sweep` process in its own session. It keeps running if the client
or the server ends, and its folder is the same as one made in a terminal.

### sweep_status

| Argument | Meaning |
|:--|:--|
| `out` | A sweep folder. |
| `losses` | Optional. true for every loss report; default the last of each kind. |

Returns the folder's `tune-verdict-board/1` object (see [Commands](commands.md#tune-verdict-serve)):
each run's status, score and knobs, and the verdict so far or, once `sweep.json` exists, the
sweep's own. Without `losses`, each run has `last_train` and `last_val`, the last
`[iteration, loss]` of each kind or null, in place of the `train` and `val` lists. Read-only.

`process` is null for a folder this server did not start. For one it started it has `pid`,
`running`, `exit_code` (the sweep's: 0 or 1 by the verdict, 2 for input refused, negative when
ended by a signal), `stopped` (true after `stop_sweep`), `log`, and, when the sweep ended in an
error, `log_tail`: the log's last 20 lines. A sweep that has just started and is still scoring
the base has no runs yet.

### stop_sweep

| Argument | Meaning |
|:--|:--|
| `out` | The folder given to `start_sweep`. |

Stops a sweep or an export this server started: it ends the process and its training or
scoring process, and kills them if they have not ended after 10 seconds. The folder and the runs
finished so far are kept; the run that was training keeps its logs and gets no `run.json`. A
stopped export keeps what it wrote and has no `export.json`. Returns `out` and `process`. On one
that has already ended it changes nothing. Any other folder gives `isError`.

### start_export

| Argument | Meaning |
|:--|:--|
| `folder` | A sweep folder (its verdict's recommended run is exported) or a run folder. |
| `eval` | The eval file the run was scored on. |
| `out` | A new or empty folder. |
| `dequantize` | Optional. MLX: write the fused model unquantized. |

Runs the checks of `tune-verdict export` (see [Commands](commands.md#tune-verdict-export)): a
sweep whose verdict recommends the untuned model or no run, a run that is not LoRA or DoRA, an
eval file with other item ids, an `out` that is not empty and an engine that is not installed
give `isError`, and nothing is started or written. Otherwise it starts `tune-verdict export` in
the background in its own session and returns at once with `out`, `run`, `run_folder`, `engine`,
`pid` and `log`. Fusing and scoring take seconds to minutes.

### export_status

| Argument | Meaning |
|:--|:--|
| `out` | The folder given to `start_export`, or any folder with an `export.json`. |

Returns `out`, `stage`, `result` and `process`. Read-only.

| `stage` | Meaning |
|:--|:--|
| `fusing` | Running; the fused model is not written yet. |
| `scoring` | Running; the fused model is written and is being scored. |
| `done` | `export.json` exists; `result` is its `tune-verdict-export/1` object. |
| `failed` | The process ended without `export.json`; `process.log_tail` has the log's last 20 lines. |
| `stopped` | Ended by `stop_sweep`. |

`result` is null until `done`. Its `differs` is true when the export differs from the run beyond
the noise: it is not the model the verdict judged. `process` is as in `sweep_status`, with
`exit_code` 0 (no difference beyond the noise), 1 (differs) or 2 (a failed step), and null for a
folder this server did not start. A sweep folder this server started gives `isError`, and
`sweep_status` refuses an export the same way.
