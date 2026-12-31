# Limitations and security

## What the verdict can and cannot say

- It judges only the items it is given. A set that does not look like the real task gives a
  verdict about a different task.
- A tie means the eval set cannot tell the runs apart. It does not show that they are equally
  good; more items may separate them.
- Items are treated as independent. If several items come from one source (one document, one
  long conversation), the noise is larger than the intervals show.
- Each run is scored once. Scores that change from one generation to the next (sampling at a
  temperature above zero) add noise the verdict does not see. Score with greedy decoding, or
  score each item several times and give the mean.
- The paired permutation test for continuous scores uses 10,000 rounds with a fixed seed, so its
  p-values have a floor of about 0.0001 and are exact only to that resolution. The item test
  for settings is the same test with the same floor.
- `settings` needs seeds. With fewer than 4 seeds in each of two settings they cannot be told
  apart beyond the seed noise, and with fewer than 6 a setting cannot beat the base (alpha
  0.05). Holm's correction across several settings asks for more. In a sweep of 4 settings with
  7 seeds each, every seed of two settings beat the base by at least 76 points, and neither
  setting could be called better than the base: with 4 settings that takes 8 seeds. The
  `reason` says how many seeds the verdict's comparisons need. The tests assume nothing about
  how a setting's runs spread, which is why they need this many. In the study above one seed of
  a setting scored 0% and the other 68%: a test that assumes the runs' scores spread normally
  would mislead there.
- A run the blow-up alarm stopped is not in the run verdict: it left no model. In `settings`
  it counts as a run that got every item wrong (pass/fail scores), so a setting where seeds blow
  up is not judged on its lucky seeds alone. That assumes a stopped run would have been no use.
  The evidence is thin: in the first study of this tool, before the alarm existed, the two runs
  whose loss rose past that point went on to the end and both scored 0%. With other scores
  stopped runs are not counted, and a setting is judged on the seeds that finished.
  `tune-verdict verdict` on run files sees no stopped runs at all; run it on a sweep's runs and
  the settings can differ from `sweep.json`'s.
- A setting is called worse only when both the seed test and the item test say so. That is
  conservative: a gap has to stand out from each noise on its own.
- Runs share a setting only when every other knob is equal, value for value. A knob that
  follows from another, such as `lora_alpha` from the rank, shows as one more knob that
  differs.

- `changes` assumes that a version's runs vary around their mean without rare extremes, which
  `settings` does not. Judge training runs that can blow up with `settings`. With 2 repeats it can
  miss a strong shift of whole runs, and with 3 repeats against 12 or 20 false claims reached 6 to
  8% instead of 5% in simulations with such a shift; the notes say so. It treats the repeats of a version as
  independent: copies of one file are not repeats.

## The MLX engine

- A run repeats exactly with the same knobs, seed, machine and library versions: two runs gave
  the same losses and the same outputs. `--seed` sets both the adapter's starting weights and
  the order of the training batches.
- The seed matters more than it looks. Rank 4, learning rate 3e-4 and 30 iterations on the date
  task scored 21 of 24 with seed 0 and 24 of 24 with seed 1. In the second study of this tool,
  a sweep on a number task, the seed alone moved rank 4 runs apart beyond the noise in all
  three settings tried, by as much as changing the knobs did: 81.0% against 94.5% at learning
  rate 1e-4, and 0% against 68% at 1e-3. The run verdict covers the noise from which items are
  in the eval set, not the noise from the seed: it judges trained models, not knob settings.
  Sweep several seeds, and `settings` in the verdict judges each setting over them.
- Eval items with `messages` are put through the model's chat template; items with `prompt` are
  given to the model as they are. Answers are generated greedily, up to `--max-tokens`.
- Models that think aloud before answering (a reasoning section first) need `--match contains`
  and a `--max-tokens` large enough for the reasoning.
- A Hugging Face repo id as `--model` is downloaded by mlx-lm on first use. Models that need
  their own code are not loaded.

## The PyTorch engine

- Tested on Linux and Windows on the CPU only, with SmolLM2-135M-Instruct. The CUDA and Apple GPU (MPS)
  paths are written but have not been run.
- On the CPU a run repeats exactly with the same knobs, seed and library versions: two runs gave
  the same losses and the same outputs. On a GPU some operations are not deterministic.
- The two engines do not give the same numbers for the same knobs: the libraries, model formats
  and number types differ. Compare runs from one engine with a base scored by the same engine;
  the verdict does not check this.
- No QLoRA (training on a 4-bit model through bitsandbytes), and `--optimizer muon` is refused.
- Answers are generated one item at a time, greedily, which is slow on a CPU.
- A Hugging Face repo id as `--model` is downloaded by Transformers on first use. Models that
  need their own code are not loaded, and weights load from safetensors files only: a model
  whose weights are only in a pickle file (`pytorch_model.bin`) is refused.

## The model check

- With `--hub`, `tokenizer.json` is not fetched, so token ids are not checked against the
  embedding rows, and only the repo's top-level files are listed. Files in subfolders are not
  read in a folder either.
- The memory estimate is for MLX LoRA training on models without experts. It is not made for
  DoRA, full fine-tuning or the PyTorch engine, and says so.
- Its constants were fitted by least squares on 20 measured peaks of Gemma 3 270M (8-bit) and
  SmolLM2-135M (bf16), then tested on Qwen3-4B (4-bit), which the fit never saw: all 7 of its
  measured peaks fell inside the range, at 0.73 to 0.99 times the estimate. That is three
  models, one Mac (Apple M4 Pro), mlx 0.32.5 and mlx-lm 0.32.2; other models, machines or
  versions can fall outside it. The range is wide, a factor of 2.2 from low to high.
- It is for a batch that fills `--max-seq-length`. The check does not read the data, so with
  shorter examples a run uses less, often much less: Gemma 3 270M on short date-format data at
  batch 4 peaked at 1.16 GB, where a full batch of the default 2,048 tokens is estimated at 12 to
  28 GB.
- The KV cache figure counts the keys and values only, not the weights or the activations of
  generation. It counts every token in every layer, an upper bound for models with sliding
  windows, which hold less once a long prompt has been read.
- MLX-quantized weights are counted; weights packed by other methods (GPTQ, AWQ, bitsandbytes)
  are not, and GGUF files are not read.
- The license is what the model card's front matter or a license file says. The check reads
  only the top-level `license`, `license_name` and `license_link` keys, and does not judge the
  terms.
- Pickle files are found by their extension; their contents are not read. Model code is found
  by `auto_map` and `.py` files; other ways a model can bring code are not looked for.
- A clean check does not promise a run will work: an engine can still refuse the model type,
  or run out of memory.

## Export

- LoRA and DoRA runs only; a full fine-tuning run is refused.
- The comparison says whether the export differs from the run beyond the noise on your eval
  items. Like the verdict, "no difference beyond the noise" is not proof the two are the same;
  `identical_answers` says how many answers match word for word.
- Measured once, on the 7-seed sweep of Gemma 3 270M (8-bit) on number-to-digits items: the
  plain MLX fuse lost 8 of 400 items and gained none (p = 0.008); `--dequantize` scored the same
  as the run, with 392 of 400 answers identical. Other models and bit widths were not measured.
- The PyTorch merge keeps the base's dtype; a run trained in float32 on the CPU and merged into
  a bf16 base is rounded. The comparison shows whether that changed answers.
- The export is not put into LM Studio or Ollama for you; `compare` checks a copy you made.

## Compare with a served copy

- Every eval item goes to the server's host. The default is this machine; `--host` or
  `OLLAMA_HOST` can send them elsewhere, over plain http unless the URL says https.
- Ollama's chat template for a GGUF can differ from the model's own. For SmolLM2-135M, Ollama
  0.35.1 chose a ChatML template without the default system message the model's template adds.
  With that template and the GGUF runtime, 10 of 400 answers changed at bf16 (3 lost, 2 gained,
  p = 1); which of the two changed them was not measured. `compare` measures the copy as Ollama
  serves it, template included.
- `--openai` sends no API key, so a server that requires one refuses (exit 2). `repeat_penalty`
  is not part of the OpenAI API; a server that ignores it uses its own default, which can change
  greedy answers.
- In LM Studio, `lms load` run with no terminal did not return within 5 minutes; `compare` does
  not need it, because LM Studio loads a model on its first request.
- Measured once each, on a SmolLM2-135M MLX run of 200 steps on number-to-digits items (93.5%):
  LM Studio's MLX engine on the export scored 93.25% with 398 of 400 answers identical (1 lost,
  0 gained); the Q4_K_M GGUF scored 92.25% (392 identical, 5 lost, 0 gained, p = 0.06) in LM
  Studio and the same in `llama-server`. The bf16 GGUF in
  Ollama scored 93.25%, the Q4_K_M GGUF 92.0% (7 lost, 1 gained, p = 0.07, not
  beyond the noise at 0.05) and the Q2_K GGUF 83.8% (47 lost, 8 gained, p = 8e-8, exit 1). Other
  models and quantizations were not measured.
- llama.cpp 1.2.0's converter refused the Gemma 3 270M MLX export: its tokenizer has
  `<image_soft_token>` at id 262144, past the 262144 embedding rows, and the folder has no
  `tokenizer.model`. `tune-verdict check` names such tokens as `added-tokens-past-embeddings`.
  Ollama 0.35.1's own safetensors import accepted that folder only with `--force`, and then its
  runner refused the architecture (`Gemma3ForCausalLM`).

## The template command

- It speaks only for llama.cpp's `llama-server` with its default settings. Ollama, LM Studio and
  other servers can build other prompts from the same GGUF. Tested with llama.cpp 1.2.0 on an M4
  Pro, on two models.
- It compares the prompts of the items it is given. Templates that differ only for longer
  conversations, tool results or a system message look the same unless an item has one.
- An item without tools whose prompt is the same with both templates is taken to have the same
  answer. `llama-server` also uses the template to separate a model's reasoning from its answer,
  and a difference there is not seen for such an item.
- On Windows, a `template` command that is ended from the Task Manager leaves `llama-server`
  running. Ctrl-C and Ctrl-Break stop both.
- A template is a program that comes with the model. `llama-server` runs it, as it does whenever
  it serves that file; tune-verdict does not. Prompts, replies and errors are printed as JSON
  text, so control characters in them do not reach the terminal.
- It does not say which template is right, only which one scores better on your items.
- It downloads nothing. The GGUF, the template and the eval items stay on this machine; the
  server's log and the template's copy are in a temporary folder. The server is stopped and the
  folder removed at the end, also when the command is interrupted or told to stop, but not when it
  is killed outright (`kill -9`).

## The sweep and the alarm

- A sweep runs one run at a time; there is no resume. A sweep that is interrupted keeps the
  folders of the runs that finished, and a new sweep needs a new `--out`.
- The alarm compares each loss with the validation loss before training. A loss that creeps up
  slowly without passing `--stop-above` times that start is not caught; read the curves in
  TensorBoard. A model that already does the task well starts at a low loss, where doubling is a
  smaller change; raise `--stop-above` or set it to 0 if good runs are stopped.
- The TensorBoard files hold scalars only: no histograms, no text, no hyperparameter table.
- The data check counts tokens the way mlx-lm builds examples. TRL builds the prompt and the
  completion apart, so for an example within a token or two of `--max-seq-length` the two can
  disagree on whether it is cut; such an example can still be dropped by TRL alone. The check
  loads the tokenizer with transformers in the tune-verdict process and reads the data once more
  before training.

## The MCP server

- The server remembers the sweeps and exports it started only while it runs. After a restart,
  `sweep_status` still reads a sweep folder and `export_status` an export folder with
  `export.json`, but neither has `process`; an export that was still running reads as no export,
  and `stop_sweep` refuses both. To stop one, signal its process group: `kill -TERM -- -PID`, with
  the `pid` from `start_sweep` or `start_export`; on Windows, `taskkill /T /F /PID PID`.
- A sweep process that is killed without `stop_sweep` leaves its last run listed as training, as
  on the board.
- Each `start_sweep` and `start_export` leaves a small log file in the system's temporary
  folder.
- On Windows, `stop_sweep` ends the processes at once; elsewhere they first get up to ten seconds
  to end by themselves. A client that starts the server in a Windows job it may not leave ends the
  sweep together with the server.

## The board

- The board shows runs; it does not start them. Start sweeps in a terminal and keep the page
  open beside it.
- Without `sweep.json`, a run whose process ended without writing `run.json` (a crash, or a
  sweep stopped with Ctrl-C) stays listed as training.
- Past eight runs the loss lines are grey; hover or click a name in the legend to pick one out.

## Security

`tune-verdict verdict` reads the files it is named and writes only to standard output and
standard error. It uses no network and runs no other program. Each file is limited to 64 MiB
and 1,000,000 items. Run names must be printable, so a file cannot send terminal control
sequences through the text output. Item ids are never printed.

`tune-verdict run` and `tune-verdict sweep` write only inside `--out`, which must be new or
empty. They run the engine in a second Python process of the same installation. They use the
network only when `--model` is a Hugging Face repo id that is not yet downloaded.

`tune-verdict check` reads the files of the folder it is named and writes only to standard
output. It loads no weights, opens no pickle and runs no code from the folder. It reads at most
25 MB of each safetensors header, 64 MiB of each JSON file and the first MiB of the model card.
It uses the network only with `--hub`: then it sends GET requests to the Hub endpoint and
follows its redirects to the download servers, with a generic `tune-verdict/VERSION` user agent
and, when there is one, the token. The token goes only to the endpoint, only over https or to
this machine, and is not sent on redirects. The repo id and revision are checked against the
Hub's naming rules before any request.

`tune-verdict mcp` reads requests only from its standard input and writes answers only to its
standard output. Its tools read and write what the commands do: `start_sweep` runs
`tune-verdict sweep` with the same checks, writing only inside the new or empty `out`, plus one
log file in the system's temporary folder; values are passed as `--flag=value`, so none is read
as an option. `stop_sweep` ends only the processes of sweeps and exports this server started.

`tune-verdict serve` listens on 127.0.0.1 only and has no login: anyone with an account on the
same machine can read the page. It answers GET and HEAD for four fixed addresses and refuses
other methods with 405. It refuses requests whose Host is not `127.0.0.1` or `localhost` at its
own port, so a web page elsewhere cannot reach it through a name that resolves to this machine.
It reads only `sweep.json` and the run files (`job.json`, `run.json`, `events.jsonl`) of the
folder's direct subfolders, skips folders that are links, and reads at most 16 MiB a file. The
page loads nothing from the network, its policy allows only its own script and style, and it
puts every value into the page as text.
