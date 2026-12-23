# Demo

A sweep of six LoRA runs of Gemma 3 270M on a small task, the one recorded at the top of the
[README](../README.md). It needs a Mac with Apple Silicon and took about five minutes on an M4 Pro.

## The task

Rewrite a date written one of five ways ("March 4, 2029", "4 March 2029", "the 4th of March,
2029", "Mar 4 2029", "2029, March 4th") as `2029-03-04`. `make_data.py` writes 800 training and
100 validation examples and 200 eval items, each date used once across the three, the same files
every time. An eval item is right when the model's answer is exactly the date.

## Run it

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

The sweep downloads the model from Hugging Face the first time (about 500 MB). The page is at
http://127.0.0.1:8765/ and follows the sweep while it trains.

![The finished page: the verdict, each run's score with its 95% interval against the base, the validation loss of every run, and the runs with their knobs](../docs/screenshots/board.png)

## What it printed

On an M4 Pro with mlx-lm 0.32.2, from a local copy of the same Hugging Face repository (the same
files), the sweep took about five minutes:

```console
base: 55 of 200 right, scored in 9.6 s
[1/6] r4-lr1e-05: 198 of 200 right, validation loss 0.493, 48 s
[2/6] r4-lr0.0001: 200 of 200 right, validation loss 0.242, 52.4 s
[3/6] r4-lr0.001: 200 of 200 right, validation loss 0.244, 53.6 s
[4/6] r16-lr1e-05: 200 of 200 right, validation loss 0.324, 50.3 s
[5/6] r16-lr0.0001: 200 of 200 right, validation loss 0.242, 49.7 s
[6/6] r16-lr0.001: 0 of 200 right, validation loss 2.925, 46.5 s

200 items, scored pass/fail; alpha 0.05 for the comparisons together.
Base (base): score 0.275 (95% interval 0.218-0.341).
run           score  95% interval  vs best           cost       vs base
r16-lr0.0001  1.000  0.981-1.000   tied (p=1.0000)   3,375,104  better (p<0.0001)
r16-lr0.001   0.000  0.000-0.019   worse (p<0.0001)  3,375,104  worse (p<0.0001)
r16-lr1e-05   1.000  0.981-1.000   tied (p=1.0000)   3,375,104  better (p<0.0001)
r4-lr0.0001   1.000  0.981-1.000   best              843,776    better (p<0.0001)
r4-lr0.001    1.000  0.981-1.000   tied (p=1.0000)   843,776    better (p<0.0001)
r4-lr1e-05    0.990  0.964-0.997   tied (p=0.5000)   843,776    better (p<0.0001)

No single winner: 5 runs are tied with the best within the noise. r4-lr0.0001 is the cheapest of them. It beats the base beyond the noise.
Recommended: r4-lr0.0001.
```

Two runs share the lowest validation loss, 0.242, and a loss chart cannot pick between them. On
the eval items, five runs are within the noise of each other, so tune-verdict recommends the
cheapest: rank 4, with a quarter of rank 16's trainable parameters. Rank 16 at learning rate 0.001
got every item wrong. The command exits 1, because no single run is better than all the others.

A rerun can differ even on the same machine. A second run of these commands in a fresh clone gave
the same scores and the same verdict, and the same validation losses to within 0.001, except for
r16-lr0.001, whose training diverged: 3.284 instead of 2.925. Another machine or mlx version can
differ more.
