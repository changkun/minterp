# Interpretability by Hand

On a Model You Can Train

A minimal walk through interpretability, the study of what happens inside a
neural network, on a language model small enough to train on a laptop. The
book takes one thing the model does and follows it through the methods
people use to look inside a network. They are reading activations (the
numbers a model computes on the way to its answer), probes, patching,
circuits, sparse autoencoders and steering. The book is for programmers who
read Python, and the notes explain the terms of the field where they first
need them.

The model is the story model of the companion book,
[A Language Model from Scratch](https://github.com/changkun/minllm). That
book's code, minllm, trains it in twenty minutes. It has 8 blocks, or
layers, with 6 attention heads in each, and 14 million parameters. Given

    One day, Lily and Tom were playing in the garden. Lily said hello to

it gives " Tom" a probability of 0.99 as the next word. Nobody wrote a rule
for that. The question of this book is how the model does it, and the steps
ask it in an order. Each one can support a stronger claim than the one
before, and needs what the one before found.

The only machine learning dependency is PyTorch. Probes, patching and the
autoencoder are written here, in the package minterp, a few hundred lines
for most steps. The package minllm supplies the model code and the
tokenizer, which cuts text into the pieces the model reads. Nothing in
minllm is changed. Every look inside goes through hooks, functions that
PyTorch calls when a part of the model runs. Step 9 also runs one other
library beside this code, installed for a single command.

## Steps

Each step has a note that explains it, code that implements it, tests that
check what the note claims, and saved results. Every number in a note is
read from those results.

| | Step | The claim it can support | What gets built |
|---|---|---|---|
| 1 | [Read](docs/01-read.md) | The answer is visible here | The task and its measure, hooks that record the stream (the vector per token that every block adds to), the stream decoded after every block, and the final answer split into what each head and MLP wrote |
| 2 | [Probe](docs/02-probe.md) | The answer can be read out here | Linear readers trained for every depth at the positions of the names and the last one, and controls that show what a reader's score does not mean |
| 3 | [Patch](docs/03-patch.md) | The model needs this part | The activations of one run placed into another: blocks and positions, then heads, and what the choice of the other run changes |
| 4 | [Circuit](docs/04-circuit.md) | These parts do it, in this way | What the heads found in steps 1 and 3 read and write, which of them works through which, and the set moved together against the other heads and against random sets |
| 5 | [Features](docs/05-features.md) | The model can be described in these units | A sparse autoencoder on the stream, which rewrites it as a few active units, called latents, out of many: what it rebuilds, what it costs the model, what its latents fire on, and whether it has a unit for what the mechanism of step 4 uses |
| 6 | [Feature circuit](docs/06-feature-circuit.md) | The mechanism in those units | The answer attributed to latents by a gradient, checked by moving them for real, and set beside the veto head of step 4 |
| 7 | [Steer](docs/07-steer.md) | The description is good enough to change the behavior | Directions from steps 2, 3 and 6 added to the stream at one position: the dose, the controls, the effect, and what else changes |
| 8 | [Limits](docs/08-limits.md) | This much holds for another model | What held in both models through the first seven steps and in a third, with other dictionaries (sparse autoencoders trained again) and a newer kind of dictionary, and the same task in an open model of 0.5 billion parameters, down to its heads |
| 9 | [The practitioner's stack](docs/09-stack.md) | Another library gives the same numbers | Each piece mapped to a library that exists for it, every call read in its documentation on a stated day, and one library run beside this repository's own code |

Every note ends with what its finding does not show, and the next step
starts there.

## Your model is not mine

The notes report two models that differ only in the seed of their training
run, the random start it was given. Yours will differ again: which head
does what is not fixed by the recipe. So no script has a head or a position
written into it. Each one finds them, and the notes say which findings were
the same in both models and which were not. Step 8 sets a third model
beside the two.

## Where the ideas are explained

The notes say what a method does and what it found here. Part VII of
[AI Alignment](https://alignment.latere.site) says where each method comes
from, what the papers behind it measured, and how far it carries for a
claim about safety. The steps follow its chapters:

| Steps | Chapter |
|---|---|
| 1 to 3 | [Questions and methods](https://alignment.latere.site/en/inside/01-questions-and-methods.html) |
| 5 | [Superposition and features](https://alignment.latere.site/en/inside/02-superposition-and-features.html) |
| 4 and 6 | [Circuits](https://alignment.latere.site/en/inside/03-circuits.html) |
| 2 and 7 | [Representations and steering](https://alignment.latere.site/en/inside/04-representations-and-steering.html) |
| 8 | [Limits of inspection](https://alignment.latere.site/en/inside/05-limits-of-inspection.html) |

## Quick start

You need git and [uv](https://docs.astral.sh/uv/). It installs PyTorch and
the rest, and Python 3.12 or later if you have none. Steps 1 to 7 take
about 3 GB of disk, and the open model of steps 8 and 9 another 1 GB. The
times below are from a MacBook Pro with an M5 Pro and 64 GB of memory, on
its GPU. The code picks an NVIDIA GPU, the Apple GPU or the CPU, in that
order, and `MINLLM_DEVICE=cpu` overrides that. NVIDIA GPUs have not been
tested, and training on a CPU takes much longer.

The model is trained in minllm, whose checkout has to be beside this one
(or wherever `MINLLM_DIR` points).

```sh
git clone https://github.com/changkun/minterp
git clone https://github.com/changkun/minllm

cd minterp
uv sync
uv run pytest                        # about a minute, no trained model needed

cd ../minllm
uv sync
uv run scripts/download_data.py      # TinyStories, short stories for training: 534 MB
uv run scripts/train_tokenizer.py    # 5 seconds
uv run scripts/encode_data.py        # under a minute
uv run scripts/train.py                                  # the story model, 20 minutes
uv run scripts/train.py --seed 1 --out out/base-seed1    # a second one for the comparisons, 20 minutes
uv run scripts/train.py --seed 2 --out out/base-seed2    # a third: one section of step 8 only
uv run scripts/download_qwen.py                          # an open model of 0.5 billion parameters, 1 GB: steps 8 and 9 only

cd ../minterp
uv run scripts/behavior.py           # step 1 starts here
```

Then open step 1, [Read](docs/01-read.md). Each note gives its commands.
Once there is a trained model, `uv run pytest` also runs the tests that
need one. Two of these compare it with the author's first model and can
fail on yours.

Scripts write their results to `out/runs/`. The files under `runs/` are the
record the notes quote, and it describes the author's models. The scripts
of steps 4 to 8 read what earlier steps found from that record. To follow
your own models, put `MINTERP_RUNS=runs` in front of every command from
step 1 on. That replaces the record, so the tests of the notes' numbers
will fail until `git checkout runs` brings it back.

## Website

The notes, this page and the code they link are also a website:
[changkun.de/minterp](https://changkun.de/minterp/). It is built from this
repository as it is, with nothing written for the site but
[`book.config.ts`](book.config.ts) and one style rule
([`site/zh.css`](site/zh.css)). The engine,
[bookkit](https://github.com/changkun/bookkit), also builds the author's
other books. `make site` needs a checkout of it beside this one
(`../bookkit`, at the commit `book.config.ts` names, with `npm ci` run in
it).

## Chinese edition

Every page exists in Chinese as well: [`README.zh.md`](README.zh.md) for
this page and [`docs/zh/`](docs/zh/) for the nine notes. The figures are
drawn again with Chinese labels from the same runs
(`scripts/make_figures.py --lang zh`). On the website they are under
[changkun.de/minterp/zh](https://changkun.de/minterp/zh/). A Chinese page
follows its original block for block, and
`python3 tools/zh_parity.py --all` checks that.

## License

MIT, see [LICENSE](LICENSE).
