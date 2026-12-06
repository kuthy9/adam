# adam — an LLM-driven artificial-life loop, and a test of whether its emotions reach its thoughts

**English** · [中文](README.zh.md)

*adam* wraps a language model (the "brain") in a deterministic "body": five needs that grow with time, an
appraisal-based affect state, a limited stage where contents compete, autobiographical memory, sleep, and a wallet in
which every thought costs money. The model is given no persona and no goal. It only continues a first-person
description of the present moment.

This repository holds the framework, the complete logs of **27 simulated lives (61,485 logged thoughts and decisions)**, a bench experiment
(**3,328 thoughts**) that tests the assumption the project rested on, and scripts that recompute every number and
figure from the logs.

> **Paper:** [Told, Not Felt: In an LLM-Driven Artificial-Life Loop, Emotion Reaches Thought Only Through Words](paper/adam.pdf)
> · **Plain-language article:** [English](docs/blog/told-not-felt.en.md) · [中文](docs/blog/told-not-felt.zh.md)

## The finding

The framework reaches the model through two channels. **Words**: each moment opens with a sentence naming the mood.
**Mechanism**: affect changes how much fits on the stage, what is recalled, and how long and how deeply the model may
think. We crossed the two on copies of eight lives.

![Share of thoughts that name the emotion, by arm](figures/bench_says.png)

| Thoughts that name the emotion | Panic | Low mood | Gladness |
|---|---:|---:|---:|
| Calm (control) | 6% | 0% | 1% |
| Mechanism only | 6% | 1% | 3% |
| Words only | 78% | 59% | 43% |
| Words + mechanism | 83% | 60% | 40% |

160 thoughts per cell (8 lives × 2 scenes × 10 samples). Emotion is named in thought when it is stated in words, and
otherwise at the calm control's low rate. The mechanisms are not inert (set to panic, they leave 20% of thoughts cut
off against 2% when calm, and change what a life turns to), but nothing in their effect reads as emotion. For low mood, the mechanism-only input to
the model was byte-identical to the calm input in 14 of 16 scenes.

After a staged loss or gain, mentions of the emotion fade from 71–79% to 4–8% within about five simulated hours, and
the emotion is named only while the mood sentence still carries it. With the words removed, the same internal state
leaves no trace in what the thoughts say.

![Share of thoughts that name the emotion after an event](figures/bench_after.png)

In this framework and with this model, emotion is told, not felt. Details, intervals, limitations and the blind reading
are in the [paper](paper/adam.pdf); a shorter account of everything we learned is in [docs/FINDINGS.md](docs/FINDINGS.md).

## The loop

![The loop of one thought](figures/loop.png)

Needs, affect and recall are plain code and never call the model (once a day, during sleep, the model also writes a
summary and lessons). The model writes free text and at most one
action line, which the body parses and performs in a sandbox economy (small jobs, research puzzles, a diary, a project,
the open web). Two hard rules are enforced on every outward action: do nothing illegal; never pose as a human and never
circumvent a verification step.

## Six cohorts, six versions

![How often each need was loud enough to compete for the stage](figures/cohort_needs.png)

| Cohort | Framework | Thoughts | Simulated days (median) | Action lines the body could not read | Sleep without naps (h/day) |
|---|---|---:|---:|---:|---:|
| c1 | 0.3.1 | 6,576 | 19.6 | 67.6% | 9.2 |
| c2 | 0.3.2 | 200 | 0.9 | 31.0% | – |
| c3 | 0.3.3 | 22,550 | 21.9 | 16.7% | 8.6 |
| c4 | 0.3.4 | 4,200 | 4.2 | 1.8% | 8.4 |
| c5 | 0.3.5 | 16,561 | 18.6 | 2.3% | 8.7 |
| c6 | 0.3.6 | 10,600 | 7.0 | 1.8% | 4.8 |

Each version fixed what the previous cohort exposed: action syntax the body did not recognise, needs that never fired
or never stopped firing because they were booked per action, sleep used as a way to skip time, stale facts in memory
treated as current. The whole record cost $54.67 in model calls.

## Reproduce

```bash
pip install -e ".[dev]" matplotlib
pytest -q                      # the full test suite, mock model, no cost
python -m analysis             # recompute every number, table and figure from logs/ and snapshots/
make -C paper                  # rebuild the paper (pdflatex)
```

Run a life yourself with the mock model (free), or with any chat model that has an OpenAI- or Anthropic-style API:

```bash
cp config.example.yaml config.yaml          # set clock.simulated: true and world.mode: sandbox
adam run --auto-birth genomes/gen1.yaml --max-steps 50
adam cohort new mine --base genomes/gen1.yaml --n 4 && adam cohort run mine --serial --max-steps 50
python scripts/bench.py run --lives mine-a mine-b --name try --quick     # the bench, on copies of stopped lives
```

The full operating manual is in Chinese: [docs/MANUAL.zh.md](docs/MANUAL.zh.md).

## What is where

| Path | Contents |
|---|---|
| `adam/` | The framework (needs, affect, stage, memory, sleep, body, world, guard) |
| `scripts/bench.py` | The bench experiment; works on copies and does not change framework code |
| `logs/lives/` | Every thought of every life: prompts' state, text, action, result, cost |
| `logs/bench/b1/` | The bench run reported in the paper: samples, blind-reading sheets and their key |
| `snapshots/data/` | Final state of each life: memory, diary, projects, wallet |
| `analysis/` | Recomputes all numbers and figures; `analysis/out/` holds the results as JSON |
| `figures/`, `paper/` | Figures (English; the data figures also in Chinese under `figures/zh/`) and the paper's LaTeX source |
| `docs/` | [Findings](docs/FINDINGS.md), [data dictionary](docs/DATA.md), [bench reading notes](docs/b1/), design plans, manual |

The lives think in Chinese, so logs and prompts are in Chinese. [docs/DATA.md](docs/DATA.md) describes every file and field in English.

## Cite

```bibtex
@misc{jiang2026told,
  author = {Jiang, Chunhao},
  title  = {Told, Not Felt: In an {LLM}-Driven Artificial-Life Loop, Emotion Reaches Thought Only Through Words},
  year   = {2026},
  url    = {https://github.com/kuthy9/adam}
}
```

References for the ideas the framework borrows are listed in [REFERENCES.md](REFERENCES.md).

## Licence and credits

Code is under the [MIT licence](LICENSE). Logs, snapshots, figures, documentation and the paper are under
[CC BY 4.0](LICENSE-DATA.md). Excerpts of web pages that the lives read remain under their original licences.

The code, the analysis and the first drafts of the documents were written with an AI coding assistant (Anthropic's
Claude) under the author's direction; the author designed and ran the study and is responsible for its content.
