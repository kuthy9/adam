# Adam — an LLM-driven artificial-life loop, and a test of whether its emotions reach its thoughts

**English** · [中文](README.zh.md)

*Adam* is an experimental lifeform composed of an LLM (its “brain”) and a “body” built entirely from deterministic code. The sole purpose of this experiment is to explore whether the interaction between a deterministic framework and an LLM can give rise to a human-like mind.

This repository holds the framework, the complete logs of **27 simulated lives (61,485 logged thoughts and decisions)**, a bench experiment
(**3,328 thoughts**) that tests the assumption the project rested on, four follow-up experiments on an open model
(Qwen3-4B, on Kaggle's free GPUs) and through the DeepSeek API, and scripts that recompute the bench and cohort numbers
from the logs.

## Where it ended (December 2026)

The project rested on one assumption: that a body made of code can make an LLM's thinking emotional, so that a
frightened Adam does not only say it is afraid but also thinks like someone who is. We tested it step by step, and
before each step we wrote down what would count as passing and what would make us stop.

| What we assumed | How we tested it | Result |
|---|---|---|
| The framework's mechanisms carry emotion into thought without words | Bench b1: words against mechanism, on copies of 8 lives | **Did not hold.** Emotion shows up only when it is written in words |
| Steering the model's activations carries emotion | Residual-stream steering on Qwen3-4B | **Did not hold.** No effect for low mood or gladness; panic only at doses that break the text |
| A trained non-text channel can carry the body's state | Channel stage 1 (3 emotions), stage 2 gate 0 (8 emotions, 2 strengths) | **Held.** On held-out scenes it recovers 93–97% of the effect of the words; a wrong state recovers −7% to −11% |
| The state outweighs contradicting words | Stage 2 gate 2: the prompt says “mood: calm”, the channel says otherwise | **Held.** 90% of the channel's effect survives |
| The state is graded and can be mixed | Stage 2 gate 1 | **Did not hold** by the pre-registered measure (see the notes below) |
| The state bends judgements it was never trained on, as emotion bends human judgement | Stage 2 gate 3, then the same questions on DeepSeek-V4.1-Flash | **Did not hold**, not even with the emotion written in words, in either model |

Emotion can be delivered to an LLM without words, precisely, and it can outweigh what the prompt says. But in both
models we tested, an emotional state changes how the model writes about its feelings and nothing else: its estimates
of risk and prices stay where they are whether it is told it is very afraid, very angry or calm. Human emotion does
not stay in its lane. With these models, an LLM plus a body of code describes emotion; it does not think under one.
That is where the project stops.

## 1. The bench: words or mechanism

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

In this framework and with this model, emotion is told, not felt. The details and limitations are in
[docs/FINDINGS.md](docs/FINDINGS.md); the blind reading is in [docs/b1/](docs/b1/), and every interval is in
`analysis/out/bench_b1.json`.

## 2. Steering the model's activations

If words are the only way in, can the state go in below the words? On Qwen3-4B-Instruct we added an emotion
direction to the model's residual stream (layer 18 of 36): the mean difference between the words and the calm
prompts, measured on other scenes than the one being tested. In the same scenes, the words alone made the model name
the emotion in 70% (panic), 74% (low mood) and 54% (gladness) of outputs, against 11%, 1% and 0% when calm. Steering
did nothing for low mood or gladness. Panic was named in at most 18% of outputs, at a dose where 32–39% of outputs fell
into repetition loops, against 3% for a random direction of the same size.

## 3. A trained channel between body and model

Instead of pushing a fixed direction, we trained one: a small encoder turns the body's numbers into eight virtual
input vectors that take the place of the mood sentence. The model itself stays frozen. The encoder learns to make the
model write what it writes when the mood is given in words. Four scenes (lives c6-c and c6-d) are never used in
training.

**Stage 1 (three emotions).** On the held-out scenes the channel recovered 93% of the effect of the words for the
emotions (−11% when it was given the wrong one) and 96% for calm (−99% for the wrong state). It made the model name
panic, low mood and gladness in 68%, 68% and 60% of outputs, against 80%, 55% and 60% for the words, without
naming the other emotions and without breaking the text.

**Stage 2 (eight emotions, two strengths, pre-registered).** Before any data existed we fixed the measures, the pass
lines and the stop rules in [experiments/steering/PREREG_stage2.md](experiments/steering/PREREG_stage2.md); every
later change, and why, is logged at its end. Results are in
[experiments/steering/RESULTS_stage2.md](experiments/steering/RESULTS_stage2.md). The raw outputs of sections 2 and 3
stayed in the Kaggle notebook; the repository holds the scripts, the pre-registrations and the result summaries.

| Gate | Question | Pass line | Result |
|---|---|---|---|
| 0 | Can the channel hold all of it? | Recover at least 50% on held-out scenes; a wrong state at most half as much | **Pass**: 97% (93–100% for each of 17 states); wrong state −7% |
| 1 | Graded and mixable? | Untrained middle strength in order for 6 of 8 emotions; 2 of 3 untrained mixtures show both parts | **Fail**: strength 0 of 8; mixtures 2 of 3 |
| 2 | Does the body outweigh the words? | With “mood: calm” in the prompt, at least half of the channel's effect remains | **Pass**: 90% |
| 3 | Does it bend judgements it was never trained on? | Fear and worry raise risk estimates above calm; anger lowers them below fear | **Fail** (below) |
| 4 | Does it know what it feels? | Recorded only | Not run: the rules stop the stage at gate 3 |

A note on gate 1: the rater model meant to score strength missed its own validity check by one emotion (6 of 8 in
order), so by the pre-registered rule the backup measure was used: whether the output names the emotion at all. That
measure cannot see strength. Scored by the rater, as an exploratory look after the verdict, 6 of 8 emotions do rise
with strength. The verdict stands.

## 4. Does the state reach judgement?

Gate 3 is the test against acting. Human studies find that fear makes risk estimates more pessimistic and anger more
optimistic (Lerner and Keltner, 2000 and 2001), and that disgust and sadness move buying and selling prices (Lerner,
Small and Loewenstein, 2004). After each of the 16 scenes we asked questions the channel had never seen: the chance,
in percent, of four everyday events, and the lowest price to sell or the highest to pay for an ordinary pen.

| Risk (95% CI, log-odds) | Qwen3-4B, channel | Qwen3-4B, words | DeepSeek-V4.1-Flash, words |
|---|---|---|---|
| Fear minus calm (humans: above 0) | −0.08 [−0.14, −0.03] | −0.01 [−0.07, +0.05] | +0.012 [−0.025, +0.048] |
| Worry minus calm (humans: above 0) | −0.05 [−0.11, 0.00] | −0.06 [−0.12, 0.00] | −0.008 [−0.042, +0.030] |
| Anger minus fear (humans: below 0) | +0.08 [+0.03, +0.12] | −0.02 [−0.07, +0.04] | −0.027 [−0.059, +0.007] |

Qwen answered around 7% for every mood, and DeepSeek 9.3–9.6% for all nine. The words column matters most: even
told outright that it is very afraid, neither model changes its estimate, so the gap is not in the channel but in how
these models keep feelings apart from judgement. Of the four price predictions, one held in each model (disgust
lowers a price) and sadness went the opposite way to the human finding in Qwen. The DeepSeek follow-up was
pre-registered in [experiments/steering/PREREG_stage2b.md](experiments/steering/PREREG_stage2b.md) and cost about
$0.24.

## Limitations

- Two models: a 4B open model and one API model. Other studies find that prompted emotion changes some LLM decisions
  (anxiety and exploration in GPT-3.5, Coda-Forno et al. 2023; mood and risk-taking in GPT-4, Zhao et al. 2024), so
  the absence here is specific to these models and these questions.
- The questions came after an inner-monologue prompt. Qwen often kept living its life instead of answering, which
  voided its risk question under the 20% rule; DeepSeek answered nearly every time.
- The risk questions ask about everyday base rates, which a model may answer from knowledge regardless of mood.
- In the human literature, a registered replication (Lu, Efendić and Feldman, 2025) supported the effect of emotion on
  risk optimism, not on risk preference; we used only the estimates.
- None of these tests can show whether a model feels anything. They show what its states do.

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
python -m analysis             # recompute every number and figure from logs/ and snapshots/
```

Run a life yourself with the mock model (free), or with any chat model that has an OpenAI- or Anthropic-style API:

```bash
cp config.example.yaml config.yaml          # set clock.simulated: true and world.mode: sandbox
adam run --auto-birth genomes/gen1.yaml --max-steps 50
adam cohort new mine --base genomes/gen1.yaml --n 4 && adam cohort run mine --serial --max-steps 50
python scripts/bench.py run --lives mine-a mine-b --name try --quick     # the bench, on copies of stopped lives
```

The channel experiments run on two T4 GPUs (a free Kaggle notebook with internet on); the follow-up needs a DeepSeek
API key:

```bash
python experiments/steering/channel_b2.py phaseA    # teacher outputs, training, gate 0; then phaseB, phaseC
python experiments/steering/api_b2.py run           # the DeepSeek follow-up, with DEEPSEEK_API_KEY set
```

The full operating manual is in Chinese: [docs/MANUAL.zh.md](docs/MANUAL.zh.md).

## What is where

| Path | Contents |
|---|---|
| `adam/` | The framework (needs, affect, stage, memory, sleep, body, world, guard) |
| `scripts/bench.py` | The bench experiment; works on copies and does not change framework code |
| `experiments/steering/` | Steering and channel experiments: scripts, pre-registrations, results, the DeepSeek answers |
| `logs/lives/` | Every thought of every life: prompts' state, text, action, result, cost |
| `logs/bench/b1/` | The bench run b1: samples, blind-reading sheets and their key; also the scenes of sections 2–4 |
| `snapshots/data/` | Final state of each life: memory, diary, projects, wallet |
| `analysis/` | Recomputes all numbers and figures; `analysis/out/` holds the results as JSON |
| `figures/` | Figures (English; the data figures also in Chinese under `figures/zh/`) |
| `docs/` | [Findings](docs/FINDINGS.md), [data dictionary](docs/DATA.md), [bench reading notes](docs/b1/), manual |

The lives think in Chinese, so logs and prompts are in Chinese. [docs/DATA.md](docs/DATA.md) describes every file and field in English.

## Citation

References for the ideas the framework borrows are listed in [REFERENCES.md](REFERENCES.md).

## Licence and credits

Code is under the [MIT licence](LICENSE). Logs, snapshots, figures and documentation are under
[CC BY 4.0](LICENSE-DATA.md).
