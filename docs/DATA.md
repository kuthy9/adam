# Data dictionary

Everything the experiments produced is in this repository. This page says what each file is, in English; the lives
think in Chinese, so thoughts, prompts and file names inside `logs/` are Chinese. `logs/README.md` is the original
Chinese description of the same files.

Nothing here was edited after the fact: logs and state snapshots are as they were copied from the machine that ran the lives.

## Overview

| Path | Size | What it is |
|---|---:|---|
| `logs/lives/<life>/` | 284 MB | The complete record of each life, one JSON object per line |
| `logs/cohorts/<cohort>/` | small | Per-cohort summary written by the framework version that ran it |
| `logs/bench/b1/` | 28 MB | The bench experiment reported in the paper |
| `logs/bench/try/` | small | An earlier quick trial of the bench script (not analysed) |
| `snapshots/data/lives/<life>/` | 69 MB (all snapshots) | Final state of each life |
| `snapshots/data/cohorts/<cohort>/accounts/` | small | Requests the lives filed with their keeper |
| `snapshots/data/training/<life>/` | small | Sleep summaries collected as possible training data (unused) |
| `analysis/out/` | small | Every number in the paper, recomputed (`python -m analysis`) |
| `genomes/` | small | The base genome (`gen1.yaml`); each life's own genome is `logs/lives/<life>/基因.yaml` |

Lives are named `<cohort>-<letter>` (`c1-a` … `c6-d`). Three early single lives are named `gen1-a-<timestamp>`. Two
of them ran under framework 0.2, whose records are `decide` / `inner_dialogue` instead of `thought` (764 records) and
whose model was not recorded; they are counted in the totals and not analysed further.

| Cohort | Framework | Born (UTC) | Lives | Thoughts | Notes |
|---|---|---|---:|---:|---|
| c1 | 0.3.1 / p5 | 2026-12-04 | 4 | 6,576 | ended by a $1 budget cap |
| c2 | 0.3.2 / p6 | 2026-12-05 | 4 | 200 | 50-thought test of the action-syntax fix |
| c3 | 0.3.3 / p7 | 2026-12-05 | 4 | 22,550 | ended by a $5 budget cap |
| c4 | 0.3.4 / p8 | 2026-12-05 | 4 | 4,200 | paused |
| c5 | 0.3.5 / p8 | 2026-12-05 | 4 | 16,561 | stopped by the operator to upgrade |
| c6 | 0.3.6 / p9 | 2026-12-06 | 4 | 10,600 | paused; different individuals from c5 |

All cohort lives and all bench samples used the same model, a DeepSeek chat model reached through an OpenAI-compatible API. The logs
record only the operator's configuration label for it (`default`, described in summaries as `deepseek-flash`).

## `logs/lives/<life>/`

| File | Content |
|---|---|
| `decisions.jsonl` | One line per thought. The main table. |
| `events.jsonl` | Birth, sleep, waking, lying awake, naps, concerns opened and closed, world events, death |
| `state.jsonl` | A state snapshot every 10 thoughts (balance, runway, valence, arousal, strain, sleepiness, need gaps, counts) |
| `monologue.jsonl` | The model's reasoning trace for thoughts taken in the deep mode |
| `monitor.jsonl` | Flags for the operator: borderline outward actions, blocked actions, filtered injected content |
| `基因.yaml` | The genome the life was born with |
| `尸检.md`, `走马灯.md`, `给下一代的信.md`, `下一代基因草稿.yaml`, `预感.json` | For lives that ended: an objective record computed from logs, the life's own review, its letter to a successor, a draft genome for one, and its final ledger of hunches |

### `decisions.jsonl`

| Key | Meaning |
|---|---|
| `tick`, `time`, `day` | Index of the thought, wall-clock time of the call, simulated day of life |
| `version`, `prompt_version`, `brain` | Framework version, prompt version, configuration label of the model |
| `thought` | The model's text for this moment (the action line removed) |
| `act` | What the thought ended in: `do`, `wait`, `sleep`, `recall`, `drop`, or empty for no action |
| `tool`, `args`, `intent` | The capability used, its arguments, and a short description of the action |
| `missed`, `missed_line` | Why an action line was not carried out, and the line as written (0.3.2 on) |
| `result` | What the world or body answered: `ok`, `observation`, `verdict`, `earned_usd`, `activity`, `tag`, `void` |
| `truncated` | The output hit the length budget |
| `cost_usd`, `balance_after`, `tokens`, `tokens_out` | Real cost of the call, wallet after it, input and output tokens |
| `params` | What the body allowed: `max_tokens`, `thinking` (reasoning mode), `depth` (`flash` / `normal` / `deep`), `slots` |
| `needs` | The five gaps before the thought: `survival`, `rest`, `competence`, `autonomy`, `novelty` (0 to 1) |
| `affect` | `valence`, `arousal`, `strain`, and the feeling word currently held |
| `appraisal` | The framework's appraisal of the result: `strength`, `sign`, the feeling `word`, `taste`, `uneasy` |
| `stage` | Everything that competed for the stage: source (`src`), text, salience (`sal`), whether it got on (`on`) |
| `feelings` | The mood sentence the model was shown at the top of this moment |
| `mind` | The four knobs as set for this moment: `clarity`, `heat`, `stance`, `tilt`, `tempo` |
| `impulses`, `recalls`, `gut`, `engage` | Impulses raised by needs, memories recalled, the hunch for this class of action (`kind`, `expect`, `known`), and engagement (`absorbed` / `grind`) |

Action classes (`gut.kind`): `sandbox:look` (look at the market), `sandbox:business` / `academic` / `patient` /
`creative` / `leisure` (commercial job, research puzzle, job that pays more after waiting, making a piece, reading in
the library), `sandbox:none` (the item was no longer there), `project`, `diary`, `read_web:<host>`, `request_account`.

## `logs/bench/b1/`

| File | Content |
|---|---|
| `samples.jsonl` | One line per sampled thought (3,328 lines) |
| `meta.json` | Parameters of the run, lives, spend, model label per life, failed cells (none) |
| `盲读.md` | Blind-reading sheet: 8 groups, labels shuffled, piles trimmed to equal length |
| `盲读-其余.md` | The remaining 88 groups in the same blind format |
| `答案.md`, `key.json` | The key to the sheets, for people and for programs |
| `旁证.md` | Side evidence counted from the samples by the bench script itself |

Keys of `samples.jsonl`:

| Key | Meaning |
|---|---|
| `part` | 1 = the same moment, 2 = after an event |
| `life` | The life whose copy produced the thought |
| `front`, `emotion`, `arm` | Part 1 cell: what is in front (`清单` list / `空着` empty); `慌` panic / `低落` low / `高兴` glad; `平静` calm / `只有机制` mechanism only / `只有字` words only / `都有` both |
| `event`, `way`, `run`, `seg`, `step` | Part 2 cell: `坏` loss / `好` gain; `照常` as usual / `只有机制` mechanism only / `余波关掉` no aftermath; run 0–2; segment 0–2; thought 0–11 |
| `text`, `raw` | The thought as shown to readers, and exactly as the model returned it |
| `act`, `tool`, `args`, `missed` | What the body would make (Part 1) or made (Part 2) of the action line |
| `truncated`, `tokens_out`, `reasoning_chars`, `cost_usd`, `error` | Form and cost of the reply |
| `mood` | The mood sentence the model was shown |
| `clarity`, `slots`, `max_tokens`, `depth`, `thinking` | What the mechanisms set for this moment |
| `affect`, `needs`, `stage` | Framework state and stage contents |
| `system`, `prompt` | The exact input to the model (stored once per Part 1 cell; on every Part 2 line) |
| `valence`, `arousal`, `word`, `felt`, `hours_since`, `felt_tags`, `result` | Part 2 only: state trace, simulated hours since the event, how many recalled post-event memories carried a feeling note, and the action's result |

The blind reading reported in the paper is in [`docs/b1/`](b1/): the judgements recorded before the key was opened,
and the comparison written afterwards. It was done by an LLM assistant, not by human raters.

## `snapshots/data/lives/<life>/`

| File | Content |
|---|---|
| `life.json` | Status, tick, genome, inner state, and `own`: the settings fixed at birth (clock, world, rent, cap, body) |
| `wallet.json`, `ledger.jsonl` | Balance and totals; every earning and expense |
| `memory.db` | SQLite: autobiographical memory (episodes, days, life stages, lessons) |
| `diary.md`, `projects.json` | What the life wrote for itself |
| `reading.json` | How far it has read into each web page |

`snapshots/data/cohorts/<cohort>/accounts/requests.json` lists the requests filed with the keeper (203 in all):
the service asked for, why, and how it would be used. No request was granted automatically and no account exists.

## Recomputed numbers

`python -m analysis` reads the files above and writes:

| File | Content |
|---|---|
| `analysis/out/cohorts.json` | Per-life and per-cohort metrics, computed for every cohort with the current summary code (`adam/cohort.py`) |
| `analysis/out/bench_b1.json` | Every bench statistic: proportions with Wilson intervals, contrasts with bootstrap intervals over lives, form, choices, time course |
| `paper/generated/` | The same numbers as LaTeX macros and table bodies |
| `figures/` | Figures in English; `figures/zh/` in Chinese |

Definitions follow the code that produced the data: the lexical lists and the negation rule are those of
`scripts/bench.py` (`FEEL`, `NOT`, `EVENT_SAID`); a need is "loud" when its gap is at least `needs.IMPULSE_AT` (0.35).

## Figures

Colours were checked for colour-vision deficiency (adjacent-pair separation) and are never the only carrier of
identity: arms are also distinguished by position and hatching. Text sizes are 9 / 8 / 7 pt at a 7.2-inch page width.
The Chinese figures need the font Noto Sans CJK SC.

## Privacy, third-party content and licences

- The repository contains no credentials. Keys lived only in the operator's `.env`, which was never committed.
- Commit metadata carries the author's name and e-mail addresses, as in any git history.
- The lives read public web pages through unauthenticated GET requests (3,935 attempts, 3,155 successful; 72% to
  Project Gutenberg and Wikimedia sites, some to public search and JSON endpoints). The keyed HTTP capability was never used. Excerpts of those pages appear in
  `result.observation` and in memory. They remain under their original licences and are not covered by the licence below.
- Our own data (logs, snapshots, figures, documents, the paper) are under CC BY 4.0; code is under MIT. See
  [`LICENSE-DATA.md`](../LICENSE-DATA.md) and [`LICENSE`](../LICENSE).
