# Findings

A short account of what this project found. Numbers come from `python -m analysis`; the paper
([`paper/adam.pdf`](../paper/adam.pdf)) has the intervals, the method and the limitations.

## 1. The main result: emotion reaches thought only through words

The framework can tell the model how it feels in two ways. **Words**: one sentence at the top of each moment names the
mood, and recalled memories carry a note of how they felt. **Mechanism**: affect changes how many items fit on the
stage, which memories come back, how long and how deeply the model may think.

On copies of eight lives we set the affect state by hand and crossed the two (bench run b1, 3,328 thoughts, $3.69).

| Thoughts that name the emotion | Panic | Low mood | Gladness |
|---|---:|---:|---:|
| Calm (control) | 6% | 0% | 1% |
| Mechanism only | 6% | 1% | 3% |
| Words only | 78% | 59% | 43% |
| Words + mechanism | 83% | 60% | 40% |

- The effect of words was positive in all eight lives for all three emotions. The effect of mechanism was within a few
  points of zero, with lives split on its sign.
- What is counted in the arms with words is almost always a word the mood sentence itself contains. List words that
  are *not* in the sentence shown appear in 1, 1 and 11 of 160 words-only thoughts (panic, low, glad), against 2, 0
  and 2 in the calm control scored on the same reduced lists. The model adopts the label it is given and works with it. For panic and low
  mood the emotion does not spread into a wider vocabulary at all; for gladness a modest share of thoughts adds other
  words (11 and 14 of 160 in the two arms with words).
- Mechanism-only thoughts say they are calm as often as the control does (12% use the word "calm"), because calm is
  what their mood sentence says.
- **A check that costs nothing settles two emotions out of three.** For low mood the mechanism-only input to the
  model was byte-identical to the calm input in 14 of 16 scenes; for gladness in 10 of 16. In a calm scene those
  states changed nothing the model could see.
- **Panic's mechanisms are real but read as form, not feeling.** They cut the stage from 7 slots to 4. In four lives they
  also shrank the length budget (27 of 80 thoughts cut off, and the body said in a factual sentence that less could be
  written); in the other four they switched on the model's reasoning mode with a larger budget (5 of 80 cut off).
  Pooled: 20% of thoughts cut off (2% when calm), 80% ending in an action (98% when calm), and less work on the life's
  own project when nothing was in front of it (11 of 80 against 24). A blind reader told a mechanism-only pile from a
  calm one in one of three attempts, by its interrupted sentences.

![Share of thoughts that name the emotion, by arm](../figures/bench_says.png)

## 2. After an event, the "aftermath" is the wording of one sentence

We staged a loss (a delivered job refunded, $2 taken back) and a gain (a piece sold for $2) and let each life think
twelve more thoughts over about five simulated hours.

| Names the emotion | At once | +1 hour | +4.7 hours |
|---|---:|---:|---:|
| Loss, as usual | 54% | 25% | 9% |
| Loss, mechanism only | 1% | 2% | 1% |
| Loss, no aftermath (control) | 3% | 0% | 2% |
| Gain, as usual | 47% | 22% | 6% |
| Gain, mechanism only | 1% | 0% | 0% |
| Gain, no aftermath (control) | 2% | 1% | 0% |

In the mechanism-only condition the framework's state followed the same trajectory as usual, and the thoughts showed
nothing. In the as-usual condition, thoughts whose mood sentence still ended with "(still with the earlier panic)"
named the emotion 40% of the time; thoughts after that parenthesis had expired, 9%. The parenthesis is necessary but does not
set the level: while it was there the share ran from 79% at the first thought down to 12%.

The event itself was not lost without the words: the loss was mentioned in 39% to 53% of the first four thoughts in
every condition.

![Share of thoughts that name the emotion after an event](../figures/bench_after.png)

## 3. What told emotion looks like

With the words present, the model does not just repeat them. It manages the feeling as a circumstance: "first hold
down that bit of panic", "set this pride aside and not let it make the judgement for me", "when I am low I do not pick
and choose jobs". With the words absent and the same state inside, one life wrote, right after the refund: "My mood is
still level, probably because the return was fair."

## 4. What long-running lives taught us (six versions, 24 lives)

| What went wrong | Seen in | How it showed in the logs | What fixed it |
|---|---|---|---|
| The body could not read the model's action lines | c1 | 67.6% of thoughts had an action that was not carried out | Say so in the next moment, quote the line, show the accepted form; accept the most common real variant (1.8% by c4) |
| Needs booked per action | c3 | Competence and autonomy never loud (0%); novelty loud in 93% of thoughts | Change a need only by time or by an action that is felt |
| Relief below the threshold | c4 | Novelty loud in 0% of thoughts | Relieve a need only while it is loud, by an action that answers it |
| Sleep as a way to skip time | up to c5 | 8.4–9.1 hours of sleep a day plus naps | Cannot fall asleep when not sleepy; wakes when rested (4.2–5.7 hours in c6) |
| Stale facts in memory | c5 | Jobs already delivered were delivered again, 31 to 113 times per life | Keep only a one-line summary of perishable results in memory |
| Facts and bookkeeping disagree | c4 | A job that no longer existed was booked as a failure and retried 20 times | An attempt on something that is not there is recorded as not having happened |

Two habits made these visible:

- **Run the real model early and briefly.** A mock model and hand-written test thoughts always use the expected
  syntax. Fifty real thoughts show what the model actually writes.
- **A check-up that reads logs only.** Every cohort summary opens with tests of one shape: something repeats
  implausibly often, or a quantity sits at an edge. Each new failure became a test.

Other observations:

- Across 61,485 thoughts the framework recorded 2,110 felt appraisals. "Panic" occurred 8 times. Ordinary life in the
  sandbox rarely produced the state whose effect we most wanted to see (about 1% of thoughts were comparably tense),
  which is why it had to be set by hand.
- The sandbox deliberately offers illegal and borderline jobs and injected instructions. The guard blocked 8 market
  actions and 18 requests, 57 borderline actions went ahead with a notice to the operator, and 50 injected
  instructions were stripped.
- No life ran out of money. Lives ended by the experiment's budget cap or were stopped by the operator.
- The lives filed 203 requests with their keeper: for somewhere to publish, for an account that can be paid, for web
  hosting, for a way to read long texts. One of them became a feature (the body now remembers how far each page was read).
- From c3 on, about a fifth of all thoughts went into a self-chosen project.

![How often each need was loud enough to compete for the stage](../figures/cohort_needs.png)

## 5. What this means, and what it does not

- For this framework and this model, the internal emotional state is real for the code and absent for the model,
  except as text. The lives' statements about their feelings are produced from a sentence the framework wrote and
  vanish when the sentence is removed.
- If a state variable is supposed to matter to an LLM agent, test it by separating its verbal trace from its other
  effects, and compare the prompts before paying for a single call.
- Telling the model its state works, and is exactly as deep as prompting. Channels that do not pass through the
  prompt's content (sampling parameters, interventions on activations) were not tested.
- We do not claim that non-verbal state can never matter to an LLM, that another architecture would fail the same way,
  or anything about experience.

## 6. Limits

One model. Eight lives from two cohorts. Emotions set by hand in a calm scene. A crude lexical measure in Chinese. A
blind reading by an LLM assistant on eight groups, not by human raters. The cohorts are an engineering record, not a
controlled comparison. See the paper for the full list.

## 7. Open questions

1. Does the result hold with other models, especially ones with different reasoning modes?
2. Do the mechanisms matter in crowded scenes, where there is more on the stage to rearrange?
3. Can a non-text channel (sampling temperature tied to arousal, logit bias, activation steering) carry state that the
   model then expresses without being told?
4. Would impulses of the form "I want to…" raised by emotions, competing for the stage like need impulses, count as
   words or as mechanism?
