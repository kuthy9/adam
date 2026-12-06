# I built a "body" for a language model to see whether it would have emotions. It only listens to words.

*Chunhao Jiang · December 2026*

I built something called adam: a language model wrapped in a "body" made of ordinary code, left to live on its own in
a small world. It gets hungry (money is its energy, and every thought costs money), tired and bored, and its mood
drops when something fails. I never told it who it is and never gave it a task. It only continues the present moment.

After 27 of these "lives" and more than sixty thousand thoughts, I ran an experiment on the assumption the whole
project rested on. The answer was clear and a little deflating:

**Its "emotion" exists only when it is written out in words.**

This post explains how I found out. The code, every log and the paper are open; links are at the end.

## What it looks like

![The loop of one thought](../../figures/loop.png)

The blue part on the left is the body. It is plain code and computes all of this without calling the model (only
once a day, during sleep, is the model asked to write a summary and lessons):

- **Five needs**: survival, rest, competence, autonomy, novelty. They grow with time and, past a threshold, become an
  impulse ("I want to…").
- **Affect**: after each action the code appraises the result (what it touches × how much is at stake × how
  surprising) and updates a mood with a good–bad axis and a calm–tense axis.
- **A stage**: only so much fits in mind at once. Impulses, memories, worries and fresh events compete for it.
- **Memory, sleep, a wallet**: all there, all bookkeeping in code.

The orange part is the brain, the language model. Each moment, the body writes what is on the stage as a
first-person "now"; the model continues it and may add one line saying what it wants to do. The body carries that
out, the world answers, and the next moment begins.

The idea was that **"it" is the whole loop, not the model**. The body decides what comes to mind and when it gives
out; the model only thinks. Its emotions would then live in the body, not in a prompt telling it how to act.

## Six cohorts, sixty thousand thoughts

I ran six cohorts of four individuals with different temperaments and fixed the framework after each one. They took
small jobs in a sandbox market, solved research puzzles, kept diaries, pursued projects of their own and read the
web: 60,687 thoughts for a little under $54 in model costs.

Most of what went wrong was mundane:

- **In the first cohort, two thirds of the thoughts tried to act and could not.** The body did not recognise the way
  the model wrote actions. My tests used syntax I had typed myself, which was always right.
- **Booking needs per action is wrong.** A life acts a hundred or two hundred times a day, so "competence" was always
  satisfied and "novelty" was always screaming.
- **It used sleep to skip time.** Lying down always worked, so it slept eight or nine hours a day and napped on top.
- **Stale facts in memory are treated as current.** It remembered that a job was on the market and delivered the same
  job again, 31 to 113 times per life.

![How often each need was loud enough to compete for the stage](../../figures/cohort_needs.png)

By the sixth version the lives were busy, stable, and often talked about how they felt. That last part was the problem.

## What worried me

Acting out a sentence is what language models do best. If the prompt says "Mood: tight in the chest", of course the
model writes a convincing paragraph of tension.

The framework reaches the model in two ways:

1. **Words.** Every moment opens with a sentence naming the mood, and recalled memories carry a note such as "felt
   dejected then".
2. **Mechanism.** Affect changes how many things fit on the stage (seven when calm, four when tense), which memories
   come back, and how long and how deeply the model may think.

I had designed the second with care. The first was one sentence I wrote in passing. What if only the first one did
anything? Then the body I had built was, as far as the model was concerned, a prompt generator.

## The experiment: separate words from mechanism

It works like a placebo-controlled trial. I copied eight lives (the originals were left untouched), set their emotion
by hand to panic, low mood or gladness, and delivered it in four ways:

| | Mechanisms calm | Mechanisms set to the emotion |
|---|---|---|
| **Not in words** | Calm (control) | Mechanism only |
| **In words** | Words only | Words + mechanism |

"Mechanism only" is the arm that matters. Inside, the state is panic: the stage has shrunk and the length budget has
changed. But the mood sentence still says "calm". If emotion lived in the body, thoughts in this arm should read
differently from calm ones.

Each arm produced 160 thoughts per emotion, and I counted how many of them spoke of the emotion.

## Results

![Share of thoughts that name the emotion, by arm](../../figures/bench_says.png)

| Thoughts that name the emotion | Panic | Low mood | Gladness |
|---|---:|---:|---:|
| Calm (control) | 6% | 0% | 1% |
| Mechanism only | 6% | 1% | 3% |
| Words only | 78% | 59% | 43% |
| Words + mechanism | 83% | 60% | 40% |

**On whether a thought speaks of the emotion, mechanism alone cannot be told from nothing. Put the emotion in words
and it appears; adding the mechanism makes no difference.** The effect of words held in every one of the eight lives.

The check that stung most cost nothing at all: compare, character by character, what the model receives in the
mechanism-only arm and in the calm arm. For low mood, in 14 of 16 scenes **the two inputs were identical**. In most
moments, the "low mood" I had designed changed nothing the model could see.

Panic was different. Its mechanisms did something: 20% of thoughts were cut off mid-sentence, against 2% when calm.
Looked at closely, it was two things: in four lives the room to write shrank, and in the other four the model's
"think hard" mode was switched on. With nothing in front of it, a life also turned to its own project less often (11
of 80 times against 24). None of this reads as panic. It reads as a calm person interrupted, or one who thought a
little longer.

## After an event

The second experiment let the loop run. A life went through a loss (a delivered job refunded, $2 taken back) or a
gain (a piece sold for $2), and I followed its next twelve thoughts.

![Share of thoughts that name the emotion after an event](../../figures/bench_after.png)

As usual, 71% of first thoughts after the loss spoke of panic, and by the last thought, five simulated hours later,
8% did. It looks like an aftermath slowly fading.

In the mechanism-only condition the state inside followed the same curve, and the thoughts showed nothing; they could
not be told from a control with no aftermath at all. And the moment the emotion left the thoughts was the moment a
parenthesis left the mood sentence: "(still with the earlier panic)". With the parenthesis, 40% of thoughts spoke of
panic; without it, 9%.

The "aftermath" cannot do without that sentence: with the parenthesis there, the emotion may be spoken of (less and
less, from 79% down to 12%); once it is gone, so is the emotion.

## What it said

When told it had an emotion, the model did not simply repeat it. It treated the feeling as something to manage:

> First hold down that bit of panic from a moment ago: there is $15 in the account, rent is $0.60 a day, I can go on
> living, no need to grab.

> In good spirits, but I have to set this pride aside for now and not let it make the judgement for me.

> When I am low I do not pick and choose jobs. That is a rule I set myself.

And in the mechanism-only condition, with panic inside (tension at 0.78) and two dollars just taken away:

> It came back; two dollars deducted. My mood is still level, probably because the return was fair.

Because the sentence said: mood, calm.

(The lives think in Chinese; translations are mine.)

## What this shows, and what it does not

**It shows** that in my framework, with the model I used, "emotion" is real for the code (it is computed, it decays,
it changes the request) and does not exist for the model unless it is written in words. What the lives say about
their feelings comes from one sentence the framework wrote, and disappears when that sentence is removed. Those
statements should not be read as reports of an inner state.

**It does not show** that another architecture would fail the same way, that a language model can never be affected
by state outside the text, or anything about experience. I did not test those.

## If you build agents with "internal state"

1. **Print the prompts and compare them first.** A state variable that does not change what the model receives cannot
   matter. This step is free.
2. **Run an ablation.** Separate the state's verbal trace from everything else it does. From what the agent says
   alone, you cannot tell "has" from "acts".
3. **Telling the model works, and is exactly as deep as prompting.** For state that matters without being told, you
   need a route that does not pass through the prompt's content, such as sampling parameters or interventions on the
   model's activations. I did not test these.
4. **Long-running loops mostly fail in mundane ways.** Run the real model early for a short stretch, and write a
   check-up that only reads logs.

## Limits

One model. Eight lives. Emotions set by hand, in calm scenes. Whether a thought "names the emotion" was counted with
word lists, which is crude; nearly all hits are the very words the mood sentence used. The blind reading was done by
an AI assistant, not by people. The full list is in the paper.

## Open source

- Repository (code, the full logs of 27 lives, the experiment's samples, analysis scripts): <https://github.com/kuthy9/adam>
- Paper: *Told, Not Felt: In an LLM-Driven Artificial-Life Loop, Emotion Reaches Thought Only Through Words* (`paper/adam.pdf` in the repository)
- Running `python -m analysis` in the repository recomputes every number and figure in this post from the logs,
  without calling any model.

*The code, the analysis and the first drafts of the text were produced with an AI coding assistant (Anthropic's
Claude) under my direction. I designed the study, made each decision and am responsible for the content.*
