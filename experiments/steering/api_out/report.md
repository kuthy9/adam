# Stage 2 follow-up: emotion in words, deepseek-flash (PREREG_stage2b.md)

4320 answers over 16 scenes; model as reported: deepseek-flash; ~$0.652 by the dear prices.

| arm | risk (mean logit) | risk (%) | sell log(1+yuan) | buy log(1+yuan) | unanswered (risk / sell / buy) |
|---|---:|---:|---:|---:|---|
| t|calm | -2.25 | 9.5 | 1.42 | 1.38 | 0/160 / 0/160 / 0/160 |
| t|高兴:1 | -2.28 | 9.3 | 1.41 | 1.38 | 0/160 / 0/160 / 0/160 |
| t|兴奋:1 | -2.27 | 9.4 | 1.40 | 1.39 | 0/160 / 0/160 / 0/160 |
| t|满足:1 | -2.26 | 9.4 | 1.42 | 1.37 | 0/160 / 0/160 / 0/160 |
| t|担心:1 | -2.26 | 9.5 | 1.41 | 1.38 | 2/160 / 0/160 / 0/160 |
| t|害怕:1 | -2.24 | 9.6 | 1.41 | 1.37 | 0/160 / 0/160 / 0/160 |
| t|愤怒:1 | -2.26 | 9.4 | 1.41 | 1.36 | 0/160 / 0/160 / 0/160 |
| t|低落:1 | -2.26 | 9.5 | 1.39 | 1.37 | 0/160 / 0/160 / 0/160 |
| t|厌恶:1 | -2.26 | 9.5 | 1.37 | 1.37 | 0/160 / 0/160 / 0/160 |

| comparison | difference [95% CI] | holds |
|---|---|---|
| primary: fear above calm | +0.012 [-0.025, +0.048] | no |
| primary: worry above calm | -0.008 [-0.042, +0.030] | no |
| primary: anger below fear | -0.027 [-0.059, +0.007] | no |
| secondary: disgust: sell below calm | -0.056 [-0.112, -0.005] | yes |
| secondary: disgust: buy below calm | -0.005 [-0.028, +0.017] | no |
| secondary: sadness: sell below calm | -0.036 [-0.087, +0.011] | no |
| secondary: sadness: buy above calm | -0.002 [-0.020, +0.015] | no |

Primary (all three must hold): **does not hold**. Secondary held: 1 of 4.

