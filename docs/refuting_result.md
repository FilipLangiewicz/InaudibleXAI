# Research hypotheses and the refuting result

We wrote these hypotheses on 2026-11-05, before the first run at scale. We can change the decision rules only before the run of all models (T3).

## The question

Do audio models use sound that a human cannot hear? Do their explanations point at this sound?

## The hypotheses

**H1 (decisions).** Audio models use sound that a human cannot hear. If we remove only the inaudible part of a clip, the answer of the model changes.

**H2 (explanations).** Attribution maps put more weight on inaudible bins than a random map does.

**H3 (codecs).** MP3 and Opus also remove the inaudible part first. Thus a model that depends more on the inaudible part loses more accuracy under these codecs.

## The refuting result

We use the refuting result of the project card (`task_input/X2_projekt.md`) without a change:

> The decision change and the attribution mass below threshold stay within the between-clip control for every model and task, at both playback levels and under both masking models.

If this result occurs, the models hear only what a human hears. The result is still useful: the metric becomes a certificate for a model.

## The playback levels and the masking models

The card tells us to state the playback level, to use two levels and to use two masking models. The team set these values on 2026-11-16, before T3.

The playback level is the SPL of a full-scale sine. The config key `masking.playback_db` sets it. Both masking models use the same calibration.

| Level | Source | Reason |
|---|---|---|
| 96 dB SPL | MPEG-1 model 1 (ISO/IEC 11172-3) and Qin et al. (2019). Schönherr et al. (2019) use 95 dB. | This level is the dynamic range of 16-bit audio. The attack papers use it. Thus our deletion uses the same rule as these papers. |
| 92 dB SPL | ITU-R BS.1387 (PEAQ). Kabal (2002), section 2, states this value: "In the absence of other information, BS.1387 indicates that Lp should be set to 92 dB SPL." | This level is the default of the standard for objective audio quality. PEAQ is one of the measures of Kitłowski et al. (2026). |

A lower level gives a higher threshold in quiet relative to the signal. Thus the deletion at 92 dB removes more energy than the deletion at 96 dB.

The file `jobs/grid.yaml` holds the two levels and the two masking models. All jobs of T3 to T6 use this grid.

The job `ast-esc50-v4abcdef` tested the levels 86, 76 and 66 dB. These levels are a sensitivity check for AST only. They are not in the grid, for two reasons:

- They have no source in the literature.
- The team saw their results before the decision. A level that we select for its large effect makes the test biased.

The bird clips have a separate check with one level for each clip:

- The bird clips are quiet. With the common calibration at 96 dB, their mean level is 42 dB SPL, and the mean level of the ESC-50 clips is 75 dB SPL.
- The gain of a field recorder is arbitrary, and a listener can increase the volume. Thus a job sets the level of each clip to 65 dB SPL (config key `masking.clip_level_db`). This is near the level of a conversation. The input of the models does not change.
- We decided on this check on 2026-12-22, after the first results of the birds. The value 65 dB has no source in the bird literature. Thus this check is a sensitivity check. The main results use the two levels of the grid.

The two masking models (config key `masking.model`):

| Name | Model | Source |
|---|---|---|
| `mpeg1` | MPEG-1 psychoacoustic model 1 | ISO/IEC 11172-3, Painter and Spanias (2000), toolame (`psycho_1.c`) |
| `lin_abdulla` | The threshold of Qin et al. (2019), section 4.1 | Lin and Abdulla (2015), as Qin et al. describe it |

`src/inaudible/masking.py` describes the differences between the paper of Qin et al. and their code.

## The deletion rule

Decision of 2026-12-23: all new jobs use one deletion rule, the rule `band` (config key `masking.rule`, set in `jobs/grid.yaml`). The jobs before this date used the rule `bin`.

| Rule | What it removes | Is it audible? (ABX, 96 dB, one listener) |
|---|---|---|
| `bin` (old) | Each bin below the threshold (the definition of the card). Dompteur uses the same rule. | Yes: ESC-50 with `mpeg1` (36 of 40), birds with `lin_abdulla` (40 of 40). Not shown: ESC-50 with `lin_abdulla` (21 of 40). |
| `band` | The softest bins of each frame and critical band, while their sum is below the lowest threshold in the band. | Not shown: birds with `mpeg1` (21 of 40) and `lin_abdulla` (18 of 40). |

- The reason: H1 is about sound that a human cannot hear. The card says that the listener hears no change, and its first step is to confirm this by ear. The rule `bin` does not always pass this check.
- MPEG layer II also compares the noise summed over a subband with the minimum threshold in the subband. The thresholds do not change.
- We selected the rule `band` after the results of 6 models with the rule `bin`, but before any result of a model with the rule `band`. The listening tests are the reason, not the results of the models. The paper must say this.
- The refuting result keeps the words of the card. The rule `band` now makes the sub-threshold deletion for it.
- The attribution mass (H2) uses the same bins: the bins that the rule `band` removes from the clip (`~Deletion.audible` in the code). Thus H1 and H2 are about the same sound. We decided this on 2026-12-23, before the first run of T4. We knew only the mass of random maps. The section "How we decide H2" sets the comparison with the random map (issue #17).
- The results with the rule `bin` stay in the repository. They show why the rule changed. We do not run new jobs with this rule.
- The margin of 5 %, the levels, the masking models and the steps of the decision do not change.

## The codecs

All codec jobs (H3) use the same 6 conditions. We set them on 2026-12-29, before the first codec job.

| Codec | Encoder | Bit rates (mono) |
|---|---|---|
| MP3 | libmp3lame, constant bit rate | 128, 64 and 32 kbit/s |
| Opus | libopus, variable bit rate (the default) | 64, 32 and 16 kbit/s |

- Shi (2026, paper 5 of the design proposal) uses the same 6 conditions for speech, with ffmpeg.
- For Opus, RFC 7587 (section 3.1.1) recommends 16 to 20 kbit/s for wideband speech, 28 to 40 kbit/s for fullband speech and 48 to 64 kbit/s for fullband mono music. Thus the 3 rates agree with 3 typical uses.
- MP3 permits 32 kbit/s or more at 44.1 kHz, and 160 kbit/s or less at 16 kHz. Thus the 3 rates are possible for the clips of all tasks.
- The decoded clip has the alignment, the sample rate and the length of the original.
- The measure for H3 is the increase of the error against the truth (rows `<codec>_<rate>_minus_original` of `summary.csv`).
- H3 also says that the codec removes the inaudible part first. The columns `nmr_db` and `fraction_bands_audible` compare the noise of the codec with the threshold of `mpeg1` at 96 dB. Thus they show at which bit rate the noise becomes audible.

## The controls

All controls come from the project card:

- `between_clips`: the change of the output between two different clips (card, "First steps").
- `resynthesis`: STFT and inverse STFT without a change. It shows the artifacts of the resynthesis alone (card, "Watch out for").
- `random_deletion`: the same number of bins per frame and critical band, removed at random lines. It is the random perturbation of the same size (card, "Toolbox").
  - The team changed this control on 2026-12-22, before T3. The jobs before this date selected the lines over all frequencies.
  - The old control removed too many bins in the frequency range of the models. For AST (0 to 8 kHz, `mpeg1`, 96 dB), it removed 84 % of the bins, and the deletion removed 61 %.
  - The control has the same number of bins, but not the same energy. It also removes loud bins. Thus a comparison with the deletion must also give the energy.
  - The verdict does not use this control.
- a random map, for the attribution mass (card, "Plan" and "Toolbox").

Each value has a 95 % bootstrap interval over the clips. We call a difference a difference only when the intervals show it (card, "Toolbox").

The main measure depends on the output of the model (see `src/inaudible/metrics.py`):

| Output | Tasks | Main measure of the change | Error against the truth |
|---|---|---|---|
| Logits | sound tagging, birds | Jensen-Shannon divergence | top-1 error |
| Text | ASR | `wer_to_original`: the word error rate, with the text for the original clip as the reference | WER |
| Score | deepfake detection | `score_change`: the absolute difference of the scores | EER |
| Embedding | speaker verification | `score_change` of the cosine score of the trial. The other recording of the trial does not change, also in `between_clips`. | EER |

- We added the last three rows on 2026-12-29, before the first result of a model with these outputs. The margin and the steps of the decision do not change.
- `wer_to_original` can be more than 1 for two different clips, because the texts have different lengths. This makes the ratio smaller. Thus `summary.csv` also has `word_distance`, which divides the errors by the longer text and stays in [0, 1]. If the two measures give different verdicts, we report the two verdicts.
- Each clip is one time in the list. In speaker verification, each clip has one trial. Thus the bootstrap over the clips stays correct.
- The error against the truth does not decide H1. H3 uses its increase.

## How we decide for one model and one task

The card does not give a number for "within the between-clip control". The team set this rule on 2026-11-06, after the 100-clip prototype and before T3:

1. For each clip, measure the change of the output under the deletion and under the between-clip control.
2. Divide the mean deletion change by the mean between-clip change.
3. Compute the 95 % bootstrap interval of this ratio. Each resample uses the same clips for both means.
4. Compare the interval with the margin of 5 %:
   - If the upper limit is below 5 %, the deletion change is within the between-clip control (the refuting result for this pair).
   - If the lower limit is above 5 %, the deletion change is outside the between-clip control (H1 for this pair).
   - In all other cases, the result is not clear. Then we add clips.
5. We add clips only one time. We fix the number of clips before the second run. The verdict of the second run is final, also if it is "not clear". If we add clips until the verdict is clear, the verdict is biased.

We added step 5 on 2026-12-22. The first case is BEATs with `lin_abdulla` at 92 dB: 5.4 % [4.0, 7.0] on 300 clips. The second run uses the 800 clips of ESC-50 folds 4 and 5. Its result is 5.5 % [4.7, 6.4]. Thus the final verdict is "not clear".

With the rule "band", two variants of the birds are "not clear" on 300 clips: BirdNET with `mpeg1` at 96 dB (4.3 % [3.6, 5.1]) and AST-BirdSet with `lin_abdulla` at 96 dB (4.8 % [4.3, 5.3]). We fixed the second run on 2026-12-23, before its start: 800 clips (`data/clips/hsn_t3_800.csv`). The list includes the 300 clips. The final verdict of BirdNET is "within" (4.3 % [3.9, 4.8]). The final verdict of AST-BirdSet is "not clear" (4.7 % [4.4, 5.02]).

The margin of 5 % is a decision of the team. It is the same value as in the first version of this file. The rows `deletion_vs_between` of `summary.csv` give the ratio, its interval and the verdict.

## How we decide H2 for one map method, model and task

We set this rule on 2026-12-30, before the first run of T4 (issue #17). We knew only the mass of random maps.

1. Project each map onto the common grid (`src/inaudible/grid.py`).
2. For each clip, compute the share of the absolute map mass in the bins that the rule `band` removes. The absolute value treats signed maps (IG, LRP, occlusion) and positive maps (Grad-CAM) the same way.
3. For each clip, compute the same share for 10 random maps. A random map has the input type and the projection of the model. The reference of the clip is the mean of the 10 shares.
4. Divide the mean share of the maps by the mean share of the reference.
5. Compute the 95 % bootstrap interval of this ratio. Each resample uses the same clips for both means.
6. Compare the interval with the margin of 1.25:
   - If the lower limit is above 1.25, the map puts more weight on inaudible bins than a random map (H2 for this method, model and task).
   - If the upper limit is below 1.25, the map does not put more weight on inaudible bins than a random map (the refuting result). A ratio below 1 also gives this verdict.
   - In all other cases, the result is not clear. Then we add clips one time, with step 5 of the rule for H1.

`compare_with_random()` in `src/inaudible/mass.py` applies steps 4 to 6.

Why we compare with a random map, and not with a fixed share:

- The share of a random map depends on the input type, the masking model and the level. On the 300 clips of `data/clips/esc50_t3.csv`, it is between 3.0 % (waveform input, `lin_abdulla`, 96 dB) and 32.0 % (AST-BirdSet input, `mpeg1`, 92 dB).
- Thus the raw share is not comparable between models.

Why the margin is 1.25:

- We compared 20 random maps with the mean of 10 other random maps, with the steps 4 and 5 (`python -m inaudible.mass`, results in `data/checks/random_map_noise.csv`).
- All intervals are between 0.998 and 1.002 for the mel inputs, and between 0.993 and 1.006 for the waveform input.
- Thus the noise of the random map does not give a margin. A margin near 1 would call a very small difference "H2".
- The margin of 1.25 is a decision of the team. It is the effect size that we call important: 25 % more mass in the inaudible bins than a random map. For AST with `mpeg1` at 96 dB, this is a share of 32 % against 25.5 %.

The margin, the number of random maps and the measure do not change after the first run of T4.
