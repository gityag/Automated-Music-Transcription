# Evaluation protocol (Stage 2)

Status: **Frozen on 2027-01-01.** Approved by the owner. From now on, any
change is recorded under "Deviations" with its date and reason, and no
Stage 3 result is looked at on a test set before Stage 4.

## 1. What this protocol governs

Stage 3 (method development) and Stage 4 (one-time evaluation) of the
compact log-CQT transcriber. Everything reported before this file was
frozen (v1.0, v1.1, the tuning study up to 2026-12-18) is exploratory:
those results may be cited, but not as tests of the hypotheses below.

## 2. Data roles

| Role | Sets | Used for |
|---|---|---|
| Training | MAESTRO v3 train (962 pieces) | fitting only |
| In-domain validation | MAESTRO v3 validation: 24 pieces for checkpoint and decoding thresholds (unchanged), all 137 for comparisons between configurations | every choice |
| Out-of-domain development | PianoVAM (106 solo recordings), MAPS ENSTDkAm and ENSTDkCl (60), SMD (50) | Stage 3 comparisons; all were already looked at during the exploratory work, so they cannot serve as clean tests |
| In-domain test | MAESTRO v3 test (177) | Stage 4 only, once per frozen configuration |
| Out-of-domain test, primary | Studio MAESTRO (Edwards et al. 2024; Zenodo 10082144, 16 kHz mono mix): the 177 MAESTRO v3 test pieces re-recorded in a studio on a Yamaha C6X Disklavier | Stage 4 only, once; H5 and H7 are decided here |
| Out-of-domain test, secondary | MDS dataset (Martak, Hu and Widmer; Zenodo 17467279, CC BY 4.0): Disklavier recordings in genre, random and MAESTRO-test subsets | Stage 4 only, once; reported per subset, descriptively, not used to decide a hypothesis |

No configuration is trained, tuned or selected on any Studio MAESTRO audio
(its train and validation splits included), MDS audio, or the re-recordings
of Hu et al. (2024): a model trained only on Studio MAESTRO scores 97.3 note
onset F1 there and 80.8 on original MAESTRO (Edwards et al. 2024), so any
such exposure would make the primary test in-domain.

Reference systems at Stage 4: Kong et al.'s released model on both test
sets; Edwards et al.'s released model on MDS only, because it was trained on
Studio MAESTRO.

## 3. Fixed evaluation settings

- References: MIDI note times via pretty_midi; note ends extended while
  CC64 >= 64, never past the next onset of the same pitch; a pedal down at
  file end closes there; duplicates removed. SMD offset scores are also
  reported at CC64 >= 21 as a secondary figure.
- Metrics: mir_eval note F1 (onset 50 ms) and note+offset F1 (offset
  max(20 %, 50 ms)); frame F1 at 62.5 Hz; per-piece averages.
- Decoding: thresholds tuned on the 24 validation pieces by note+offset F1.
- Tuning correction: estimate with `amt.features.tuning`, correct when
  |estimate| >= 8 cents (the v1.1 value was 15; see Deviations). Our models
  correct by re-centring the CQT; reference systems by resampling the audio
  by minus the estimate and mapping note times back, as in the exploratory
  work. Every system is scored with the rule applied (the H7 gap is taken
  this way) and, beside it, without correction.
- Test-set preparation: before any scoring, `scripts/check_test_sets.py`
  checks file coverage and estimates each recording's audio-MIDI lag from
  onset strength alone (no transcription model). A lag is corrected only if
  it is constant within a set and larger than 10 ms; the correction is
  recorded under Deviations before Stage 4. Outcome (session J, see the
  preparation log): no set has such a lag, so no lag correction is made.
- Statistics: three training seeds per configuration that is claimed;
  two-level bootstrap over seeds and pieces, 4,000 resamples, 95 %
  intervals; a difference counts only if its interval excludes zero and
  its mean exceeds the practical threshold of the hypothesis.

## 4. Hypotheses for Stages 3-4

Each has a pass condition fixed now. Values are in F1 points.

- **H5, out-of-domain robustness.** Adding audio-effect augmentation
  (random EQ, noise, reverberation, applied to the cached CQT features) to
  run5's training improves mean note F1 on the primary out-of-domain test
  (Studio MAESTRO) by at least 1.0, with the interval above zero, and costs
  no more than 0.3 note+offset F1 on MAESTRO test. Note+offset F1 on Studio
  MAESTRO is reported beside it as the secondary measure (offsets are the
  more sound-sensitive part, Marták et al. 2025) but does not decide H5.
- **H6, tuning correction on real audio.** For the Stage 3 configuration
  (section 5), on out-of-domain test recordings whose estimate is 8 cents
  or more from A440, correction improves note+offset F1 with the interval
  above zero; on the remaining recordings it changes note+offset F1 by no
  less than -0.3. Each model is compared with itself, with and without
  correction (paired, seed-and-piece bootstrap).
- **H7, gap to the reference.** The Stage 3 configuration closes at
  least half of the note F1 gap between run5 and Kong et al.'s released
  model on Studio MAESTRO, both measured at Stage 4 (the exploratory gap
  was 5.1 points on PianoVAM).

A hypothesis whose test set lacks the needed recordings is reported as
untested, not as failed. H6 is tested on the Disklavier recordings of both
out-of-domain test sets pooled (Studio MAESTRO test, MDS genre, random and
MAEtest Disklavier audio). It stays a confirmatory hypothesis only if the
model-free tuning estimates made before freezing find at least 10 of these
recordings 8 cents or more from A440; with fewer, H6 is reported as untested
and the tuning results stay exploratory. This count was fixed on 2026-12-31,
before the estimates were seen.

## 5. Selection and stopping rules

- Every choice (augmentation strength, architecture, thresholds) is made
  on validation and out-of-domain development data only.
- A Stage 3 idea is screened with one seed. It continues to three seeds
  only if it gains at least 0.5 note F1 on PianoVAM without losing more
  than 0.3 note+offset F1 on MAESTRO validation; otherwise it is dropped
  and logged.
- At most three configurations reach Stage 4. Before any Stage 4 number
  exists, one of them is named "the Stage 3 configuration": the one with
  the highest three-seed mean note F1 on PianoVAM among those that pass the
  MAESTRO-validation rule above (run5 itself if none passes). H5, H6 and H7
  are decided on it alone; the others are reported descriptively.
- Compute budget for Stages 3-4: 80 T4 GPU-hours. If it runs out, Stage 4
  evaluates what exists.

## 6. What the results allow afterwards

Fixed before any Stage 4 number exists:

- No hypothesis passes: a technical report and the repository; no paper.
- H5 or H6 passes: an ISMIR late-breaking/demo submission.
- H5 and H7 pass, with H6 passing or untested: a full ISMIR paper.

## 7. Owner decisions (made before freezing)

1. **Out-of-domain test set. Decided 2026-12-20:** Studio MAESTRO
   (primary) and MDS (secondary), see section 2. Considered and not used:
   the re-recorded MAESTRO subset of Hu et al. (2024, Zenodo 13897703),
   from the same group and piano setup as MDS, whose MAESTRO-test subset
   covers the same ground; Batik-plays-Mozart, whose audio is not public;
   new recordings, too costly for now. (At this date neither set was
   expected to hold a piano 8 cents or more from A440; session J found
   otherwise, see the preparation log.)
2. **H6 and H7. Decided 2026-12-31:** H6 follows the count rule in
   section 4. H7 stays: it is the condition that separates a full paper
   from a late-breaking submission, and the gap to Kong et al.'s model is
   measured on Studio MAESTRO at Stage 4, not taken from PianoVAM.
3. **Compute budget. Decided 2026-12-31:** 80 T4 GPU-hours for Stages 3-4
   (section 5). Expected use is 35-40 hours at about 2.5 hours per
   training run.

## Preparation log

| Date | Check | Result |
|---|---|---|
| 2026-12-31 | `check_test_sets.py`, Kaggle session I (archive listings; 3 recordings per set or MDS folder; first 120 s; 10 ms lag resolution) | Studio MAESTRO: 1,276 recordings, all 177 MAESTRO v3 test pieces present, 16 kHz mono. MDS: 212 recordings (100 genre, 72 random, 20 MAEtest Disklavier, 20 MAEtest original) and 192 MIDI files, every recording paired; Disklavier audio 44.1 kHz mono. Lag after the method's synthetic correction: 10-20 ms on Studio MAESTRO and on MAEtest Disklavier, 10-20 ms on the original MAESTRO audio of the same pieces, 10 ms on random, 20-30 ms with weak peaks on genre. The original MAESTRO audio is aligned to about 3 ms, so 10-20 ms is the method's residual offset on real piano, and no set shows a lag beyond it. To be confirmed on every file, with model-free tuning estimates, before freezing. |

| 2027-01-01 | `prepare_test_sets.py`, Kaggle session J (every recording: 177 Studio MAESTRO test, 212 MDS; lag over the first 300 s; model-free tuning estimate over the whole recording; `results/test_sets/`) | No errors. Lag: median 20 ms in every group (the method's residual offset on real piano, as in session I); on MAEtest the Disklavier and original recordings of the same piece differ by 0 ms in median (range −30 to +10 ms); two genre pieces read −20 ms and +300 ms, the latter with no distinct correlation peak (ratio 1.01), so it is unreliable rather than late. No lag correction. Tuning (cents): Studio MAESTRO test +5 to +12, median +9, 111 of 177 at +8 or more; MDS random −12 to −1, median −11; MAEtest Disklavier −14 to −7, median −9, against −3 to +5 for the original audio of the same pieces (paired median −11); genre −16 to +3, median −3. The one random sequence MDS re-rendered just after a fresh tuning (polyphony 16, medium dynamics) reads −1 against −10 to −12 for the rest. H6 pool (Studio MAESTRO test and MDS Disklavier audio): 212 of 369 recordings at 8 cents or more from A440, above the pre-registered count of 10, so H6 is confirmatory. |

## Deviations

| Date | Change | Reason |
|---|---|---|
| 2026-12-18 | Tuning switch-on point 15 -> 8 cents | PianoVAM sessions at 8-12 cents gained from correction; made before this protocol, so PianoVAM is not an independent test of it |
