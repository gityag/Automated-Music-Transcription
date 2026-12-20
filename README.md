# Automated Music Transcription: compact piano audio-to-MIDI

A small, fast piano transcription model: log-CQT front end, a dilated CNN with
an onset head, and a per-pitch recurrent layer. It turns a piano recording into
a MIDI file at about 70x real time on a laptop CPU, with 3.8M parameters. It can
estimate the recording's tuning and re-centre its front end on it, which makes
it insensitive to synthetic detuning of up to about ±35 cents from A4 = 440 Hz.

| Model | Params | MAESTRO v3 test (177 pieces)<br>frame / note / note+offset F1 | SMD (50 pieces, real audio, never used for training or tuning)<br>frame / note / note+offset F1 | CPU real-time factor |
|---|---|---|---|---|
| **This repo (run4, mean of 3 seeds)** | **3.8M** | 89.2 / 92.9 / 77.6 | 87.8 / 92.6 / 77.5 | **0.014** |
| This repo (run5, + detuning augmentation, 3 seeds) | 3.8M | 89.0 / 92.8 / 77.3 | 87.9 / 92.7 / 77.4 | 0.014 |
| Kong et al. 2021, released checkpoint | 42.9M (notes + pedal) | 90.9 / 96.8 / 84.7 | 90.2 / 96.6 / 83.4 | 0.302 |

All scores are F1 in %, averaged per piece. Every number in the table was
computed with this repo's evaluation code on the same pieces and labels
(sustain pedal cut-off CC64 ≥ 64). Seed standard deviations are 0.1–0.6 points
(`results/seeds/seeds_*.json`). Kong et al.'s checkpoint was trained on MAESTRO v2,
whose test split has the same performances as v3, so there is no train/test
overlap. Their paper reports 96.72 note / 82.47 note+offset F1 under their own
protocol. Speed: 60 s of audio, Apple M3, 4 CPU threads.

**Findings**

1. **A per-pitch GRU fixes note endings.** The CNN alone sees ±240 ms of
   audio. Adding one small bidirectional GRU, shared by all 88 pitches, raises
   note+offset F1 from 59.1 to 76.5 on MAESTRO. The gain grows with note
   length, reaching +40 points on notes of 2 s or more, on both test sets.
2. **A harmonic dilated convolution adds about one point of note+offset F1.**
   Three seeds each, seed-and-piece bootstrap: +1.0 [0.7, 1.4] on MAESTRO and
   +0.8 [0.0, 1.6] on SMD over run3.
3. **Tuning matters more than most degradations, and is cheap to fix.** A
   fixed-reference model loses 20 points of note F1 at +35 cents of detuning
   (Kong et al.'s model loses 43). Training with ±30-cent shifts of the CQT
   (run5) recovers 11.4 points [10.3, 12.8] at +35 cents and changes nothing on
   clean audio. Estimating the tuning and re-centring the CQT at test time
   keeps note F1 at 92.8–93.0 from −45 to +35 cents for both run4 and run5. The
   estimated tuning does as well as the true tuning, within 0.15 points. On real
   recordings (530 pieces from MAESTRO, MAPS, SMD and PianoVAM, all within 12
   cents of A440) it helps where the piano is 8 cents or more off: on
   PianoVAM's September sessions, recorded on a piano 11 cents sharp, it adds
   2.0 [1.3, 2.8] points of note+offset F1 for run4. Closer to A440 it gains
   nothing and can cost up to 1.2 points, so the transcription script corrects
   only from 8 cents.
4. **About 21x faster than Kong et al.'s released checkpoint on a CPU, with
   11x fewer parameters, at 4 points lower note F1 on SMD.** Counting only
   Kong et al.'s note model (24.7M parameters, an estimated 59% of its run
   time), the speed-up is roughly 13x.
5. **Note+offset F1 on SMD depends heavily on the sustain-pedal cut-off.**
   Lowering it from 64 to 21 cuts note+offset F1 by about 27 points for every
   system, Kong et al.'s included. Note F1 is unchanged. Section
   [Evaluation protocol](#evaluation-protocol) has the details.

How these results relate to published work is in
[docs/literature_review.md](docs/literature_review.md).

## Quick start

```bash
git clone https://github.com/gityag/Automated-Music-Transcription.git
cd Automated-Music-Transcription
pip install -e ".[train]"          # numpy, librosa, pretty_midi, mir_eval, torch, ...
```

Download a checkpoint from the
[Releases page](https://github.com/gityag/Automated-Music-Transcription/releases)
into `models/`: `run5_best.pt` (v1.1, trained with detuning augmentation, the
default for the web demo) or `run4_best.pt` (v1.0). On clean audio they are
within seed noise of each other; run5 holds up much better on detuned audio.

```bash
python scripts/transcribe.py my_piano.wav --ckpt models/run5_best.pt --out my_piano.mid
# only part of a long file:
python scripts/transcribe.py my_piano.mp3 --ckpt models/run5_best.pt --offset 30 --duration 20
```

Any format librosa can read works. Decoding thresholds default to the values
tuned on MAESTRO validation (frame 0.5, onset 0.9). The script estimates the
recording's tuning and re-centres the CQT only when it is 8 cents or more
from A440 (`--tuning auto`, the default); `--tuning off` never corrects and
`--tuning 20` forces a 20-cent correction. In Python,
`transcribe_audio(..., tuning_cents=x)` re-centres on any offset and
`amt.features.tuning.auto_tuning_cents` makes the same decision as the script.

## How it works

**Input.** Audio is resampled to 16 kHz mono. The front end is a log-magnitude
constant-Q transform with 88 bins, one per piano key (A0 to C8, 12 bins per
octave), hop 256 samples (16 ms, 62.5 frames per second), with an 80 dB floor.
An optional tuning offset moves the lowest bin to 27.5 Hz × 2^(cents/1200).

**Labels.** MIDI is parsed with pretty_midi. Note ends are extended while the
sustain pedal (CC64 ≥ 64) is held, but never past the next onset of the same
pitch, the same rule as Onsets and Frames. A pedal still down at the end of the
file is closed at the file's end. Duplicate notes are removed.

**Model** (`amt/models/cnn.py`, 3.80M parameters):

1. Four 3x3 convolutions over (frequency, time) with time dilations 1, 2, 4, 8
   (±15 frames of context) and no frequency pooling.
2. A harmonic dilated convolution after the first layer (from HPPNet): each
   bin also sees the bins of its 2nd–8th harmonics, 12–36 bins above.
3. A fully connected layer over each frame's full (channels x 88) column, so
   every pitch can use all harmonics.
4. Frame and onset heads.
5. A residual per-pitch BiGRU (32 units per direction, weights shared by all
   88 pitches) that reads the CNN's logits and adds corrections through
   zero-initialised heads, so the model starts identical to the CNN alone.

**Training.** MAESTRO v3 official split (962 training pieces, 159.7 h).
Random 256-frame (4.1 s) windows, batch 16, 10 epochs of 8,770 steps, Adam
with learning rate 1e-3 and cosine decay to 5%, mixed precision. The onset loss
weights positives 10x and widens each onset target by ±1 frame. About 2.4 h on
one Kaggle T4 GPU. run5 adds, per window, a random shift of the log-CQT by up
to ±0.3 bins (±30 cents), by linear interpolation along frequency. Every run
folder stores its config, training history and a provenance record (git
commit, package versions, hardware) in `results/runs/`.

![Reference notes vs the model's notes on a 15 s excerpt of an SMD recording](figures/fig4_pianoroll.png)

**Decoding.** A note starts at a local maximum of the onset probability above
the onset threshold and ends where the frame probability falls below the frame
threshold; notes shorter than 3 frames are dropped.

## Results

### Ablation (MAESTRO v3 test, F1 %)

| Run | Change | Frame | Note | Note+offset |
|---|---|---|---|---|
| run1 | CNN, frame head only | 80.3 | 62.2 | 38.6 |
| run2 | + onset head | 78.4 | 88.2 | 59.1 |
| run3 | + per-pitch BiGRU (3 seeds) | 89.0 ± 0.2 | 92.4 ± 0.1 | 76.6 ± 0.3 |
| **run4** | **+ harmonic dilated conv (3 seeds)** | **89.2 ± 0.1** | **92.9 ± 0.1** | **77.6 ± 0.2** |
| run5 | + ±30-cent detuning augmentation (3 seeds) | 89.0 ± 0.2 | 92.8 ± 0.1 | 77.3 ± 0.1 |
| run4, 20 epochs | train twice as long (1 seed) | 89.2 | 92.8 | 77.5 |

± is the standard deviation over seeds. Same table on SMD:

| Run | Frame | Note | Note+offset |
|---|---|---|---|
| run3 (3 seeds) | 87.6 ± 0.4 | 92.5 ± 0.3 | 76.6 ± 0.5 |
| run4 (3 seeds) | 87.8 ± 0.5 | 92.6 ± 0.3 | 77.5 ± 0.6 |
| run5 (3 seeds) | 87.9 ± 0.3 | 92.7 ± 0.1 | 77.4 ± 0.6 |

![Note and note+offset F1 for run1-run4 on MAESTRO and SMD](figures/fig1_ablation.png)

- Differences between runs come from a bootstrap over seeds and pieces
  (`results/seeds/seed_comparisons.csv`, `results/seeds/clean_run5_vs_run4.csv`).
  run4 − run3: note+offset +1.0 [0.7, 1.4] on MAESTRO, +0.8 [0.0, 1.6] on SMD.
  run5 − run4 on clean audio: note −0.1 [−0.2, 0.1] and note+offset
  −0.2 [−0.5, −0.0] on MAESTRO, 0.0 on SMD. The augmentation costs at most a
  quarter of a point on clean audio.
- Training for 20 epochs instead of 10 gives no gain: validation scores level
  off by about epoch 5.
- Thresholds are tuned on 24 MAESTRO validation pieces by note+offset F1. Tuning
  on onset F1 alone picks a frame threshold of 0.1 that raises note F1 slightly
  but cuts frame F1 by about 10 points.

### Where the errors are (note+offset recall, run2 -> run4)

| Note length | MAESTRO test (741k notes) | SMD (148k notes) |
|---|---|---|
| < 0.25 s | 0.554 -> 0.698 | 0.627 -> 0.735 |
| 0.25-0.5 s | 0.575 -> 0.731 | 0.610 -> 0.749 |
| 0.5-1 s | 0.590 -> 0.770 | 0.569 -> 0.769 |
| 1-2 s | 0.446 -> 0.743 | 0.411 -> 0.733 |
| >= 2 s | 0.264 -> 0.667 | 0.255 -> 0.650 |

![Note+offset recall by note length, run2 vs run4](figures/fig2_offsets.png)

- The length effect holds both for notes held by the sustain pedal (65% of SMD
  notes) and for notes without it. At equal length, the GRU removes most of
  the extra difficulty of pedal-sustained notes.
- Remaining errors grow with polyphony (note recall 0.93 with 1-2 sounding
  notes, 0.82 with 7 or more on MAESTRO) and are higher in the lowest octaves
  (both test sets) and the highest (MAESTRO).

### Tuning (SMD, note F1 %)

The SMD recordings are already sharp: the estimated tuning is +7.5 cents
(median over the 50 pieces; interquartile range +7.0 to +8.0, range +5 to +12;
`results/tuning/smd_tuning_estimates_clean.csv`). The detuning below is applied on
top of that, by resampling the audio.

| Detune (cents) | −45 | −35 | −25 | −15 | 0 | +15 | +25 | +35 | +45 |
|---|---|---|---|---|---|---|---|---|---|
| Kong et al. 2021 | 53.5 | 79.5 | 92.7 | 96.6 | 96.6 | 88.0 | 72.9 | 53.5 | 32.5 |
| run4 (2 seeds) | 72.4 | 86.6 | 91.2 | 92.6 | 92.7 | 91.1 | 86.1 | 72.7 | 56.5 |
| run5 (3 seeds) | 80.4 | 90.2 | 92.2 | 92.7 | 92.7 | 92.0 | 90.6 | 84.1 | 56.5 |
| run4, CQT re-centred on estimated tuning | 92.9 | 93.0 | 93.0 | 93.0 | 93.0 | 92.8 | 92.9 | 92.9 | – |
| run5, CQT re-centred on estimated tuning | 92.9 | 92.9 | 92.9 | 92.9 | 92.8 | 92.9 | 92.9 | 92.9 | – |

![Note F1 against detuning for run4, run5 and Kong et al.](figures/fig5_detune_sensitivity_smd.png)

- Kong et al.'s model is the most accurate within about ±15 cents of standard
  pitch and the least accurate beyond it. It falls faster on the sharp side
  because SMD already starts at +7.5 cents.
- run5 − run4: +11.4 [10.3, 12.8] note F1 at +35 cents, +4.5 [4.0, 5.0] at
  +25, +8.1 [6.6, 9.7] at −45 (`results/tuning/detune_sweep/detune_paired_differences.csv`).
  At +45 cents (about +52 from standard pitch) the energy sits nearer the next
  key, and every system fails.
- Re-centring (rows 4–5, seed 21 of each run) also keeps note+offset F1 at
  77.9–78.1 at every level. The tuning estimate is off by 1 cent or less in
  median, 6 cents at worst. Re-centring on the true tuning gives the same
  scores within 0.15 points (`results/tuning/recentring_smd/`). The estimate wraps at
  ±50 cents, so +45 was not run.
- Synthetic, global detuning favours a global correction. Real pianos are also
  stretched and unevenly tuned; the MAPS test below checks real recordings.

![Note F1 with and without re-centring](figures/fig6_tuning_recentring_smd.png)

### Real recordings: MAPS (60 pieces, never used for training or tuning)

MAPS ENSTDkAm (Disklavier, room microphones) and ENSTDkCl (same piano, close
microphones), 30 pieces each, scored by `scripts/eval_external_set.py`.
"none" uses the audio as recorded; "recentre" re-centres the CQT on the
estimated tuning; "resample" detunes the audio by the estimate instead
(`results/maps/ENSTDk*/`, `results/maps/maps_summary.csv`).

| F1 % (note / note+offset) | ENSTDkAm | ENSTDkCl |
|---|---|---|
| run4 (2 seeds), none | 79.0 / 56.0 | 86.3 / 57.7 |
| run4, recentre | 79.1 / 55.8 | 86.3 / 56.5 |
| run5 (3 seeds), none | 78.7 / 55.0 | 86.6 / 56.5 |
| run5, recentre | 78.7 / 54.9 | 86.7 / 55.9 |
| Kong et al. 2021, none | 78.3 / 59.2 | 88.1 / 64.7 |
| Kong et al. 2021, resample | 79.1 / 59.9 | 89.1 / 65.6 |

- The MAPS recordings are close to standard pitch: the estimated tuning is
  −5 cents in median for both rooms (range −8 to +2). This is a test of
  compensation on nearly in-tune audio, not of a badly tuned piano.
- Compensation does not change our models' note F1 (all differences within
  ±0.1 point). It lowers note+offset F1 on ENSTDkCl: −1.2 [−1.6, −0.8] for
  run4 and −0.5 [−0.8, −0.3] for run5. Resampling the audio gives the same
  loss, so the cause is the 5-cent shift itself, not the CQT code. On ENSTDkAm
  the change is −0.2 or less and not significant (`results/maps/maps_tuning_paired.csv`).
- Kong et al.'s model gains from the same correction: +0.8 [0.6, 1.2] and
  +0.9 [0.6, 1.3] note F1, consistent with its steep loss away from standard
  pitch on SMD.
- Without compensation, our 3.8M model is level with Kong et al.'s on
  ENSTDkAm note F1 (−0.8 [−3.0, 1.4] for Kong minus run4) and 1.8 points
  behind on ENSTDkCl; Kong et al.'s model is 3–7 points ahead on note+offset.
  Pooled over both rooms, our code gives Kong et al.'s model 83.2 / 61.9,
  close to the 82.2 / 60.9 that Kwon et al. (2024) report on MAPS.
- Seed spread is larger here than on SMD (about 1 point of note F1 between
  run4 seeds), and run5 − run4 is not significant on MAPS.

### How far are real pianos from A440? (MAESTRO validation and test)

The 314 MAESTRO validation and test recordings were transcribed from audio
with and without re-centring (`results/tuning/maestro_*`). The audio path
reproduces the cached-feature scores (run4 seed 21 on test: 92.73 / 77.47
against 92.73 / 77.49; Kong et al.: 96.82 / 84.65 against 96.8 / 84.7).

![Detuning sensitivity on SMD against the measured tuning of every real recording](figures/fig7_real_tuning_vs_sensitivity.png)

- MAESTRO is close to standard pitch: median +1 cent, interquartile range −1
  to +3, range −4 to +8. Over all 530 real recordings tested (with PianoVAM,
  below), none is 15 cents or more from A440; 10 cents or more occur only in
  SMD (12% of its pieces, at most +12) and in PianoVAM's September sessions
  (`results/tuning/real_tuning_spread.csv`, `results/pianovam/`).
- Re-centring changes MAESTRO scores by 0.05 points or less for every model
  and split. Resampling costs Kong et al.'s model 0.1 points of note+offset
  F1 (`results/tuning/maestro_tuning_paired.csv`).
- Pieces with a sharper tuning score slightly lower, for all three systems
  (Spearman −0.15 to −0.27 between tuning and note F1;
  `results/tuning/maestro_f1_vs_tuning.csv`). Re-centring removes the tuning
  offset but not this drop, so the drop is probably due to something that
  goes with tuning, such as the recording year or hall, and not to tuning
  itself.
- **When to switch the correction on.** Correcting only pieces whose
  estimate is at least T cents off was scored on validation for T from 0 to
  15 (`results/tuning/maestro_gate_threshold.csv`). Note+offset F1 rises
  slightly with T (run4: 77.94 always on, 77.98 at T ≥ 8, where nothing is
  corrected). Validation therefore rules out correcting within ±8 cents but
  cannot place the switch-on point beyond that. Release v1.1 used 15 cents,
  taken from the synthetic curves; PianoVAM (below) then showed real gains at
  8–12 cents, so the script now uses 8, the smallest value validation allows.
  On MAESTRO test, both rules equal no correction (77.59 against 77.54 always
  on).

### A practice piano that changed pitch (PianoVAM)

[PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) (Kim et al.,
ISMIR 2025) holds 106 solo recordings (about 21 h) of amateur practice
sessions on one Disklavier, with aligned MIDI. None of it was used for
training or any choice. All 106 were transcribed with and without
correction (`results/pianovam/`, summarised by
`scripts/summarize_external.py`).

| F1 % (note / note+offset), 106 recordings | No correction | Corrected |
|---|---|---|
| run4 (2 seeds) | 90.7 / 66.4 | 90.9 / 67.4 |
| run5 (3 seeds) | 90.7 / 66.9 | 90.8 / 67.2 |
| Kong et al. 2021 | 95.8 / 75.0 | 96.1 / 75.5 |

- **The piano's pitch moved by about 14 cents.** Sessions from February to
  April 2024 (57 recordings) estimate at −3 cents (range −6 to −1); sessions
  from September 2024 (49) at +11 (range +8 to +12). The two periods have
  different performers, so scores between periods are not comparable; the
  effect of correction is, because it compares each recording with itself.
- **Correction helps the sharp sessions.** In September, re-centring adds
  0.7 [0.5, 0.9] note F1 and 2.0 [1.3, 2.8] note+offset F1 for run4, and
  0.3 [0.2, 0.5] and 0.7 [0.2, 1.1] for run5. In February–April it changes
  note F1 by −0.1 [−0.1, −0.1] and note+offset F1 by +0.1 [−0.0, 0.2] for
  run4. The gain grows with the estimated offset (Spearman 0.76 for run4
  note F1; `results/pianovam/pianovam_correction_by_subset.csv`).
- **The augmentation already covers part of it.** run5 gains a third to a
  half as much as run4 from correction; without correction it leads run4 by
  1.1 [−0.5, 2.5] note+offset points in September and trails by 0.1 in
  spring.
- **Switch-on point.** The v1.1 rule (15 cents) corrects no PianoVAM
  recording. Correcting from 8 cents corrects the 47 recordings at 8 cents or
  more and gives run4 91.0 / 67.3, against 90.7 / 66.4 without correction and
  90.9 / 67.4 always on (`results/pianovam/pianovam_gate_scan.csv`). The same
  8-cent rule changes SMD by +0.1 / +0.1 (25 of 50 corrected), MAPS ENSTDkCl
  by 0.0 / −0.1 (1 of 30) and MAESTRO by nothing. Because 8 was adopted after
  seeing PianoVAM, its PianoVAM numbers are not an independent test.
- Kong et al.'s model is 5.1 [4.6, 5.6] note F1 and 8.6 [7.2, 10.0]
  note+offset F1 ahead of run4 here, a wider gap than on MAESTRO or SMD.

### Other degradations (SMD, note F1 %, change from clean in brackets)

| Condition | This repo (run4) | Kong et al. 2021 |
|---|---|---|
| Clean | 92.9 | 96.6 |
| White noise, 20 dB SNR | 91.5 (−1.4) | 93.0 (−3.6) |
| White noise, 10 dB SNR | 80.1 (−12.8) | 81.3 (−15.3) |
| Reverb, RT60 0.5 s | 85.7 (−7.2) | 90.7 (−5.9) |
| Reverb, RT60 1.5 s | 72.1 (−20.8) | 78.3 (−18.3) |
| Low-pass 4 kHz | 93.0 (+0.1) | 90.5 (−6.1) |

![Change in note F1 under each degradation](figures/fig3_robustness.png)

The low-pass result is a property of the front end, not robustness: the CQT
stops at C8 (4.19 kHz), so a 4 kHz low-pass removes almost nothing the model
sees, while Kong et al.'s mel front end reaches 8 kHz.

## Reproducing

Data: [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) and
[SMD](https://www.audiolabs-erlangen.de/resources/MIR/SMD) (piano
recordings with aligned MIDI; the `wav_22050_mono` Disklavier recordings, not
the synthesised renderings). Features are cached once:

```bash
python scripts/cache_maestro_features.py --root /path/to/maestro-v3.0.0 --out data/processed/maestro
python scripts/cache_smd_features.py        # reads data/smd/, writes data/processed/smd/
```

Training (each run is one config):

```bash
python scripts/train.py --cache data/processed/maestro --out runs/run4 --config configs/hd_gru.yaml --epochs 10 --seed 21
```

| Run | Config | Seeds |
|---|---|---|
| run2 | `configs/onset.yaml` | 21, 22 |
| run3 | `configs/gru.yaml` | 21, 22, 23 |
| run4 | `configs/hd_gru.yaml` | 21, 22, 23 |
| run5 | `configs/hd_gru_detune.yaml` | 21, 22, 23 |

Evaluation and analysis:

```bash
# scores with thresholds tuned on validation, 95% CIs, per-piece results
python scripts/evaluate_model.py --ckpt runs/run4/best.pt --dir data/processed/maestro/test \
    --tune-dir data/processed/maestro/validation --out results/maestro_test/model_maestro_test_run4_ci.json
# paired bootstrap between two result files on the same pieces
python scripts/compare_runs.py results/smd/model_smd_run3_ci.json results/smd/model_smd_run4_ci.json
# mean and spread over seeds, and seed-and-piece bootstrap between runs
python scripts/summarize_seeds.py --help
# recall by note length, register, polyphony and sustain pedal
python scripts/analyze_errors.py --dir data/processed/smd --midi-dir data/smd/midi \
    --ckpt run2=runs/run2/best.pt --ckpt run4=runs/run4/best.pt --out results/smd/analysis_smd.json
# degradations, including any detune level (detune_<cents>c)
python scripts/robustness.py --audio-dir data/smd/wav_22050_mono --cache-dir data/processed/smd \
    --ckpt runs/run4/best.pt --out-dir results/robustness
python scripts/robustness_table.py --help
# test-time tuning compensation: none, oracle or estimated
python scripts/tuning_compensation.py --help
# any folder of wav + mid pairs (e.g. MAPS), with tuning modes none/recentre/resample
python scripts/eval_external_set.py --data-dir /path/to/ENSTDkCl --pattern "MAPS_MUS-*.wav" \
    --set-name ENSTDkCl --ckpt run4=runs/run4/best.pt --kong --modes none,recentre,resample
# Kong et al. reference (needs piano_transcription_inference)
python scripts/eval_kong.py --audio-dir data/smd/wav_22050_mono --cache-dir data/processed/smd \
    --out results/smd/model_smd_kong_ci.json
python scripts/save_kong_notes.py --help
# CPU speed
python scripts/benchmark_speed.py some_piece.wav --ckpt runs/run4/best.pt --seconds 60 --kong
```

Every number measured in this repo is stored in `results/` (JSON or CSV); the
figures are built from those files with
`python scripts/make_figures.py --ckpt models/run4_best.pt` (needs
`pip install matplotlib`).

Tests: `pip install -e ".[train,dev]" && pytest` (model tests are skipped
without torch).

### Evaluation protocol

- Note metrics follow mir_eval: onset within 50 ms, offset within 20% of the
  reference duration or 50 ms, whichever is larger. Matching is done per pitch,
  which is exactly equivalent to mir_eval's global matching for pitches 100
  cents apart and much faster.
- References are the continuous, pedal-extended MIDI note times, not a
  frame-quantised roll.
- Scores are averaged per piece; 95% intervals come from 2,000 bootstrap
  resamples of pieces, or of seeds and pieces when several seeds are compared.
- The test sets are never used for any choice; thresholds and checkpoints are
  chosen on MAESTRO validation.
- **Pedal cut-off.** Note+offset F1 on SMD changes a lot with the CC64 value
  that counts as "pedal down" (`results/pedal/smd_pedal_threshold_summary.csv`,
  `results/pedal/kong_smd_pedal_threshold.csv`):

  | CC64 cut-off | run4 note+offset | run3 note+offset | Kong et al. note+offset |
  |---|---|---|---|
  | 64 | 78.0 | 77.1 | 83.4 |
  | 40 | 56.8 | 56.5 | – |
  | 21 | 50.9 | 50.7 | 56.9 |

  Note F1 does not change. At cut-off 21 the run4 − run3 gap falls from about
  +1 point to +0.2 and is no longer significant.
- **An open discrepancy.** Kwon et al. (2024) report 96.7 note / 83.3
  note+offset F1 for Kong et al.'s model on SMD and state that they used a
  pedal cut-off of 21 for SMD. With this repo's code Kong et al.'s model gets
  96.6 / 83.4 at cut-off 64 and 96.6 / 56.9 at 21. Note F1 agrees; the
  note+offset agreement holds only at a cut-off other than the stated one, so
  it is not counted as a reproduction.

## Repository layout

```
amt/
  config.py            dataclass config, loaded from configs/*.yaml
  data/                MIDI parsing, pedal extension, feature caches, sampling,
                       detuning augmentation
  features/            log-CQT front end, tuning estimation
  models/cnn.py        model (CNN, harmonic conv, per-pitch GRU), chunked inference
  training/loop.py     training loop, checkpoint selection, resuming
  evaluation/          decoding, metrics, bootstrap statistics, error analysis,
                       degradations, scoring of external systems
  utils/provenance.py  run records (commit, versions, hardware)
  inference.py         audio file -> notes -> MIDI
scripts/               caching, training, evaluation, analysis, transcription
configs/               one YAML per reported run
results/               every reported number (index: results/README.md)
figures/               README and paper figures
docs/                  progress notes, design decisions, literature review
tests/                 unit and end-to-end tests
app.py, space/         Hugging Face Space demo (huggingface.co/spaces/manny7142/piano-transcription)
legacy/                the original pipeline, kept for reference only
data/                  datasets, feature caches, Kaggle archives (not in git)
models/                checkpoints (not in git; see Releases)
```

## Limitations

- No velocity or pedal output: every note gets velocity 100.
- 12 bins per octave limit pitch resolution; tuning offsets are handled by
  re-centring the bins, not by finer bins.
- The largest real offset tested is 12 cents (PianoVAM, SMD). Larger real
  offsets, and pianos tuned unevenly across the keyboard, are untested; the
  synthetic SMD sweep is the only evidence beyond 12 cents. The 8-cent
  switch-on point was set after seeing PianoVAM.
- The tuning estimate wraps at ±50 cents: a piano more than a quarter-tone off
  would be read one key away.
- Trained only on MAESTRO (one piano type, concert recordings). Noise and
  reverb robustness were tested with synthetic degradations, not real phone
  recordings.

## References

- Hawthorne et al. (2018). Onsets and Frames: Dual-Objective Piano Transcription. ISMIR. [arXiv:1710.11153](https://arxiv.org/abs/1710.11153)
- Hawthorne et al. (2019). Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset. ICLR. [arXiv:1810.12247](https://arxiv.org/abs/1810.12247)
- Thickstun et al. (2018). Invariances and Data Augmentation for Supervised Music Transcription. ICASSP. [doi:10.1109/ICASSP.2018.8461686](https://doi.org/10.1109/ICASSP.2018.8461686)
- Kong et al. (2021). High-Resolution Piano Transcription With Pedals by Regressing Onset and Offset Times. IEEE/ACM TASLP. [doi:10.1109/TASLP.2021.3121991](https://doi.org/10.1109/TASLP.2021.3121991)
- Wei et al. (2022). HPPNet: Modeling the Harmonic Structure and Pitch Invariance in Piano Transcription. ISMIR. [arXiv:2208.14339](https://arxiv.org/abs/2208.14339)
- Toyama et al. (2023). Automatic Piano Transcription with Hierarchical Frequency-Time Transformer. ISMIR. [arXiv:2307.04305](https://arxiv.org/abs/2307.04305)
- Edwards et al. (2024). A Data-Driven Analysis of Robust Automatic Piano Transcription. IEEE Signal Processing Letters. [doi:10.1109/LSP.2024.3363646](https://doi.org/10.1109/LSP.2024.3363646)
- Kwon, Jeong, Nam (2024). Towards Efficient and Real-Time Piano Transcription Using Neural Autoregressive Models. IEEE/ACM TASLP. [doi:10.1109/TASLP.2024.3507568](https://doi.org/10.1109/TASLP.2024.3507568)
- Benetos, Dixon (2011). Joint Multi-Pitch Detection Using Harmonic Envelope Estimation for Polyphonic Music Transcription. IEEE JSTSP. [doi:10.1109/JSTSP.2011.2162394](https://doi.org/10.1109/JSTSP.2011.2162394)
- Hu et al. (2024). Towards Musically Informed Evaluation of Piano Transcription Models. ISMIR. [arXiv:2406.08454](https://arxiv.org/abs/2406.08454)
- Marták, Hu, Widmer (2025). Sound and Music Biases in Deep Music Transcription Models: A Systematic Analysis. EURASIP JASMP. [doi:10.1186/s13636-025-00428-z](https://doi.org/10.1186/s13636-025-00428-z)
- Lerch (2006). On the Requirement of Automatic Tuning Frequency Estimation. ISMIR. [doi:10.14279/depositonce-2037](https://doi.org/10.14279/depositonce-2037)
- Emiya, Badeau, David (2010). Multipitch Estimation of Piano Sounds Using a New Probabilistic Spectral Smoothness Principle (MAPS). IEEE TASLP. [doi:10.1109/TASL.2009.2038819](https://doi.org/10.1109/TASL.2009.2038819)
- Müller et al. (2011). Saarland Music Data (SMD). ISMIR late-breaking session.
