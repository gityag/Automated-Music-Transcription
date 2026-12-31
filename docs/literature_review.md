# Literature check: tuning, pitch-shift augmentation and evaluation protocol in piano transcription

Scope: the published work that this repository's claims rest on. It covers
(1) the reference systems and the numbers quoted for them, (2) whether deep
piano transcription systems handle recording tuning, (3) pitch-shift
augmentation, (4) the classic tuning-estimation literature, and (5) the
evaluation datasets and their sustain-pedal protocols. Papers marked
"(not read in full)" were checked only through an abstract, a landing page or
search snippets; every other paper was read through its full text.

## 1. Reference systems and their published numbers

| System | Params | MAESTRO note / note+offset F1 | Source |
|---|---|---|---|
| Onsets and Frames (MAESTRO paper, no augmentation) | ~26M | 95.32 / 80.50 | [Hawthorne 2019](https://arxiv.org/abs/1810.12247), Table 5 |
| Kong et al., regression model | 20.2M (as listed by Kwon et al. 2024, Table I) | 96.72 / 82.47 | [Kong 2021](https://doi.org/10.1109/TASLP.2021.3121991) |
| HPPNet-tiny / -base / -sp | 151K / 820K / 1.2M | 95.82 / 83.00; 96.25 / 83.57; 97.18 / 83.80 (v3) | [Wei 2022](https://arxiv.org/abs/2208.14339) |
| PAR / PAR_compact | 19.7M / 2.7M | 97.0 / 87.9; 95.5 / 85.0 (v3) | [Kwon 2024](https://doi.org/10.1109/TASLP.2024.3507568) |
| hFT-Transformer | n/a | reported state of the art on MAESTRO v3 and MAPS | [Toyama 2023](https://arxiv.org/abs/2307.04305) (not read in full) |

- Kong et al. use a 229-bin log-mel spectrogram at 16 kHz, 30 Hz to 8 kHz, with
  a 10 ms hop. Their error analysis says performance degrades when a piano is
  out of tune. The paper describes no tuning estimation.
- HPPNet uses a 48-bins-per-octave log CQT from 27.5 Hz with a harmonic dilated
  convolution. Its main results use no audio augmentation, and it describes no
  tuning handling. This repository's harmonic convolution follows HPPNet, scaled
  to 12 bins per octave.
- Kwon et al. re-evaluate Kong's released model across datasets: 82.2 / 60.9 on
  MAPS and 96.7 / 83.3 on SMD (note / note+offset). PAR_compact scores
  82.0 / 60.3 and 95.9 / 82.9. They describe no augmentation and no tuning
  handling.
- The README previously quoted 96.8 / 83.2 for Kong "from Toyama et al. 2023,
  Table 2". That table was not read, so the README now quotes Kong's own
  96.72 / 82.47 instead.

## 2. Do deep piano transcription systems handle recording tuning?

None of the deep piano systems read here (Onsets and Frames in the MAESTRO
paper, Kong, HPPNet, PAR) estimates the tuning of a recording. Each uses a
front end with a fixed reference pitch, and relies either on nothing or on
training-time augmentation for robustness. Kong et al. name out-of-tune pianos
as a failure case.

Tuning handling does exist elsewhere in deep music analysis. A deep
pitch-class model uses librosa's CQT, which estimates tuning, as its input
([Weiß and Peeters 2021](https://archives.ismir.net/ismir2021/paper/000094.pdf), not read in full).
Basic Pitch uses three CQT bins per semitone, which leaves room for
off-semitone energy ([Bittner 2022](https://doi.org/10.1109/ICASSP43922.2022.9746549), not read in full).
So the claim this repository can defend is narrow. Leading deep *piano*
transcription systems do not estimate tuning. A tuning offset of 25–35 cents
cuts their note F1 sharply. Re-centring the CQT on an estimated tuning
restores it at almost no cost. The idea of tuning compensation is not new
(section 4); the measurement on modern deep piano models, with seeds and
paired intervals, is what this repository adds.

The closest prior measurement is the degradation study in
[Edwards 2024](https://doi.org/10.1109/LSP.2024.3363646), which pitch-shifts the
*test* audio. Kong's released model falls from 82.4 to 72.4 note F1 on MAPS,
and from 96.8 to 85.2 on MAESTRO. A model trained with their augmentation
falls only from 88.4 to 87.3. The paper's training pitch shift is random
within ±10 cents. It does not state separately what shift the test-time study
used, so their numbers cannot be placed on this repository's cents axis.
Their study uses a single shift setting, not a sweep, and has no test-time
correction.

## 3. Pitch-shift augmentation

- **MAESTRO / Onsets and Frames.** The training augmentation includes a pitch
  shift of −0.1 to +0.1 semitones, along with compression, EQ, reverb and pink
  noise. The full package raised MAPS note F1 from 83.04 to 86.44 and lowered
  MAESTRO note F1 from 95.32 to 94.80
  ([Hawthorne 2019](https://arxiv.org/abs/1810.12247)). The effect of the pitch
  shift alone is not reported.
- **Thickstun et al.** Integer shifts of ±5 semitones plus a continuous ±0.1
  shift, intended for tuning variation between recordings. The fractional
  shift is not ablated on its own
  ([Thickstun 2018](https://doi.org/10.1109/ICASSP.2018.8461686)).
- **Edwards et al.** Kong's architecture retrained with EQ, noise, a ±10-cent
  pitch shift and reverb. Pitch shift alone gave the largest single gain on
  MAPS (82.4 to 85.5 note F1, +3.1), and the full pipeline reached 88.4
  ([Edwards 2024](https://doi.org/10.1109/LSP.2024.3363646)).

This repository's run5 differs in two ways. It shifts the log-CQT by a
fractional number of bins instead of resampling audio, and its range is ±30
cents, three times wider than the ±10 cents used above. The measured result
is that ±30 cents keeps clean MAESTRO and SMD scores within seed noise. It
lifts note F1 at +35 cents of synthetic detuning by 11.4 points
[10.3, 12.8] over run4.

## 4. Classic tuning estimation

- Pre-deep piano transcription systems estimated tuning and inharmonicity
  parameters inside multi-pitch estimation
  ([Benetos and Dixon 2011](https://doi.org/10.1109/JSTSP.2011.2162394), not read in full).
  An earlier version of this review said that SONIC (Marolt 2004) estimated
  the piano's tuning; that could not be confirmed and was removed.
- Lerch measured tuning-frequency deviations in a classical-music database.
  He notes that 442 and 443 Hz, common orchestral references, lie 7.85 and
  11.76 cents above 440 Hz. In a small jazz key-detection test, adaptive tuning
  estimation raised accuracy from 70.8% to 76.9%
  ([Lerch 2006](https://doi.org/10.14279/depositonce-2037), not read in full).
- Dressler and Streich estimate tuning with circular statistics, globally or
  as an adapting reference for one voice
  ([Dressler and Streich 2007](https://archives.ismir.net/ismir2007/paper/000357.pdf), not read in full).
- Shift-invariant PLCA transcription models on a log-frequency spectrum absorb
  tuning deviations and frequency modulation by design
  ([Benetos and Dixon 2012](https://doi.org/10.1162/COMJ_a_00146), not read in full).

This repository estimates tuning with `librosa.estimate_tuning`
(12 bins per octave, 0.01 resolution). An estimate of that kind is a fraction
of one bin and wraps at ±50 cents. A recording more than half a semitone off
would be re-centred onto the wrong semitone, and every note would come out
one key away. The sweep stops at ±45 cents applied on top of SMD's own
+7.5 cents. At the +45 level (about +52 cents absolute), all systems fail,
whatever the augmentation.

## 5. Evaluation datasets and the sustain-pedal protocol

- **SMD**: 50 pieces played by students of the Hochschule für Musik Saar on a
  Yamaha Disklavier DCFIIISM4PRO, with MIDI aligned to the audio
  ([Müller 2011](https://www.audiolabs-erlangen.com/content/05_fau/professor/00_mueller/03_publications/2011_MuellerKonzBoglerArifi_SaarlandMusicData_ISMIR-LateBreaking.pdf)).
  The `wav_22050_mono` recordings are used here, never the synthesised
  `midi_wav` renderings.
- **MAPS**: a piano database with a real Disklavier recorded close
  (ENSTDkCl) and with room ambience (ENSTDkAm), plus software pianos
  (first used in [Emiya 2010](https://doi.org/10.1109/TASL.2009.2038819),
  not read in full). The ENSTDk sets are the next real-recording
  test (H4).
- **Pedal cut-off.** Kwon et al. extend note ends while CC64 ≥ 64, but state
  that for SMD a grid search led them to use 21. Their reported Kong score on
  SMD (96.7 / 83.3) would therefore be at cut-off 21. With this repository's
  evaluation code, Kong's released model scores 83.4 note+offset at cut-off 64
  and 56.9 at 21. Note F1 does not depend on the cut-off. The 83.3 matches
  this repository's cut-off-64 number, not its cut-off-21 number. The cause is
  not known: their code, a different pedal rule, or a slip in the text. The
  README reports it as an open discrepancy and no longer calls it a
  reproduction.

## 6. What this changes in the repository's claims

1. "Our code reproduces Kong et al.'s published SMD scores" is withdrawn. The
   note F1 agrees (96.6 vs 96.7). The note+offset agreement holds only at a
   pedal cut-off that differs from the one the source states.
2. "The compact model is not affected by a 4 kHz low-pass" is a property of the
   front end, not robustness. Its CQT stops at C8 (4.19 kHz), so the filter
   removes almost nothing the model sees. Kong's mel front end reaches 8 kHz.
3. The detuning claim is restated with the literature above. Robustness to
   detuning has been studied (Edwards 2024) and tuning estimation is old
   (Benetos and Dixon 2011; Lerch 2006). The new parts are the sweep, the seeds, the
   ±30-cent CQT-shift augmentation and the test-time re-centring measured
   against an oracle. On real recordings that are nearly in tune (MAPS
   ENSTDkAm and ENSTDkCl, about −5 cents), re-centring does not change note F1
   and costs up to 1.2 points of note+offset F1. The real-recording evidence
   so far therefore supports the augmentation and a correction applied only
   to clearly detuned audio, not an always-on correction.

## 7. Recent robustness studies and data

- [Hu et al. 2024](https://arxiv.org/abs/2406.08454) (ISMIR) re-record MAESTRO
  pieces on a Disklavier and add reverberation and white noise; they apply no
  pitch shift or detuning.
- [Marták et al. 2025](https://doi.org/10.1186/s13636-025-00428-z) separate
  sound and genre shifts with the MDS corpus. Their 20- and 14-point drops are
  note F1 with onset, offset and velocity (sound: original vs Disklavier audio
  of the same 20 MAESTRO test pieces; genre: Disklavier MAEtest vs the genre
  set). Onset-only detection is described as surprisingly robust to the sound
  change, while offsets lose about 16 points. The piano was freshly tuned; no
  tuning shift is studied. See section 8.
- Kwon et al. (2024, Table I) list Kong et al.'s model at 96.8 / 84.7 on
  MAESTRO v3, the same as this repository's evaluation code gives it.
- No public dataset with an out-of-tune acoustic piano and aligned MIDI was
  found. The sets measured here (MAESTRO, MAPS, SMD and PianoVAM; 530
  recordings) all lie within 12 cents of A440. PianoVAM
  ([Kim et al. 2025](https://arxiv.org/abs/2509.08800), ISMIR, not read in
  full), recorded on one Disklavier during practice sessions, moves from about
  −3 to +11 cents between spring and September 2024, the largest real drift
  found here.

## 8. Update 2026-12-31: robustness, compact models and the Stage 4 test sets

**Compact and robust models already exist, so neither property is new on its
own.** [Kusaka 2024](https://doi.org/10.23919/eusipco63174.2024.10715008)
(not read in full) pair a lightweight online network with an augmentation
scheme for in-the-wild recordings, reporting a 14.3-point note F1 gain from
augmentation on realistic audio and 82.9 % less computation than the
state-of-the-art model. [Kwon 2024](https://doi.org/10.1109/taslp.2024.3507568)
build compact autoregressive models with cross-dataset evaluation.
[Venohr 2026](https://doi.org/10.5281/zenodo.25466217) (not read in full)
report an instrument-agnostic CNN under 50K parameters that stays stable on
noisy real recordings. What this repository can still add is (a) augmentation
applied to cached CQT features, which keeps training cost unchanged, (b) the
tuning measurements and correction on real recordings, and (c) a pre-registered
out-of-domain evaluation with seed-and-piece intervals and the pedal-convention
audit.

**Which augmentations matter.** In [Edwards 2024](https://doi.org/10.1109/LSP.2024.3363646)
(Tables III and IV, MAPS note-onset F1, Kong architecture) pitch shift (±10
cents) and reverberation (14 measured impulse responses) carry the gains: each
alone adds about 3 points, and leaving either out of the full pipeline costs
about 3.5. Seven-band EQ (−10 to +5 dB) and background noise (17.5-25 dB SNR)
add about nothing on MAESTRO-trained models. run5 already trains with a ±30-cent
shift, so the remaining lever is reverberation; the expected H5 gain is
smaller than Edwards et al.'s 6 points over an unaugmented Kong model.
[Kim 2024](https://doi.org/10.48550/arxiv.2410.14122) (not read in full)
study white-noise injection for Onsets and Frames.

**Acoustic shift is large and onset-robust.** Edwards et al. report that a model
trained only on Studio MAESTRO scores 97.3 onset F1 on Studio MAESTRO and 80.8
on original MAESTRO, so the two recording setups differ strongly; models must
therefore never be trained on Studio MAESTRO audio if its test split is to stay
out-of-domain. Their own released model was trained on it and is a fair
reference only on MDS. Marták et al. find onsets robust to sound change and
offsets fragile, which makes note+offset F1 the more sensitive secondary
measure for H5.

**Other routes to robustness.** [McLeod 2025](https://doi.org/10.1109/icassp49660.2025.10890396)
(not read in full) aggregate a fixed model's outputs over pitch-shifted copies
of the input at test time, improving out-of-domain piano and other
instruments without retraining; it is a cheap inference-only comparison for
the tuning work. [Xia 2026](https://doi.org/10.48550/arxiv.2610.11197) (preprint,
not read in full) find that broader timbral coverage of rendered training data
improves out-of-domain transcription more than realistic score structure.

**Test sets.** Studio MAESTRO (Edwards et al., Zenodo 10082144) holds all 1,276
MAESTRO recordings re-recorded on a Yamaha C6X Disklavier in a studio, as a
16 kHz mono mix. MDS (Marták et al., Zenodo 17467279) holds 100 genre pieces,
72 random sequences and 20 MAESTRO test pieces in both original and
Disklavier audio, recorded on a Yamaha C1X Disklavier with a pair of AKG P420
microphones in a carpeted room. Hu et al.'s ISMIR 2024 re-recordings (Zenodo
13897703) come from the same group and overlap MDS's MAESTRO-test subset.

## Coverage

Coverage (section 8): OpenAlex was searched and its citation graph followed
from Edwards et al.; Edwards et al. and Marták et al. were read through
automatic summaries of their full text, and papers without an open full text
are marked. Venohr and Weiß's PDF could not be fetched.

Coverage (sections 1-7): No literature connector was used. Sources came from web search and
from fetching arXiv full texts, so ISMIR and ICASSP papers without full-text
access were judged from abstracts and are marked. The papers I read came to me
as an automatic summary of their full text, not the text itself, so check any
exact number against the paper before reusing it in a paper draft. Edwards et
al.'s test-time pitch-shift amount could not be confirmed from the text.
