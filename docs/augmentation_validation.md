# Validating the Stage 3 augmentations before training

Stage 3 adds audio-effect augmentation to run5 (protocol H5). Training reads
cached log-CQT features, so an effect applied to the features is free,
while one applied to the audio needs the training audio re-cached. Before
choosing, each effect was applied both ways to real piano audio and the
results were compared. Only development data was used: eight 30 s excerpts
of SMD recordings (Bach, Bartók, Beethoven x2, Chopin, Liszt, Mozart,
Ravel), no test-set audio. Features are the repository's log-CQT (88 bins,
hop 256 at 16 kHz, 80 dB floor). Errors are mean absolute dB differences
over cells within 60 dB of the clip maximum, after removing one global
offset. Code: `scripts/validate_augmentation.py`; tables: `results/augmentation/`.

## Equalisation: exact in the feature domain

Three random seven-band peaking EQs per excerpt (gains -10 to +5 dB, Q 0.7
to 2, the range of Edwards et al. 2024). Adding each filter's gain at the
bin centres to the dry features leaves 0.28 dB of error, against 2.33 dB
for the unequalised features (88 % of the difference removed). A smooth
filter changes a bin's level, and nothing else, so feature-domain EQ is
used.

## Noise: as close as real noise draws are to each other

White, pink and brown noise at 10, 20 and 30 dB SNR, added in the power
domain with random flicker smoothed over each bin's analysis window.
Because noise is random, even two real noisy versions of the same excerpt
differ cell by cell; the feature-domain version lies 0.5 to 0.7 dB closer
to a real noisy version than a second real noise draw does (white and pink,
all SNRs), so it is at that floor and, if anything, slightly smoother than
real noise. Feature-domain noise is used.

| Noise | real vs real | feature vs real | dry vs real |
|---|---|---|---|
| white, 10 dB | 4.57 | 3.96 | 8.31 |
| white, 20 dB | 3.22 | 2.55 | 4.83 |
| white, 30 dB | 1.65 | 1.17 | 1.64 |
| pink, 10 dB | 4.62 | 4.05 | 9.87 |
| pink, 20 dB | 3.48 | 2.93 | 6.25 |
| pink, 30 dB | 2.19 | 1.67 | 2.83 |

## Reverberation: not in the feature domain

Ten rooms simulated with pyroomacoustics (image-source method with
randomised images, which includes early reflections), target RT60 0.3 to
1.5 s, source-microphone distance 1 and 3 m; measured direct-to-reverberant
ratios -7.4 to +10.8 dB. Three feature-domain models were compared with the
CQT of the convolved audio:

- *parametric*: the dry power convolved along time with an exponential
  decay per bin, set from the room's measured octave-band RT60 and DRR;
- *oracle*: the same with the room's true band energy envelope;
- *stochastic*: the parametric tail with Rayleigh-type flicker (smoothed
  over each bin's window) and an N(0, 2 dB) per-bin colouring of the whole
  signal.

Cell by cell, neither the parametric (3.50 dB) nor the oracle (3.84 dB)
model comes close to the reverberant features (dry: 4.47 dB): most of the
difference is a fixed colouring per bin (about 2.3 dB spread, present even
in the driest room) and frame-to-frame flicker from interfering
reflections, not the decay envelope. Judged by the statistics of the
features instead (per-bin colouring, median frame-to-frame fall,
frame-to-frame jitter, share of the plane within 40 dB of the peak), the
plain decay model is further from real reverberation than no augmentation
at all, because it makes the features too smooth:

| Features | colouring sd | fall (dB/frame) | jitter (dB) | active share | mean relative error |
|---|---|---|---|---|---|
| reverberated audio (target) | 2.35 | 1.20 | 4.57 | 0.32 | 0 |
| dry (no augmentation) | 0.00 | 1.09 | 4.74 | 0.35 | 0.31 |
| parametric decay | 0.39 | 0.79 | 2.83 | 0.40 | 0.45 |
| stochastic, flicker depth 1 | 1.99 | 1.51 | 3.90 | 0.33 | 0.20 |
| stochastic, flicker depth 0.5 | 2.03 | 1.07 | 3.12 | 0.36 | 0.21 |

The stochastic model is the closest, but it was calibrated on these same
simulated rooms and still misses two of the four statistics by 15-27 %.
Reverberation is therefore applied to the audio itself and the features are
re-cached (exact by construction); the per-bin colouring that the analysis
found is kept as part of feature-domain EQ (`eq_colour_db`, 2 dB).

## Limits

The rooms are simulated, not measured; the excerpts are SMD recordings that
already contain their own room sound; the statistics are proxies for what a
network is sensitive to. None of this decides H5: the screening runs do,
on PianoVAM and MAESTRO validation, as the protocol fixes.

## What was built from this

- `random_eq` and `add_noise` in `amt/data/augment.py` (config keys
  `train.eq_*`, `train.noise_*`; screening config `configs/s3_eq_noise.yaml`).
- `scripts/cache_reverb_copies.py`: reverberant copies of the training audio
  in simulated rooms (RT60 0.2-1.5 s, source-microphone distance 0.5-4 m),
  cached as features frame-aligned with the dry ones (each impulse response
  starts at its direct path, so the copies are not delayed against the
  labels: 0-frame lag in 12 test rooms); one copy (962 rooms for MAESTRO's
  training split) fits in memory beside the dry features; the sampler takes a
  window from a copy with probability `train.reverb_p` (screening config
  `configs/s3_reverb.yaml`). Simulated impulse responses are a standard
  substitute for measured ones: in far-field speech recognition the gap
  between the two closed once point-source noise was added as well (Ko et
  al. 2017, ICASSP, not read in full), which is why noise is screened
  alongside.
