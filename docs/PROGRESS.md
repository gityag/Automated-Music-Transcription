# Progress Log

Dated entries, oldest first. This is the raw material for the
capstone report's methodology section -- write here as you go, not
after the fact.

---

## Week 1 -- Pipeline foundations

**Goal:** replace the buggy hand-rolled MIDI/CQT pipeline with a typed,
tested foundation. Nothing downstream (training, evaluation, results)
is meaningful until this is solid.

**Built:**
- `amt/config.py` -- one typed `Config` dataclass (audio, CQT, labels,
  split, model, train, eval settings) replacing constants that were
  previously hardcoded and duplicated across scripts (e.g. `lowest`/
  `highest` re-assigned inside `encode_midi_segments.py` regardless of
  what was passed in). Validates that the CQT pitch range and the label
  pitch range agree -- see [ADR 0003](decisions/0003-frame-rate-and-pitch-range.md).
- `amt/data/midi.py` -- MIDI parsing via `pretty_midi` plus an explicit,
  tested sustain-pedal extension rule. Replaces ~300 lines of hand-rolled
  tempo/tick math. See [ADR 0001](decisions/0001-pretty-midi-for-labels.md).
- `amt/features/cqt.py` -- log-magnitude CQT, replacing the real-part-only
  feature. See [ADR 0002](decisions/0002-log-magnitude-cqt.md).
- `amt/utils/seed.py` -- one seeding call for numpy/random/torch.
- 18 unit tests (`tests/`), several written specifically as regression
  tests for bugs found during the audit: held-note false gaps,
  re-struck-note merging, phase sensitivity of the old CQT feature,
  and config-level pitch-range mismatches.

**Verified:** `pytest tests/` -- 18 passed.

**Bugs found and fixed this week** (see linked ADRs for detail):
1. Single-tempo assumption in MIDI parsing.
2. Re-struck notes at the same pitch silently merged.
3. Synthetic note-offs at segment boundaries creating false ~83 ms gaps
   in held notes.
4. CQT feature used only the real part, which is phase-dependent noise
   rather than musical signal.
5. `ref=np.max` normalization made a note's feature value depend on
   what else was in its clip.
6. CQT input pitch range (MIDI 24-107, librosa default) silently
   disagreed with the label pitch range (MIDI 21-107).
7. Time resolution (~83 ms/bin) exceeded the ±50 ms tolerance the
   system would later be evaluated against.

**Not yet done:** dataset assembly (song-level train/val/test splitting
against MAESTRO), the PyTorch data loader, the model, and the
`mir_eval`-based evaluation script. These are next.

**Next session:** `amt/data/dataset.py` (song-level split against the
official MAESTRO metadata CSV, feature/label extraction and caching to
disk) and `amt/evaluation/` (frame- and note-level metrics via
`mir_eval`).

## SMD validation, two label bugs found and fixed

**Goal:** smoke-test the Week 1 pipeline (`amt/data/midi.py`,
`amt/features/cqt.py`) against real audio+MIDI, starting with one file
by hand, then all of SMD's 50 pairs via a new validation script.

**Built:** `scripts/validate_smd.py` -- pairs every `data/smd/midi/*.mid`
with its matching `data/smd/midi_wav_22050_mono/*.wav` by filename stem,
runs the full pipeline (load audio -> CQT -> sustain-pedal-extended
notes -> piano-roll labels) on each pair inside a try/except, and
reports per-file shapes or failures.

**Bugs found by running it:**

1. **Frame-count mismatch.** `notes_to_piano_roll` computed its own
   frame count as `ceil(duration * fs)`. librosa's CQT computes its
   frame count as `1 + samples // hop_length`. These agree only when
   the division isn't exact -- on SMD, 8/50 files had CQT and label
   shapes off by one frame. Root cause: two independent formulas for
   the same quantity, rather than one shared source of truth.

   Fix: changed `notes_to_piano_roll`'s signature from `duration:
   float` to `n_frames: int`, so the caller passes `cqt.shape[1]`
   directly instead of the function re-deriving its own (inconsistent)
   frame count. `duration` is still needed internally for clipping
   (below) and is recovered as `n_frames / fs`.

2. **Crash on unresolved sustain pedal.** `Rachmaninoff_Op036-02`
   failed with `cannot convert float infinity to integer`. Cause:
   `extend_notes_with_sustain_pedal`'s pedal-down interval can be
   `(down_time, inf)` when the pedal is never released before the file
   ends (see `_pedal_down_intervals`), so a note ending inside that
   interval got `end = inf`, which crashed `int(np.ceil(note.end *
   fs))` in `notes_to_piano_roll`.

   Fix: clip the note's end to the recording length (`min(note.end,
   n_frames / fs)`) before it's used in any arithmetic.

3. **Defensive fix, not from a crash:** `start_frame` had a lower
   clip (`max(0, ...)`) but no upper clip, so a note starting at or
   past the recording's end could index one past the array's bounds.
   Added `min(..., n_frames - 1)`. No SMD file triggered this, but a
   MIDI file with a stray note past the audio's length would have.

**Tests added:** a regression test per bug in `tests/test_midi.py`
(19 tests total, all passing), including one that builds a note
starting deliberately past `n_frames` and checks it clips into the
last valid frame rather than crashing.

**Verified:** re-ran `scripts/validate_smd.py` after the fix --
50/50 files now produce matching CQT/label shapes, including the file
that previously crashed.

**Lesson for the report:** all three bugs were invisible from reading
the code in isolation -- each only showed up by running the pipeline
against real files and checking shapes/errors, not from inspection.
This is the argument for why the validation script exists as a
standing artifact, not a one-off scratch check.

---

## Shared process_song() function + feature caching

**Goal:** eliminate duplicated pipeline logic between scripts (the
original sin behind Friday's two bugs shipping unnoticed for a while),
and stop recomputing each song's CQT/labels from scratch on every use.

**Built:**
- `amt/data/dataset.py` -- new module holding:
  - `SongFeatures`, a frozen dataclass (`stem`, `cqt`, `frame_roll`,
    `onset_roll`) bundling one song's inputs and targets together.
  - `process_song(wav_path, midi_path, cfg) -> SongFeatures`, extracted
    directly from `scripts/validate_smd.py`'s inline loop body -- same
    load -> CQT -> sustain-pedal-extend -> piano-roll sequence, now
    called from one place instead of copy-pasted per script.
- `scripts/validate_smd.py` refactored to call `process_song()` instead
  of inlining the pipeline. Re-run against all 50 SMD pairs after the
  refactor: identical shapes to Friday's fixed run, confirming the
  extraction changed nothing about behavior.
- `scripts/cache_smd_features.py` -- runs `process_song()` over all 50
  SMD pairs and saves each song's `cqt`, `frame_roll`, `onset_roll`,
  and `stem` to a compressed `.npz` under `data/processed/smd/` (not
  committed -- derived data, covered by `.gitignore`'s `/data/` rule).

**Verified:**
- `validate_smd.py` post-refactor: 50/50 `ok`, shapes match pre-refactor
  exactly.
- `cache_smd_features.py`: 50/50 `ok`; `ls data/processed/smd | wc -l`
  confirms 50 files actually written to disk (not just 50 successful
  print statements); spot-checked one `.npz` by reloading it and
  confirming `cqt`/`frame_roll`/`onset_roll` shapes and `stem` match.

**Design note:** a plain Python string (`stem`) saved via
`np.savez_compressed` round-trips as a 0-d `numpy.ndarray`, not a
`str` -- needs `str(loaded["stem"])` to get a real string back. Minor
gotcha, not a problem for how `stem` is used here (filenames/bookkeeping
only), but worth remembering if metadata needs grow later.

**Not yet done:** song-level train/val/test splitting, and the
`mir_eval`-based evaluation module. These are next.

---

## Song-level splitting: group_durations + song_level_split

**Goal:** build a leak-free train/val/test split that groups whole
musical works together, rather than splitting by individual stem --
the same class of leak the original project's segment-level split had,
one level up.

**Built:**
- `group_durations()` and `song_level_split()`, added to
  `amt/data/dataset.py` alongside `SongFeatures`/`process_song()`.
  Given a stem->duration mapping and a stem->group mapping,
  `song_level_split()` shuffles whole *groups* (seeded via a dedicated
  `random.Random(cfg.split.seed)` instance, not the global `random`
  module, so an unrelated `random.*` call elsewhere can't disturb
  reproducibility) and greedily assigns them to train until
  `cfg.split.train_hours` is reached, then val until
  `cfg.split.val_hours`, with the remainder as test.
- `configs/smd_dev.yaml` -- small hour targets (`train_hours: 2.5`,
  `val_hours: 1.0`) for exercising the split on SMD locally. SMD's
  total ~4.7 hours is far below the MAESTRO-scale defaults
  (`train_hours: 45`); running the split with default config puts all
  of SMD into "train" with empty val/test -- not a bug, confirmed by
  testing it, just the wrong config for SMD's scale.
- `scripts/split_smd.py` -- builds per-stem durations cheaply via
  `librosa.get_duration(path=...)` (no full audio load needed) and
  runs the real split on SMD.

**Verified:**
- `pytest tests/` -- 22 passed, including two new tests in
  `tests/test_dataset.py`: one builds synthetic multi-stem groups and
  asserts every stem in a group lands in the same split (the actual
  leak-prevention guarantee), the other asserts the same seed produces
  an identical split across two calls.
- `scripts/split_smd.py` on real SMD data with `smd_dev.yaml`: 29
  train / 12 val / 9 test stems, hours close to the 2.5/1.0 targets,
  "No leaks found" confirmed by inspection.

**Known simplification, not fixed now (documented, not silent):**
SMD's stem->group rule is "each stem is its own group" -- it does
*not* group multi-movement sonatas (e.g. `Beethoven_Op027No1-01/-02/-03`)
together. A naive "split on first hyphen" alternative was tested; it
correctly grouped multi-movement sonatas but incorrectly merged
Chopin's Op. 28 (24 independent preludes) into one giant group.
Decided not worth solving precisely for SMD, since SMD's role here is
dev sandbox + later cross-dataset test, not where reported numbers
come from -- MAESTRO is, and MAESTRO already ships an official
work-level train/val/test split in its own metadata CSV, sidestepping
this ambiguity entirely. `song_level_split()` itself is written
generically (it consumes a group->stems mapping, not filename-parsing
logic), so it will be reused unchanged once MAESTRO's official split
column is wired in as the grouping source.

**Not yet done:** the `mir_eval`-based evaluation module. Next.

---

## 2026-09-30 to 2026-10-18 -- First models, evaluation and v1.0

**Built:** frame- and note-level metrics scored against continuous MIDI
times; silence and spectral-peak baselines; MAESTRO and SMD feature
caches; the CNN with an onset head (run2), the residual per-pitch BiGRU
(run3) and the harmonic dilated convolution (run4); threshold tuning on
MAESTRO validation by note+offset F1; piece-level bootstrap intervals;
audio-to-MIDI inference; Kong et al.'s released model scored with the
same protocol; error analysis, robustness and CPU speed benchmarks; the
Gradio demo. Tagged v1.0 (`run4_best.pt`).

**Results (single seeds then):** run4 92.7 / 77.5 note / note+offset F1
on MAESTRO v3 test; the GRU raised note+offset F1 from 59.1 to 76.5;
20 epochs gave nothing over 10.

---

## 2026-12-01 to 2026-12-18 -- Stage 1 stabilization, tuning study, v1.1

**Engineering:** run provenance in every checkpoint (commit, versions,
hardware); explicit 80 dB CQT floor; corrected the chunked-GRU inference
claim; a pedal still down at the end of a file now ends there; MIDI
files above 10 million ticks load; `results/` grouped by dataset and
experiment with an index.

**Seeds:** three seeds for run3, run4 and run5. run4 - run3 note+offset
F1: +1.0 [0.7, 1.4] on MAESTRO, +0.8 [0.0, 1.6] on SMD, so the harmonic
convolution claim stands. run5 (run4 + random +-30-cent CQT shifts) is
within 0.25 points of run4 on clean audio.

**Tuning:** on SMD detuned by -45 to +45 cents, run5 recovers 11.4 note
F1 at +35 cents over run4, and re-centring the CQT on an estimated tuning
keeps note F1 at 92.8-93.0 from -45 to +35. Real recordings (530 from
MAESTRO, MAPS, SMD, PianoVAM) all lie within 12 cents of A440. PianoVAM's
practice piano moved from about -3 to +11 cents between spring and
September 2024; correction adds 2.0 note+offset points for run4 on the
September sessions and nothing near A440. The switch-on point went from
15 cents (v1.1) to 8 cents after PianoVAM, which is therefore not an
independent test of it.

**Protocol findings:** the sustain-pedal cut-off moves SMD note+offset F1
by about 27 points for every system; a published SMD score for Kong et
al.'s model matches our cut-off 64, not the 21 its authors state
(unresolved). The 4 kHz low-pass "robustness" was a property of the
front end.

**Releases:** v1.1 (2026-12-09) with `run5_best.pt`, the tuning option in
`scripts/transcribe.py`, release notes in `docs/releases/v1.1.md`.
Literature check in `docs/literature_review.md`.

**Known gaps:** no velocity or pedal output; Kong et al.'s model leads by
5.1 note F1 on PianoVAM; no real recording beyond 12 cents; the
evaluation protocol is not yet frozen (Stage 2).

---

## 2026-12-20 -- Web demo deployed

The demo runs at https://huggingface.co/spaces/manny7142/piano-transcription
with the v1.1 package and `run5_best.pt` (15-cent switch-on point). Free
accounts can only host Gradio Spaces on ZeroGPU hardware, which supports
Python 3.10 or 3.12 and PyTorch 2.8 or later, so `space/README.md` now asks
for Python 3.12, `space/requirements.txt` takes the default PyTorch build,
and `transcribe` in `app.py` is wrapped in `spaces.GPU` when that package is
present (a no-op elsewhere). The model itself still runs on the CPU. Smoke
test: a 40 s solo piano excerpt gave 455 notes in 3.8 s, tuning estimated
at +7 cents (no correction).

## 2026-12-20 to 2027-01-01 -- Stage 2: evaluation protocol frozen

Test sets chosen: Studio MAESTRO test (primary) and MDS (secondary), both
checked without running any model (Kaggle sessions I and J). Every file is
present and paired; no audio-MIDI lag beyond the measuring method's own
offset. Model-free tuning estimates: Studio MAESTRO test is sharp (median
+9 cents, 111 of 177 recordings at +8 or more), MDS Disklavier audio is flat
(median -9 to -11 cents on random and MAEtest; the original audio of the
same MAEtest pieces is near A440). H6 is therefore testable and stays
confirmatory under the count rule fixed beforehand. `docs/protocol.md` was
frozen on 2027-01-01, with the Stage 3 configuration and the tuning handling
of reference systems defined. Literature check updated (section 8 of
`docs/literature_review.md`): reverberation is the augmentation most likely
to help beyond run5's pitch shift.

