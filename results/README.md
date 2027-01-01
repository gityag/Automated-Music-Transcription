# Results index

Every number reported in the top-level README comes from a file here. Scores
are F1 in [0, 1] inside the JSON files (the README shows them in %), averaged
per piece, with per-piece values and bootstrap intervals alongside.

| Folder | What it holds | Made by |
|---|---|---|
| `maestro_test/` | MAESTRO v3 test scores for every run and seed (`model_maestro_test_<run>_ci.json`), Kong et al.'s checkpoint, and the error analysis | `evaluate_model.py`, `eval_kong.py`, `analyze_errors.py` |
| `smd/` | The same on SMD, plus the robustness table and simple baselines | `evaluate_model.py`, `eval_kong.py`, `robustness_table.py`, `run_baselines.py` |
| `seeds/` | Means and spreads over seeds, and seed-and-piece bootstrap differences between runs | `summarize_seeds.py` |
| `pedal/` | SMD note+offset F1 at sustain-pedal cut-offs 64, 40 and 21, for our models and Kong et al.'s | analysis cells; `save_kong_notes.py` |
| `pianovam/` | PianoVAM (106 solo practice recordings), with and without tuning correction, tuning by session date, effect of correction by subset, switch-on scan | `eval_external_set.py --midi-dir`, `summarize_external.py` |
| `maps/` | MAPS ENSTDkAm and ENSTDkCl, with and without tuning compensation, and paired differences | `eval_external_set.py` |
| `tuning/detune_sweep/` | SMD note F1 under synthetic detuning from −45 to +45 cents | `robustness.py` (`detune_<cents>c`) |
| `tuning/recentring_smd/` | The same sweep with no, oracle and estimated CQT re-centring | `tuning_compensation.py` |
| `tuning/maestro_*` | MAESTRO validation and test transcribed from audio, with and without re-centring (Kong et al.: with and without resampling) | `eval_external_set.py --maestro-csv` |
| `tuning/*.csv` | Tuning spread of every real set, paired effects on MAESTRO, F1 against tuning, and the switch-on threshold scan | analysis cells |
| `augmentation/` | Each Stage 3 augmentation applied to SMD excerpts in the feature domain and to the audio, compared (EQ, noise, simulated-room reverberation) | `validate_augmentation.py` |
| `test_sets/` | Model-free checks of the Stage 4 test sets (Studio MAESTRO test, MDS): archive contents, and each recording's audio-MIDI lag and tuning estimate, with per-subset summaries | `check_test_sets.py`, `prepare_test_sets.py` |
| `speed/` | CPU real-time factors | `benchmark_speed.py` |
| `runs/` | Config, training history and provenance record of each training run | `train.py` |

Raw Kaggle session archives and Kong et al.'s saved notes are kept under
`data/` (not in git).
