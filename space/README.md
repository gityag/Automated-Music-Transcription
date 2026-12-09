---
title: Piano Transcription
emoji: 🎹
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Piano audio to MIDI with a 3.8M-parameter CNN
---

# Piano audio to MIDI

Upload a solo piano recording and get a piano roll, a MIDI file and a
sine-wave rendition of the transcribed notes.

The model is a compact log-CQT CNN with an onset head, a harmonic dilated
convolution and a per-pitch GRU (3.8M parameters), trained on MAESTRO v3 with
random ±30-cent detuning of its input (release v1.1, `run5_best.pt`). On the
MAESTRO v3 test set it reaches 92.8 note F1 and 77.3 note+offset F1 (mean of
three training seeds), and it runs about 70x faster than real time on a laptop
CPU. The app estimates the recording's tuning and corrects it when it is 15
cents or more from A440.

Code, evaluation and paper materials:
https://github.com/gityag/Automated-Music-Transcription
