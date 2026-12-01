---
title: Piano Transcription
emoji: 🎹
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: GRADIO_VERSION
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Piano audio to MIDI with a 3.8M-parameter CNN
---

# Piano audio to MIDI

Upload a solo piano recording and get a piano roll, a MIDI file and a
sine-wave rendition of the transcribed notes.

The model is a compact log-CQT CNN with an onset head and a per-pitch GRU
(3.8M parameters), trained on MAESTRO v3. On the MAESTRO v3 test set it
reaches 92.7 note F1 and 77.5 note+offset F1, and it runs about 70x faster
than real time on a laptop CPU.

Code, evaluation and paper materials:
https://github.com/gityag/Automated-Music-Transcription
