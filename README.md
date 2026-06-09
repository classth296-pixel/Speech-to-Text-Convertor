# 🎙️ Audio Transcriber

I built this small project to transcribe audio files using Facebook's Wav2Vec2 model — basically your notebook logic wrapped in a clean Streamlit UI so you don't have to run cells manually every time.

---

## What it does

Upload an audio file, click transcribe, get the text. That's it. Under the hood it's using the same `facebook/wav2vec2-base-960h` pipeline from the HuggingFace notebook — librosa loads the audio, resamples it to 16kHz, and the model does the rest.

---

## Files

```
project/
├── stream.py   # the Streamlit UI
├── transcriber.py         # model logic (extracted from the notebook)
└── README.md
```

---

## Setup

```bash
pip install streamlit transformers librosa torch
```

First run will download the model (~360 MB). After that it's cached locally.

---

## Running it

**Locally (VS Code or any terminal):**
```bash
streamlit run audio_transcriber.py
```
Opens at `http://localhost:8501`.

**On Google Colab:**
```python
!pip install streamlit pyngrok -q
from pyngrok import ngrok
import subprocess, time

subprocess.Popen(["streamlit", "run", "audio_transcriber.py", "--server.headless=true"])
time.sleep(3)
print(ngrok.connect(8501))  # click the printed link
```

**To run stream.p file:**

open terminal--- streamlit run stream.py
---

## Supported formats

WAV, MP3, M4A, OGG, FLAC

Works best with clear English speech. Long files (5+ min) will be slow depending on your machine.

---

## Stack

- `transformers` — Wav2Vec2 model
- `librosa` — audio loading & resampling
- `torch` — inference
- `streamlit` — UI
