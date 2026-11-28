"""
Transcribe Hassaniya Arabic audio using OpenAI Whisper (open-source).
Saves result to speech.txt (one sentence per line).

Usage: python transcribe.py
"""

import os
import sys
import numpy as np
import soundfile as sf
import whisper

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding="utf-8")

os.chdir(os.path.dirname(os.path.abspath(__file__)))

AUDIO_FILE = "reference_audio.wav"
OUTPUT_TXT = "speech.txt"
MODEL_SIZE = "small"    # small (~244MB) / medium / large

print(f"Loading Whisper '{MODEL_SIZE}' model...")
model = whisper.load_model(MODEL_SIZE)

# Load audio as numpy array to bypass ffmpeg dependency
print(f"Loading audio: {AUDIO_FILE}")
audio_data, sample_rate = sf.read(AUDIO_FILE, dtype="float32")
if audio_data.ndim > 1:
    audio_data = audio_data.mean(axis=1)  # stereo -> mono
# Resample to 16000 Hz (required by Whisper)
if sample_rate != 16000:
    import torch, torchaudio
    waveform = torch.tensor(audio_data).unsqueeze(0)
    resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
    audio_data = resampler(waveform).squeeze(0).numpy()

print(f"Transcribing: {AUDIO_FILE}")
result = model.transcribe(
    audio_data,
    language="ar",        # Arabic (closest to Hassaniya)
    task="transcribe",
    word_timestamps=True,
    verbose=False,
)

# Save full text
full_text = result["text"].strip()
print("\n--- Transcription ---")
print(full_text)
print("---------------------\n")

# Save one segment per line
with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    for seg in result["segments"]:
        line = seg["text"].strip()
        if line:
            f.write(line + "\n")

print(f"Saved to: {OUTPUT_TXT}")
print(f"Segments: {len(result['segments'])}")
duration = result["segments"][-1]["end"] if result["segments"] else 0
print(f"Duration covered: {duration:.1f}s")