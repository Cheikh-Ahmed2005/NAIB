"""
Prepare dataset using Whisper timestamps for precise audio/text alignment.
Runs Whisper to get segment boundaries, then cuts audio accordingly.

Usage: python prepare_data.py --audio reference_audio.wav
"""

import os
import sys
import argparse
import numpy as np
import soundfile as sf
import torch
import torchaudio
import whisper

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

TARGET_SR = 22050


def prepare(audio_path: str, output_dir: str = "dataset"):
    os.makedirs(output_dir, exist_ok=True)
    wavs_dir = os.path.join(output_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)

    # Load + resample audio for saving segments
    print(f"Loading audio: {audio_path}")
    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        waveform = torch.tensor(audio).unsqueeze(0)
        audio = torchaudio.transforms.Resample(sr, TARGET_SR)(waveform).squeeze(0).numpy()

    # Load audio at 16kHz for Whisper
    audio16, sr16 = sf.read(audio_path, dtype="float32")
    if audio16.ndim > 1:
        audio16 = audio16.mean(axis=1)
    if sr16 != 16000:
        waveform = torch.tensor(audio16).unsqueeze(0)
        audio16 = torchaudio.transforms.Resample(sr16, 16000)(waveform).squeeze(0).numpy()

    # Transcribe with Whisper to get timestamps
    print("Loading Whisper model for alignment...")
    model = whisper.load_model("small")
    print("Aligning segments...")
    result = model.transcribe(audio16, language="ar", word_timestamps=False, verbose=False)

    segments = result["segments"]
    print(f"Found {len(segments)} segments\n")

    metadata_rows = []
    for seg in segments:
        text = seg["text"].strip()
        if not text:
            continue
        t_start = seg["start"]
        t_end = seg["end"]
        dur = t_end - t_start
        if dur < 0.4:   # skip very short
            continue

        # Cut audio at segment boundaries
        s = int(t_start * TARGET_SR)
        e = int(t_end * TARGET_SR)
        chunk = audio[s:e]

        idx = len(metadata_rows)
        filename = f"seg_{idx:04d}"
        wav_path = os.path.join(wavs_dir, filename + ".wav")
        sf.write(wav_path, chunk, TARGET_SR)
        metadata_rows.append(f"{filename}|{text}|{text}")
        print(f"  [{idx:04d}] {dur:.2f}s | {text[:60]}")

    # Write metadata
    meta_path = os.path.join(output_dir, "metadata.csv")
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write("\n".join(metadata_rows) + "\n")

    # Also save full transcript
    with open("speech.txt", "w", encoding="utf-8") as f:
        for row in metadata_rows:
            f.write(row.split("|")[1] + "\n")

    print(f"\nDataset saved to '{output_dir}/'  ({len(metadata_rows)} segments)")
    print(f"Transcript updated: speech.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default="reference_audio.wav")
    parser.add_argument("--output", default="dataset")
    args = parser.parse_args()
    prepare(args.audio, args.output)
