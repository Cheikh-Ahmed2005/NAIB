"""
Generate Hassaniya speech using MMS-TTS (base or fine-tuned model).

Usage:
    python tts_mms.py --text speech.txt --output output.wav
    python tts_mms.py --text speech.txt --output output_finetuned.wav --model finetuned_model
"""

import argparse
import os
import sys
import numpy as np
import soundfile as sf
import torch
from transformers import VitsModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_MODEL = "facebook/mms-tts-ara"


def generate_speech(text: str, output_path: str = "output.wav", model_id: str = DEFAULT_MODEL):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Loading model: {model_id} ...")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = VitsModel.from_pretrained(model_id).to(device)
    model.eval()

    sentences = [s.strip() for s in text.replace("،", "،\n").split("\n") if s.strip()]
    print(f"Generating {len(sentences)} sentence(s)...")

    all_audio = []
    silence = np.zeros(int(0.3 * model.config.sampling_rate), dtype=np.float32)

    for i, sentence in enumerate(sentences):
        print(f"  [{i+1}/{len(sentences)}] {sentence[:60]}")
        inputs = tokenizer(sentence, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model(**inputs)
        audio = output.waveform[0].cpu().numpy().astype(np.float32)
        all_audio.append(audio)
        all_audio.append(silence)

    full_audio = np.concatenate(all_audio)
    sr = model.config.sampling_rate
    sf.write(output_path, full_audio, sr)

    duration = len(full_audio) / sr
    print(f"\nSaved: {output_path}")
    print(f"Duration: {duration:.1f}s  |  Sample rate: {sr}Hz")
    return output_path


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    parser = argparse.ArgumentParser()
    parser.add_argument("--text",   default="speech.txt")
    parser.add_argument("--output", default="output.wav")
    parser.add_argument("--model",  default=DEFAULT_MODEL, help="Base model or path to fine-tuned model")
    args = parser.parse_args()

    with open(args.text, "r", encoding="utf-8") as f:
        text = f.read().strip()

    generate_speech(text, args.output, args.model)
