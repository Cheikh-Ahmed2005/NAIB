"""
Fine-tune MMS-TTS on target voice using mel-spectrogram loss.
This forces the model to reproduce the exact timbre of the original voice.

Usage: python finetune_mms.py --dataset dataset/ --epochs 200
"""

import os
import sys
import argparse
import csv
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from pathlib import Path
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import VitsModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

MODEL_ID  = "facebook/mms-tts-ara"
TARGET_SR = 16000   # MMS output sample rate


# ── Mel spectrogram transform ──────────────────────────────────────────────────
def make_mel(sr: int = TARGET_SR):
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=80,
        f_min=0,
        f_max=8000,
    )

mel_transform = make_mel()


def audio_to_mel(waveform: torch.Tensor) -> torch.Tensor:
    """waveform: (T,) → mel: (1, n_mels, T')"""
    mel = mel_transform(waveform.unsqueeze(0))
    mel = torch.log(mel.clamp(min=1e-5))
    return mel


def load_segment_audio(wav_path: str, device) -> torch.Tensor:
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    wav = torch.tensor(audio)
    # Resample to MODEL output rate if needed
    if sr != TARGET_SR:
        wav = torchaudio.transforms.Resample(sr, TARGET_SR)(wav.unsqueeze(0)).squeeze(0)
    return wav.to(device)


def load_dataset(dataset_dir: str, tokenizer, device):
    samples = []
    meta_path = os.path.join(dataset_dir, "metadata.csv")
    wavs_dir  = os.path.join(dataset_dir, "wavs")
    with open(meta_path, "r", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="|"):
            if len(row) < 2:
                continue
            name, text = row[0], row[1]
            wav_path = os.path.join(wavs_dir, name + ".wav")
            if not os.path.exists(wav_path) or not text.strip():
                continue
            inputs = tokenizer(text.strip(), return_tensors="pt")
            samples.append({
                "input_ids":      inputs["input_ids"].squeeze(0).to(device),
                "attention_mask": inputs["attention_mask"].squeeze(0).to(device),
                "wav_path": wav_path,
                "text": text.strip(),
            })
    return samples


def mel_loss(gen_wav: torch.Tensor, ref_wav: torch.Tensor) -> torch.Tensor:
    """L1 loss on mel spectrograms — aligns lengths by truncating."""
    gen_mel = audio_to_mel(gen_wav.cpu()).squeeze(0)   # (n_mels, T1)
    ref_mel = audio_to_mel(ref_wav.cpu()).squeeze(0)   # (n_mels, T2)
    t = min(gen_mel.shape[-1], ref_mel.shape[-1])
    return F.l1_loss(gen_mel[..., :t], ref_mel[..., :t])


def finetune(dataset_dir: str, output_dir: str, epochs: int, lr: float):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")
    print(f"Loading base model: {MODEL_ID}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model     = VitsModel.from_pretrained(MODEL_ID).to(device)

    # Unfreeze only flow + text encoder, keep vocoder frozen (saves memory + time)
    frozen, trainable = 0, 0
    for name, param in model.named_parameters():
        if any(k in name for k in ["flow", "text_encoder", "encoder"]):
            param.requires_grad = True
            trainable += param.numel()
        else:
            param.requires_grad = False
            frozen += param.numel()

    print(f"Trainable params : {trainable:,}  |  Frozen : {frozen:,}")

    samples = load_dataset(dataset_dir, tokenizer, device)
    if not samples:
        print("ERROR: no samples found in", dataset_dir)
        return

    print(f"Dataset          : {len(samples)} segments\n")

    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    best_loss = float("inf")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for s in samples:
            ref_wav = load_segment_audio(s["wav_path"], device)

            optimizer.zero_grad()
            out = model(
                input_ids      = s["input_ids"].unsqueeze(0),
                attention_mask = s["attention_mask"].unsqueeze(0),
            )
            gen_wav = out.waveform[0]   # (T,)

            loss = mel_loss(gen_wav, ref_wav)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg = total_loss / len(samples)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:>4}/{epochs}  |  loss: {avg:.4f}  |  lr: {scheduler.get_last_lr()[0]:.2e}")

        if avg < best_loss:
            best_loss = avg
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    print(f"\nBest loss : {best_loss:.4f}")
    print(f"Model saved to : {output_dir}/")
    print("\nGenerate with fine-tuned voice:")
    print(f"  python tts_mms.py --text speech.txt --output output_finetuned.wav --model {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--output",  default="finetuned_model")
    parser.add_argument("--epochs",  type=int,   default=200)
    parser.add_argument("--lr",      type=float, default=2e-4)
    args = parser.parse_args()
    finetune(args.dataset, args.output, args.epochs, args.lr)
