"""
Step 3: Generate Hassaniya speech from text using fine-tuned (or zero-shot) XTTS v2

Zero-shot mode (no fine-tuning needed):
    python generate_speech.py --text speech.txt --reference_audio speech.wav --mode zero_shot

Fine-tuned model mode:
    python generate_speech.py --text speech.txt --reference_audio speech.wav --mode finetuned --model_dir output_model/
"""

import os
import argparse
from pathlib import Path
import torch
from TTS.api import TTS


def zero_shot_generate(text_path: str, reference_audio: str, output_path: str = "output.wav"):
    """
    Use XTTS v2 zero-shot voice cloning — no training required.
    The model clones the voice from the reference audio and reads the text.
    This is the fastest approach and often good enough for the challenge.
    """
    with open(text_path, "r", encoding="utf-8") as f:
        full_text = f.read().strip()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load XTTS v2 (downloads automatically on first run ~1.8GB)
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    print("Generating speech...")
    tts.tts_to_file(
        text=full_text,
        speaker_wav=reference_audio,
        language="ar",
        file_path=output_path,
        split_sentences=True,
    )
    print(f"Output saved to: {output_path}")


def finetuned_generate(text_path: str, reference_audio: str, model_dir: str, output_path: str = "output_finetuned.wav"):
    """
    Use fine-tuned XTTS v2 model for generation.
    """
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    with open(text_path, "r", encoding="utf-8") as f:
        full_text = f.read().strip()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    config = XttsConfig()
    config.load_json(os.path.join(model_dir, "config.json"))

    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=model_dir, eval=True)
    model.to(device)

    # Compute speaker embedding from reference audio
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=[reference_audio]
    )

    # Generate in chunks to handle long text
    sentences = [s.strip() for s in full_text.replace("،", "،\n").split("\n") if s.strip()]
    audio_chunks = []

    for sentence in sentences:
        if not sentence:
            continue
        out = model.inference(
            text=sentence,
            language="ar",
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=0.7,
        )
        audio_chunks.append(out["wav"])

    # Concatenate all chunks
    import numpy as np
    import soundfile as sf

    full_audio = np.concatenate(audio_chunks)
    sf.write(output_path, full_audio, 24000)
    print(f"Output saved to: {output_path}")
    duration = len(full_audio) / 24000
    print(f"Duration: {duration:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, help="Path to text file (Hassaniya Arabic)")
    parser.add_argument("--reference_audio", required=True, help="Path to reference audio (original speech clip)")
    parser.add_argument("--output", default="output.wav", help="Output WAV file path")
    parser.add_argument("--mode", choices=["zero_shot", "finetuned"], default="zero_shot")
    parser.add_argument("--model_dir", default="output_model/", help="Fine-tuned model directory (for finetuned mode)")
    args = parser.parse_args()

    if args.mode == "zero_shot":
        zero_shot_generate(args.text, args.reference_audio, args.output)
    else:
        finetuned_generate(args.text, args.reference_audio, args.model_dir, args.output)
