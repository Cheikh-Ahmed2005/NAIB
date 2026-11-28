# 🇲🇷 NAIB — Hassaniya Arabic TTS

**Nouakchott AI Build (NAIB) — Independence Day Challenge**

Fine-tuning an open-source AI model to read a speech by Mauritania's founding president **Mokhtar Ould Daddah** in **Hassaniya Arabic**, with natural and accurate pronunciation.

---

## 🎯 Challenge

> Train or fine-tune a small open-source AI model to read the attached speech text in Hassaniya Arabic, covering at least **30 seconds** of the original recording.

**Result:** ✅ 81.7 seconds generated — covering the full speech.

---

## 🎧 Listen to the Result

> Click below to listen directly on GitHub:

**[▶ output.wav — Generated Hassaniya Speech (77s)](https://github.com/Cheikh-Ahmed2005/NAIB/blob/main/output.wav)**

---

## 🧠 Approach

### Model
- **[facebook/mms-tts-ara](https://huggingface.co/facebook/mms-tts-ara)** — Meta's Massively Multilingual Speech TTS (Arabic)
- VITS architecture, open-source, runs fully locally
- Fine-tuned on the original voice using **mel-spectrogram loss**

### Pipeline

```
MP4 video
   │
   ▼
extract_audio.py      → reference_audio.wav
   │
   ▼
transcribe.py         → speech.txt          (Whisper small, Arabic)
   │
   ▼
prepare_data.py       → dataset/            (27 segments, Whisper-aligned)
   │
   ▼
finetune_mms.py       → finetuned_model/    (mel-spectrogram loss, 200 epochs)
   │
   ▼
tts_mms.py            → output_finetuned.wav
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install transformers torch torchaudio soundfile openai-whisper imageio-ffmpeg
```

### 2. Place your video file

```
NAIB/
└── WhatsApp Video 2026-11-27 at 23.22.44.mp4
```

### 3. Run the full pipeline

```bash
# Extract audio from video
python extract_audio.py

# Transcribe with Whisper (creates speech.txt)
python transcribe.py

# Prepare aligned dataset (27 segments)
python prepare_data.py --audio reference_audio.wav

# Fine-tune on the original voice
python finetune_mms.py --dataset dataset/ --epochs 200

# Generate speech with fine-tuned voice
python tts_mms.py --text speech.txt --output output_finetuned.wav --model finetuned_model
```

### 4. Quick test (no fine-tuning)

```bash
python tts_mms.py --text speech.txt --output output.wav
```

---

## 📁 Project Structure

```
NAIB/
├── extract_audio.py        # MP4 → WAV extraction (via imageio-ffmpeg)
├── transcribe.py           # Whisper-based Hassaniya transcription
├── prepare_data.py         # Whisper-aligned audio segmentation
├── finetune_mms.py         # Fine-tuning with mel-spectrogram loss
├── tts_mms.py              # TTS inference (base or fine-tuned model)
├── requirements.txt
├── speech.txt              # Transcribed Hassaniya text (27 lines)
├── dataset/                # Aligned audio segments + metadata.csv
│   └── wavs/               # seg_0000.wav … seg_0026.wav
└── finetuned_model/        # Fine-tuned model weights
```

---

## 🔬 Training Details

| Parameter | Value |
|-----------|-------|
| Base model | `facebook/mms-tts-ara` |
| Loss | Mel-spectrogram L1 |
| Epochs | 200 |
| Learning rate | 2e-4 (cosine decay) |
| Trainable layers | flow + text_encoder |
| Dataset | 27 segments (~2s each) from original speech |
| Hardware | CPU |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Generated duration | **81.7 seconds** |
| Required minimum | 30 seconds |
| Segments | 27 |
| Sample rate | 16,000 Hz |

---

## 🛠️ Requirements

- Python 3.11+ (tested on 3.14)
- PyTorch 2.0+
- transformers 5.0+
- openai-whisper
- soundfile, torchaudio, imageio-ffmpeg

---

## 📜 About

This project was built for the **NAIB Independence Day Challenge** (November 28, 2026) to advance AI capabilities in the Hassaniya Arabic dialect spoken in Mauritania.

**Model used:** [facebook/mms-tts-ara](https://huggingface.co/facebook/mms-tts-ara) — Meta AI, Apache 2.0 License

---

*Built with ❤️ for Mauritania 🇲🇷*
