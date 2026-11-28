"""
Extract audio from MP4 and prepare it as reference WAV.
Usage: python extract_audio.py
"""

import subprocess
import imageio_ffmpeg
import os

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
INPUT  = "WhatsApp Video 2026-11-27 at 23.22.44.mp4"
OUTPUT = "reference_audio.wav"

def extract(input_path, output_path, sample_rate=22050):
    cmd = [
        FFMPEG, "-y",
        "-i", input_path,
        "-vn",                        # no video
        "-acodec", "pcm_s16le",       # WAV PCM
        "-ar", str(sample_rate),      # sample rate
        "-ac", "1",                   # mono
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("Error:", result.stderr)
        return False
    size_mb = os.path.getsize(output_path) / 1e6
    print(f"Extracted: {output_path} ({size_mb:.1f} MB)")
    return True

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    extract(INPUT, OUTPUT)
