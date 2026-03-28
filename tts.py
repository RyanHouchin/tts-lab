#!/usr/bin/env python3
"""
Kokoro TTS - Local text-to-speech using the Kokoro 82M model.
Paste text and get audio output. No API costs, runs fully local.

Usage:
    python tts.py "Your text here"
    python tts.py "Your text here" --voice af_sky --output my_audio.wav
    python tts.py --list-voices
    python tts.py --interactive   (paste mode)
    python tts.py --file script.txt

Voices (American English 'a' prefix, British English 'b' prefix):
    af_heart, af_sky, af_bella, af_nicole  (American female)
    am_adam, am_michael                     (American male)
    bf_emma, bf_isabella                    (British female)
    bm_george, bm_lewis                     (British male)
"""

import argparse
import sys
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


VOICES = {
    # American English
    "af_heart":   "American female – warm, natural (default)",
    "af_sky":     "American female – bright, clear",
    "af_bella":   "American female – soft, gentle",
    "af_nicole":  "American female – conversational",
    "am_adam":    "American male – deep, authoritative",
    "am_michael": "American male – neutral, professional",
    # British English
    "bf_emma":    "British female – crisp, articulate",
    "bf_isabella":"British female – warm, expressive",
    "bm_george":  "British male – measured, documentary",
    "bm_lewis":   "British male – casual, friendly",
}

LANG_MAP = {
    "af_": "a", "am_": "a",
    "bf_": "b", "bm_": "b",
}


def get_lang(voice: str) -> str:
    for prefix, code in LANG_MAP.items():
        if voice.startswith(prefix):
            return code
    return "a"


def synthesize(text: str, voice: str = "af_heart", speed: float = 1.0) -> np.ndarray:
    from kokoro import KPipeline

    lang = get_lang(voice)
    pipeline = KPipeline(lang_code=lang)

    chunks = []
    for _, _, audio in pipeline(text, voice=voice, speed=speed):
        chunks.append(audio)

    if not chunks:
        raise RuntimeError("No audio generated — check your text and voice name.")

    return np.concatenate(chunks)


def play_audio(wav_path: str):
    """Play audio using macOS afplay."""
    subprocess.run(["afplay", wav_path], check=True)


def save_and_play(audio: np.ndarray, output_path: str, play: bool, sample_rate: int = 24000):
    sf.write(output_path, audio, sample_rate)
    print(f"Saved: {output_path}  ({len(audio)/sample_rate:.1f}s)")
    if play:
        print("Playing...")
        play_audio(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Kokoro TTS – local text-to-speech",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("text", nargs="?", help="Text to synthesize")
    parser.add_argument("--voice", "-v", default="af_heart", help="Voice name (default: af_heart)")
    parser.add_argument("--speed", "-s", type=float, default=1.0, help="Speed multiplier (default: 1.0)")
    parser.add_argument("--output", "-o", default=None, help="Output WAV file path")
    parser.add_argument("--no-play", action="store_true", help="Save only, don't play audio")
    parser.add_argument("--list-voices", action="store_true", help="List available voices")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Paste multi-line text (end with Ctrl+D)")
    parser.add_argument("--file", "-f", help="Read text from file")

    args = parser.parse_args()

    if args.list_voices:
        print("\nAvailable voices:\n")
        for name, desc in VOICES.items():
            marker = " *" if name == "af_heart" else ""
            print(f"  {name:<14} {desc}{marker}")
        print("\n* = default\n")
        return

    # Collect text
    if args.file:
        text = Path(args.file).read_text().strip()
        print(f"Loaded {len(text)} chars from {args.file}")
    elif args.interactive:
        print("Paste your text below. Press Ctrl+D when done.\n")
        try:
            text = sys.stdin.read().strip()
        except KeyboardInterrupt:
            print("\nCancelled.")
            return
    elif args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    else:
        parser.print_help()
        return

    if not text:
        print("Error: no text provided.")
        return

    # Determine output path
    if args.output:
        out_path = args.output
    else:
        # Auto-name based on first few words
        slug = "_".join(text.split()[:4])
        slug = "".join(c for c in slug if c.isalnum() or c == "_")[:30]
        out_path = f"output_{slug}.wav"

    print(f"Voice: {args.voice}  Speed: {args.speed}x")
    print(f"Text: {text[:80]}{'...' if len(text) > 80 else ''}")
    print("Synthesizing...")

    audio = synthesize(text, voice=args.voice, speed=args.speed)
    save_and_play(audio, out_path, play=not args.no_play)


if __name__ == "__main__":
    main()
