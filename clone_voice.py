#!/usr/bin/env python3
"""
Fish Speech Voice Cloner – synthesize speech in a cloned voice.

Requires the Fish Speech server to be running:
    ./fish_server.sh    (in another terminal)

Usage:
    # Clone a voice from reference audio
    python clone_voice.py "The text to speak" --ref-audio sample.wav --ref-text "what is said in sample.wav"

    # Use a saved voice profile
    python clone_voice.py "The text to speak" --voice-id my_voice

    # Save a voice profile for reuse
    python clone_voice.py --save-voice my_voice --ref-audio sample.wav --ref-text "transcript"

Voice cloning tips:
    - Reference audio: 10-30 seconds of clean speech
    - Reference text: exact transcript of the reference audio
    - Supported formats: WAV, MP3, FLAC, M4A
"""

import argparse
import base64
import json
import subprocess
import sys
import time
from pathlib import Path

FISH_SERVER = "http://127.0.0.1:8080"
VOICES_DIR = Path(__file__).parent / "voices"


def check_server() -> bool:
    """Check if Fish Speech server is running."""
    try:
        import urllib.request
        urllib.request.urlopen(f"{FISH_SERVER}/docs", timeout=2)
        return True
    except Exception:
        return False


def read_audio_b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def synthesize(
    text: str,
    ref_audio_path: str = None,
    ref_text: str = None,
    voice_id: str = None,
    output_path: str = None,
    play: bool = True,
    format: str = "wav",
) -> str:
    """Call Fish Speech server to synthesize speech."""
    import ormsgpack
    import urllib.request

    payload = {
        "text": text,
        "format": format,
        "streaming": False,
    }

    if voice_id:
        # Use saved voice profile
        voice_dir = VOICES_DIR / voice_id
        if not voice_dir.exists():
            print(f"Error: voice '{voice_id}' not found in {VOICES_DIR}")
            print("Save a voice first with: --save-voice")
            sys.exit(1)
        meta = json.loads((voice_dir / "meta.json").read_text())
        payload["references"] = [{
            "audio": read_audio_b64(voice_dir / meta["audio_file"]),
            "text": meta["ref_text"],
        }]
    elif ref_audio_path:
        payload["references"] = [{
            "audio": read_audio_b64(ref_audio_path),
            "text": ref_text or "",
        }]

    data = ormsgpack.packb(payload, option=ormsgpack.OPT_SERIALIZE_PYDANTIC)

    req = urllib.request.Request(
        f"{FISH_SERVER}/v1/tts",
        data=data,
        headers={"Content-Type": "application/msgpack"},
        method="POST",
    )

    print("Sending to Fish Speech server...")
    with urllib.request.urlopen(req, timeout=120) as resp:
        audio_bytes = resp.read()

    # Determine output path
    if output_path is None:
        slug = "_".join(text.split()[:4])
        slug = "".join(c for c in slug if c.isalnum() or c == "_")[:30]
        output_path = f"clone_{slug}.{format}"

    Path(output_path).write_bytes(audio_bytes)
    print(f"Saved: {output_path}")

    if play:
        print("Playing...")
        subprocess.run(["afplay", output_path], check=True)

    return output_path


def save_voice(voice_id: str, ref_audio_path: str, ref_text: str):
    """Save a voice profile for reuse."""
    import shutil

    VOICES_DIR.mkdir(exist_ok=True)
    voice_dir = VOICES_DIR / voice_id
    voice_dir.mkdir(exist_ok=True)

    # Copy reference audio
    src = Path(ref_audio_path)
    dst = voice_dir / src.name
    shutil.copy2(src, dst)

    meta = {
        "audio_file": src.name,
        "ref_text": ref_text,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (voice_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Voice '{voice_id}' saved to {voice_dir}")


def list_voices():
    if not VOICES_DIR.exists() or not any(VOICES_DIR.iterdir()):
        print("No saved voice profiles yet.")
        print("Save one with: python clone_voice.py --save-voice myvoice --ref-audio audio.wav --ref-text 'transcript'")
        return
    print("\nSaved voice profiles:\n")
    for d in sorted(VOICES_DIR.iterdir()):
        if d.is_dir():
            meta_file = d / "meta.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text())
                print(f"  {d.name}")
                print(f"    Created: {meta.get('created', 'unknown')}")
                print(f"    Audio:   {meta.get('audio_file', '?')}")
                print(f"    Text:    {meta.get('ref_text', '')[:60]}...")
                print()


def main():
    parser = argparse.ArgumentParser(
        description="Fish Speech voice cloner (requires server running)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("text", nargs="?", help="Text to synthesize")
    parser.add_argument("--ref-audio", "-a", help="Reference audio file for voice cloning")
    parser.add_argument("--ref-text", "-t", help="Transcript of the reference audio")
    parser.add_argument("--voice-id", "-v", help="Use a saved voice profile")
    parser.add_argument("--output", "-o", help="Output file path")
    parser.add_argument("--no-play", action="store_true", help="Don't auto-play after generating")
    parser.add_argument("--save-voice", help="Save voice profile with this name (use with --ref-audio)")
    parser.add_argument("--list-voices", action="store_true", help="List saved voice profiles")
    parser.add_argument("--server", default=FISH_SERVER, help=f"Server URL (default: {FISH_SERVER})")

    args = parser.parse_args()

    if args.list_voices:
        list_voices()
        return

    if args.save_voice:
        if not args.ref_audio:
            print("Error: --save-voice requires --ref-audio")
            sys.exit(1)
        ref_text = args.ref_text or ""
        save_voice(args.save_voice, args.ref_audio, ref_text)
        return

    if not args.text:
        parser.print_help()
        return

    # Check server
    global FISH_SERVER
    FISH_SERVER = args.server

    if not check_server():
        print("Fish Speech server is not running.")
        print("Start it with:  ./fish_server.sh")
        print("Then try again.")
        sys.exit(1)

    if not args.ref_audio and not args.voice_id:
        print("Note: No reference audio provided. Using default Fish Speech voice.")

    synthesize(
        text=args.text,
        ref_audio_path=args.ref_audio,
        ref_text=args.ref_text,
        voice_id=args.voice_id,
        output_path=args.output,
        play=not args.no_play,
    )


if __name__ == "__main__":
    main()
