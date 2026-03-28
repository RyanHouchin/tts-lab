# Local TTS Lab

Fully local text-to-speech on macOS. No API keys, no costs.

| Tool | Model | Size | Use for |
|------|-------|------|---------|
| `tts.py` | Kokoro 82M | 82M params | Fast, high-quality TTS with multiple voices |
| `fish_server.sh` + `clone_voice.py` | Fish Speech 1.5 | ~750MB | Voice cloning from reference audio |

---

## Quick Start

### 1. Basic TTS (Kokoro)

```bash
# Activate the venv
source venv/bin/activate

# Speak some text
python tts.py "Hello, this is a test."

# Choose a voice
python tts.py "Documentary narration feels different." --voice bm_george

# Paste a large block of text
python tts.py --interactive

# Read from file
python tts.py --file script.txt

# List all voices
python tts.py --list-voices

# Save without playing
python tts.py "Text here" --output narration.wav --no-play
```

**Available voices:**
```
af_heart    American female – warm, natural (default)
af_sky      American female – bright, clear
af_bella    American female – soft, gentle
af_nicole   American female – conversational
am_adam     American male – deep, authoritative
am_michael  American male – neutral, professional
bf_emma     British female – crisp, articulate
bf_isabella British female – warm, expressive
bm_george   British male – measured, documentary  ← great for docs
bm_lewis    British male – casual, friendly
```

---

### 2. Voice Cloning (Fish Speech)

**Step 1: Start the server** (leave this terminal open)
```bash
./fish_server.sh
```

**Step 2: Clone a voice** (new terminal)
```bash
source fish-venv/bin/activate

# One-shot: provide reference audio + transcript
python clone_voice.py "Text to speak in the cloned voice" \
    --ref-audio path/to/reference.wav \
    --ref-text "Exact words spoken in the reference audio"

# Save a voice profile to reuse later
python clone_voice.py --save-voice john \
    --ref-audio john_sample.wav \
    --ref-text "Hi, my name is John and I'm testing this system."

# Use a saved voice profile
python clone_voice.py "New text to say in John's voice" --voice-id john

# List saved voice profiles
python clone_voice.py --list-voices
```

**Reference audio tips:**
- 10–30 seconds of clean speech works best
- Quiet background, no music
- Include the exact transcript as `--ref-text`
- Supported formats: WAV, MP3, FLAC, M4A

---

## Project Structure

```
tts-lab/
├── tts.py              Main Kokoro TTS script
├── clone_voice.py      Fish Speech voice cloning client
├── fish_server.sh      Start the Fish Speech server
├── venv/               Kokoro Python environment
├── fish-venv/          Fish Speech Python environment
├── fish-speech/        Fish Speech source + model checkpoints
│   └── checkpoints/fish-speech-1.5/
├── voices/             Saved voice profiles
└── output_*.wav        Generated audio files
```

---

## Environment Details

- **Kokoro venv:** Python 3.10, `source venv/bin/activate`
- **Fish Speech venv:** Python 3.10, `source fish-venv/bin/activate`
- Fish Speech server runs on MPS (Apple Silicon GPU acceleration)
- Kokoro runs on CPU (fast enough for most use cases)

---

## Troubleshooting

**Kokoro: "no module named kokoro"**
→ Make sure you `source venv/bin/activate` first.

**Fish server: MPS errors**
→ Try `./fish_server.sh --device cpu` (slower but works everywhere).

**Fish server: port in use**
→ Try `./fish_server.sh --port 8081` and pass `--server http://localhost:8081` to `clone_voice.py`.

**clone_voice.py: server not running**
→ Start `./fish_server.sh` in a separate terminal first.
