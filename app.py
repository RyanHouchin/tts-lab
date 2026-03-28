#!/usr/bin/env python3
"""TTS Lab — FastAPI web UI for Kokoro TTS + Fish Speech voice cloning."""

import atexit
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse

# ── Paths ────────────────────────────────────────────────────────────────────

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(APP_DIR, "output")
VOICES_DIR = os.path.join(APP_DIR, "voices")
FISH_DIR = os.path.join(APP_DIR, "fish-speech")
FISH_VENV_PYTHON = os.path.join(APP_DIR, "fish-venv", "bin", "python3")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(VOICES_DIR, exist_ok=True)

FISH_SERVER = "http://127.0.0.1:8080"
_fish_process = None

# ── Kokoro Voices ────────────────────────────────────────────────────────────

VOICES = [
    {"label": "George — British male, documentary", "key": "bm_george"},
    {"label": "Lewis — British male, casual",       "key": "bm_lewis"},
    {"label": "Emma — British female, crisp",       "key": "bf_emma"},
    {"label": "Isabella — British female, warm",    "key": "bf_isabella"},
    {"label": "Adam — American male, deep",         "key": "am_adam"},
    {"label": "Michael — American male, neutral",   "key": "am_michael"},
    {"label": "Heart — American female, warm",      "key": "af_heart"},
    {"label": "Sky — American female, bright",      "key": "af_sky"},
    {"label": "Bella — American female, soft",      "key": "af_bella"},
    {"label": "Nicole — American female, casual",   "key": "af_nicole"},
]

LANG_MAP = {"af_": "a", "am_": "a", "bf_": "b", "bm_": "b"}
_pipeline_cache: dict = {}


def _get_pipeline(voice_key: str):
    lang = next((v for k, v in LANG_MAP.items() if voice_key.startswith(k)), "a")
    if lang not in _pipeline_cache:
        from kokoro import KPipeline
        _pipeline_cache[lang] = KPipeline(lang_code=lang)
    return _pipeline_cache[lang]


# ── Fish Speech ──────────────────────────────────────────────────────────────

def _fish_running() -> bool:
    try:
        urllib.request.urlopen(f"{FISH_SERVER}/", timeout=2)
        return True
    except Exception:
        return False


def _start_fish_server():
    global _fish_process
    if _fish_running():
        return True
    if _fish_process and _fish_process.poll() is None:
        for _ in range(30):
            if _fish_running():
                return True
            time.sleep(1)
        return _fish_running()
    if not os.path.isfile(FISH_VENV_PYTHON):
        return False
    _fish_process = subprocess.Popen(
        [
            FISH_VENV_PYTHON, "-m", "tools.api_server",
            "--device", "mps",
            "--llama-checkpoint-path", "checkpoints/fish-speech-1.5",
            "--decoder-checkpoint-path", "checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth",
        ],
        cwd=FISH_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        if _fish_running():
            return True
        if _fish_process.poll() is not None:
            return False
        time.sleep(1)
    return _fish_running()


def _kill_fish_server():
    global _fish_process
    if _fish_process and _fish_process.poll() is None:
        _fish_process.terminate()
        try:
            _fish_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _fish_process.kill()


atexit.register(_kill_fish_server)


def _to_wav(src_path: str) -> str:
    """Convert any audio file to WAV using ffmpeg. Returns path to WAV file."""
    if src_path.lower().endswith(".wav"):
        return src_path
    dst = os.path.splitext(src_path)[0] + ".wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", src_path, "-ar", "44100", "-ac", "1", dst],
        capture_output=True, check=True,
    )
    return dst


# ── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


@app.get("/api/voices")
async def get_voices():
    return VOICES


@app.post("/api/generate")
async def api_generate(
    text: str = Form(...),
    voice: str = Form("bm_george"),
    speed: float = Form(1.0),
):
    text = text.strip()
    if not text:
        raise HTTPException(400, "No text provided")

    pipeline = _get_pipeline(voice)
    chunks = []
    for _, _, audio in pipeline(text, voice=voice, speed=speed):
        if audio is not None and len(audio) > 0:
            chunks.append(audio)

    if not chunks:
        raise HTTPException(500, "No audio generated")

    combined = np.concatenate(chunks)
    filename = f"tts_{uuid.uuid4().hex[:8]}.wav"
    out_path = os.path.join(OUTPUT_DIR, filename)
    sf.write(out_path, combined, 24000)
    return {"file": filename}


@app.get("/api/audio/{filename}")
async def get_audio(filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(404)
    return FileResponse(path, media_type="audio/wav", filename=filename)


@app.post("/api/clone")
async def api_clone(
    text: str = Form(...),
    ref_transcript: str = Form(""),
    ref_audio: UploadFile = File(...),
):
    text = text.strip()
    if not text:
        raise HTTPException(400, "No text provided")

    if not _fish_running():
        if not _start_fish_server():
            raise HTTPException(500, "Could not start voice cloning server")

    import ormsgpack

    audio_bytes = await ref_audio.read()
    payload = {
        "text": text,
        "format": "wav",
        "streaming": False,
        "references": [{
            "audio": base64.b64encode(audio_bytes).decode(),
            "text": ref_transcript.strip(),
        }],
    }
    data = ormsgpack.packb(payload)
    req = urllib.request.Request(
        f"{FISH_SERVER}/v1/tts",
        data=data,
        headers={"Content-Type": "application/msgpack"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result_bytes = resp.read()

    filename = f"clone_{uuid.uuid4().hex[:8]}.wav"
    out_path = os.path.join(OUTPUT_DIR, filename)
    with open(out_path, "wb") as f:
        f.write(result_bytes)
    return {"file": filename}


@app.get("/api/saved-voices")
async def get_saved_voices():
    voices = []
    if os.path.isdir(VOICES_DIR):
        for d in sorted(os.listdir(VOICES_DIR)):
            meta_path = os.path.join(VOICES_DIR, d, "meta.json")
            if os.path.isfile(meta_path):
                voices.append(d)
    return voices


@app.post("/api/save-voice")
async def save_voice(
    name: str = Form(...),
    ref_transcript: str = Form(""),
    ref_audio: UploadFile = File(...),
):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Name required")
    voice_dir = os.path.join(VOICES_DIR, name)
    os.makedirs(voice_dir, exist_ok=True)
    audio_bytes = await ref_audio.read()
    ext = os.path.splitext(ref_audio.filename or "ref.wav")[1] or ".wav"
    raw_path = os.path.join(voice_dir, f"reference_raw{ext}")
    with open(raw_path, "wb") as f:
        f.write(audio_bytes)
    # Convert to WAV for Fish Speech compatibility
    wav_path = _to_wav(raw_path)
    wav_name = os.path.basename(wav_path)
    meta = {
        "audio_file": wav_name,
        "ref_text": ref_transcript.strip(),
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    with open(os.path.join(voice_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return {"status": "ok", "name": name}


@app.post("/api/clone-saved")
async def clone_saved(
    text: str = Form(...),
    voice_name: str = Form(...),
):
    text = text.strip()
    if not text:
        raise HTTPException(400, "No text")
    meta_path = os.path.join(VOICES_DIR, voice_name, "meta.json")
    if not os.path.isfile(meta_path):
        raise HTTPException(404, f"Voice '{voice_name}' not found")
    with open(meta_path) as f:
        meta = json.load(f)
    audio_path = os.path.join(VOICES_DIR, voice_name, meta["audio_file"])
    ref_text = meta.get("ref_text", "")

    if not _fish_running():
        if not _start_fish_server():
            raise HTTPException(500, "Could not start voice cloning server")

    import ormsgpack

    audio_bytes = open(audio_path, "rb").read()
    payload = {
        "text": text,
        "format": "wav",
        "streaming": False,
        "references": [{
            "audio": base64.b64encode(audio_bytes).decode(),
            "text": ref_text,
        }],
    }
    data = ormsgpack.packb(payload)
    req = urllib.request.Request(
        f"{FISH_SERVER}/v1/tts",
        data=data,
        headers={"Content-Type": "application/msgpack"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result_bytes = resp.read()

    filename = f"clone_{uuid.uuid4().hex[:8]}.wav"
    out_path = os.path.join(OUTPUT_DIR, filename)
    with open(out_path, "wb") as f:
        f.write(result_bytes)
    return {"file": filename}


# ── HTML Page ────────────────────────────────────────────────────────────────

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TTS Lab</title>
<style>
  :root {
    --bg: #0f1117; --surface: #1a1b26; --border: #2a2b3d;
    --text: #e1e2e8; --muted: #7a7b8e; --primary: #7c6cf0;
    --primary-hover: #9389f5; --danger: #f06c6c; --success: #6cf0a5;
    --radius: 12px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text);
    min-height: 100vh; padding: 24px;
  }
  h1 { font-size: 2rem; font-weight: 700; margin-bottom: 4px; }
  .subtitle { color: var(--muted); margin-bottom: 24px; font-size: 0.95rem; }
  .tabs {
    display: flex; gap: 0; border-bottom: 2px solid var(--border);
    margin-bottom: 24px;
  }
  .tab {
    padding: 10px 24px; cursor: pointer; color: var(--muted);
    border-bottom: 2px solid transparent; margin-bottom: -2px;
    font-weight: 500; font-size: 0.95rem; transition: all 0.2s;
  }
  .tab:hover { color: var(--text); }
  .tab.active { color: var(--primary); border-bottom-color: var(--primary); }
  .panel { display: none; }
  .panel.active { display: block; }
  .row { display: flex; gap: 20px; }
  .col { flex: 1; min-width: 0; }
  .col-side { flex: 0 0 280px; }
  label {
    display: block; font-size: 0.85rem; color: var(--muted);
    margin-bottom: 6px; font-weight: 500;
  }
  textarea, select, input[type="text"] {
    width: 100%; padding: 12px 14px; background: var(--surface);
    border: 1px solid var(--border); border-radius: var(--radius);
    color: var(--text); font-size: 0.95rem; font-family: inherit;
    resize: vertical; outline: none; transition: border 0.2s;
  }
  textarea:focus, select:focus, input:focus { border-color: var(--primary); }
  textarea { min-height: 280px; }
  textarea.sm { min-height: 120px; }
  select { cursor: pointer; appearance: auto; }
  .slider-row { display: flex; align-items: center; gap: 10px; }
  input[type="range"] {
    flex: 1; accent-color: var(--primary); height: 6px;
    -webkit-appearance: none; background: var(--border); border-radius: 3px;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none; width: 18px; height: 18px;
    border-radius: 50%; background: var(--primary); cursor: pointer;
  }
  .speed-val { font-size: 0.9rem; color: var(--muted); min-width: 36px; }
  .btn {
    display: inline-flex; align-items: center; justify-content: center;
    padding: 14px 28px; border: none; border-radius: var(--radius);
    font-size: 1.05rem; font-weight: 600; cursor: pointer;
    transition: background 0.2s, transform 0.1s; width: 100%;
    margin-top: 16px;
  }
  .btn:active { transform: scale(0.98); }
  .btn-primary { background: var(--primary); color: #fff; }
  .btn-primary:hover { background: var(--primary-hover); }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-sm {
    padding: 8px 16px; font-size: 0.85rem; width: auto; margin-top: 8px;
  }
  .audio-box {
    margin-top: 20px; padding: 16px; background: var(--surface);
    border-radius: var(--radius); border: 1px solid var(--border);
    display: none;
  }
  .audio-box.show { display: block; }
  .audio-box audio { width: 100%; margin-bottom: 10px; }
  .audio-box .dl-row { display: flex; gap: 10px; align-items: center; }
  .audio-box a {
    color: var(--primary); text-decoration: none; font-size: 0.9rem;
    font-weight: 500;
  }
  .audio-box a:hover { text-decoration: underline; }
  .status {
    margin-top: 12px; font-size: 0.85rem; color: var(--muted);
    min-height: 20px;
  }
  .status.error { color: var(--danger); }
  .status.ok { color: var(--success); }
  .info-block {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 16px; margin-bottom: 16px;
    font-size: 0.9rem; line-height: 1.5; color: var(--muted);
  }
  .divider { border-top: 1px solid var(--border); margin: 28px 0; }
  @media (max-width: 700px) {
    .row { flex-direction: column; }
    .col-side { flex: 1; }
  }
</style>
</head>
<body>

<h1>TTS Lab</h1>
<p class="subtitle">Local text-to-speech + voice cloning. No cloud, no cost.</p>

<div class="tabs">
  <div class="tab active" data-tab="tts">Text to Speech</div>
  <div class="tab" data-tab="clone">Voice Cloning</div>
</div>

<!-- ── Tab 1: Text to Speech ── -->
<div id="tts" class="panel active">
  <div class="row">
    <div class="col">
      <label for="tts-text">Text</label>
      <textarea id="tts-text" placeholder="Paste or type your text here..."></textarea>
    </div>
    <div class="col-side">
      <label for="tts-voice">Voice</label>
      <select id="tts-voice"></select>

      <label for="tts-speed" style="margin-top:16px">Speed</label>
      <div class="slider-row">
        <input type="range" id="tts-speed" min="0.5" max="2.0" step="0.05" value="1.0">
        <span class="speed-val" id="speed-val">1.0x</span>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:var(--muted);margin-top:2px">
        <span>0.5x slow</span><span>2.0x fast</span>
      </div>

      <button class="btn btn-primary" id="tts-btn" onclick="generateTTS()">Generate</button>
    </div>
  </div>

  <div class="audio-box" id="tts-audio-box">
    <audio id="tts-audio" controls></audio>
    <div class="dl-row">
      <a id="tts-download" href="#" download>Download WAV</a>
    </div>
  </div>
  <div class="status" id="tts-status"></div>
</div>

<!-- ── Tab 2: Voice Cloning ── -->
<div id="clone" class="panel">

  <!-- ── Section A: Create a voice clone ── -->
  <h2 style="font-size:1.3rem;margin-bottom:4px">Create a Voice Clone</h2>
  <p style="color:var(--muted);font-size:0.9rem;margin-bottom:16px">
    Upload 10–30 sec of someone speaking clearly, type what they said, name it, and save.
    <em>The engine auto-starts the first time (~30 sec warmup).</em>
  </p>

  <div class="row" style="margin-bottom:12px">
    <div class="col">
      <label>Reference audio</label>
      <input type="file" id="clone-audio" accept="audio/*" style="font-size:0.9rem">
    </div>
    <div class="col">
      <label for="clone-transcript">What they're saying in the clip (optional, helps accuracy)</label>
      <input type="text" id="clone-transcript" placeholder="Type the words spoken in the clip...">
    </div>
  </div>

  <div class="row" style="align-items:flex-end">
    <div class="col" style="flex:1">
      <label for="save-name">Voice name</label>
      <input type="text" id="save-name" placeholder="e.g. Ryan, Mom, Narrator...">
    </div>
    <div style="flex:0 0 auto;padding-bottom:1px">
      <button class="btn btn-primary" style="margin-top:0;padding:12px 32px" onclick="saveVoice()">Save Voice</button>
    </div>
  </div>
  <div class="status" id="save-status"></div>

  <div class="divider"></div>

  <!-- ── Section B: Use a saved clone ── -->
  <h2 style="font-size:1.3rem;margin-bottom:4px">Speak with a Cloned Voice</h2>
  <p style="color:var(--muted);font-size:0.9rem;margin-bottom:16px">
    Pick a saved voice, type what you want it to say, and hit generate.
  </p>

  <div class="row" style="margin-bottom:12px">
    <div class="col" style="flex:0 0 300px">
      <label for="saved-voice-dd">Voice</label>
      <select id="saved-voice-dd"><option value="">— select a saved voice —</option></select>
    </div>
    <div style="flex:0 0 auto;align-self:flex-end;padding-bottom:1px">
      <button class="btn btn-sm" style="margin-top:0;background:var(--surface);border:1px solid var(--border);color:var(--muted);padding:10px 16px" onclick="refreshSaved()">Refresh</button>
    </div>
  </div>

  <label for="clone-text">Text to speak</label>
  <textarea id="clone-text" class="sm" placeholder="Type what you want the cloned voice to say..."></textarea>

  <button class="btn btn-primary" id="clone-btn" onclick="cloneWithSaved()" style="max-width:400px">Generate</button>

  <div class="audio-box" id="saved-audio-box">
    <audio id="saved-audio-player" controls></audio>
    <div class="dl-row"><a id="saved-download" href="#" download>Download WAV</a></div>
  </div>
  <div class="status" id="saved-status"></div>
</div>

<script>
// ── Tabs ──
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById(tab.dataset.tab).classList.add('active');
  });
});

// ── Speed slider ──
const speedSlider = document.getElementById('tts-speed');
const speedVal = document.getElementById('speed-val');
speedSlider.addEventListener('input', () => {
  speedVal.textContent = parseFloat(speedSlider.value).toFixed(2) + 'x';
});

// ── Load voices ──
fetch('/api/voices').then(r => r.json()).then(voices => {
  const sel = document.getElementById('tts-voice');
  voices.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v.key; opt.textContent = v.label;
    sel.appendChild(opt);
  });
});

// ── TTS Generate ──
async function generateTTS() {
  const text = document.getElementById('tts-text').value.trim();
  if (!text) { setStatus('tts-status', 'Please enter some text.', 'error'); return; }

  const btn = document.getElementById('tts-btn');
  btn.disabled = true; btn.textContent = 'Generating...';
  setStatus('tts-status', 'Generating audio...', '');

  const form = new FormData();
  form.append('text', text);
  form.append('voice', document.getElementById('tts-voice').value);
  form.append('speed', speedSlider.value);

  try {
    const res = await fetch('/api/generate', { method: 'POST', body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const data = await res.json();
    showAudio('tts', data.file);
    setStatus('tts-status', 'Done! Press play to listen.', 'ok');
  } catch (e) {
    setStatus('tts-status', 'Error: ' + e.message, 'error');
  }
  btn.disabled = false; btn.textContent = 'Generate';
}

// ── Save voice ──
async function saveVoice() {
  const name = document.getElementById('save-name').value.trim();
  const fileInput = document.getElementById('clone-audio');
  if (!name) { setStatus('save-status', 'Enter a name.', 'error'); return; }
  if (!fileInput.files.length) { setStatus('save-status', 'Upload audio first.', 'error'); return; }

  const form = new FormData();
  form.append('name', name);
  form.append('ref_transcript', document.getElementById('clone-transcript').value);
  form.append('ref_audio', fileInput.files[0]);

  try {
    const res = await fetch('/api/save-voice', { method: 'POST', body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    setStatus('save-status', `Voice "${name}" saved!`, 'ok');
    refreshSaved();
  } catch (e) {
    setStatus('save-status', 'Error: ' + e.message, 'error');
  }
}

// ── Refresh saved voices ──
async function refreshSaved() {
  const res = await fetch('/api/saved-voices');
  const voices = await res.json();
  const dd = document.getElementById('saved-voice-dd');
  dd.innerHTML = '<option value="">— select a saved voice —</option>';
  voices.forEach(v => {
    const opt = document.createElement('option');
    opt.value = v; opt.textContent = v;
    dd.appendChild(opt);
  });
}

// ── Clone with saved voice ──
async function cloneWithSaved() {
  const text = document.getElementById('clone-text').value.trim();
  const voice = document.getElementById('saved-voice-dd').value;
  if (!text) { setStatus('saved-status', 'Enter text first.', 'error'); return; }
  if (!voice) { setStatus('saved-status', 'Select a saved voice.', 'error'); return; }

  const btn = document.getElementById('clone-btn');
  btn.disabled = true; btn.textContent = 'Generating...';
  setStatus('saved-status', 'Starting engine (may take ~30s first time)...', '');
  const form = new FormData();
  form.append('text', text);
  form.append('voice_name', voice);

  try {
    const res = await fetch('/api/clone-saved', { method: 'POST', body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const data = await res.json();
    showAudio('saved', data.file);
    setStatus('saved-status', 'Done!', 'ok');
  } catch (e) {
    setStatus('saved-status', 'Error: ' + e.message, 'error');
  }
  btn.disabled = false; btn.textContent = 'Generate';
}

// ── Helpers ──
function showAudio(prefix, filename) {
  const url = '/api/audio/' + filename;
  const box = document.getElementById(prefix + '-audio-box');
  const audio = box.querySelector('audio');
  const dl = box.querySelector('a');
  audio.src = url;
  dl.href = url;
  dl.download = filename;
  box.classList.add('show');
  audio.play();
}

function setStatus(id, msg, cls) {
  const el = document.getElementById(id);
  el.textContent = msg;
  el.className = 'status' + (cls ? ' ' + cls : '');
}

// ── Init ──
refreshSaved();
</script>
</body>
</html>"""

# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import webbrowser, threading

    def _open_browser():
        time.sleep(1.5)
        webbrowser.open("http://127.0.0.1:7860")

    threading.Thread(target=_open_browser, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
