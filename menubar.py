#!/usr/bin/env python3
"""
TTS Lab menu bar icon — sits in the top bar, launches the web UI.
"""

import os
import signal
import subprocess
import sys
import threading
import webbrowser
import time

import rumps

APP_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(APP_DIR, "venv", "bin", "python3")
APP_SCRIPT = os.path.join(APP_DIR, "app.py")
URL = "http://127.0.0.1:7860"


class TTSLabApp(rumps.App):
    def __init__(self):
        super().__init__(
            name="TTS Lab",
            title="\U0001F399",  # 🎙 microphone emoji
            quit_button=None,
        )
        self.server_process = None
        self.menu = [
            rumps.MenuItem("Open TTS Lab", callback=self.open_ui),
            None,  # separator
            rumps.MenuItem("Quit TTS Lab", callback=self.quit_app),
        ]
        # Auto-start the server
        self.start_server()

    def start_server(self):
        if self.server_process and self.server_process.poll() is None:
            return  # already running

        env = os.environ.copy()
        self.server_process = subprocess.Popen(
            [VENV_PYTHON, APP_SCRIPT],
            cwd=APP_DIR,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait for server to come up, then open browser
        def _wait_and_open():
            for _ in range(30):
                try:
                    import urllib.request
                    urllib.request.urlopen(URL, timeout=1)
                    webbrowser.open(URL)
                    return
                except Exception:
                    time.sleep(1)

        threading.Thread(target=_wait_and_open, daemon=True).start()

    @rumps.clicked("Open TTS Lab")
    def open_ui(self, _):
        if self.server_process and self.server_process.poll() is not None:
            self.start_server()
        else:
            webbrowser.open(URL)

    @rumps.clicked("Quit TTS Lab")
    def quit_app(self, _):
        if self.server_process:
            self.server_process.terminate()
            try:
                self.server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.server_process.kill()
        rumps.quit_application()


if __name__ == "__main__":
    TTSLabApp().run()
