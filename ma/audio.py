"""Speaker prompt: non-blocking playback through a command-line player (ALSA aplay on the Orin)."""
import shlex
import shutil
import subprocess
import wave


def duration_s(path):
    path = str(path)
    if path.lower().endswith(".wav"):
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate())
    if shutil.which("ffprobe"):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True)
        try:
            return float(r.stdout.strip())
        except ValueError:
            pass
    return 5.0


def player_cmd(player, path):
    path = str(path)
    if player in (None, "none", False):
        return None
    if player != "auto":
        return [a.replace("{file}", path) for a in shlex.split(player)]
    if path.lower().endswith(".wav") and shutil.which("aplay"):
        return ["aplay", "-q", path]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]
    if shutil.which("paplay"):
        return ["paplay", path]
    if shutil.which("aplay"):
        return ["aplay", "-q", path]
    return None


class Prompt:
    def __init__(self, path, player="auto", enabled=True):
        self.path = path
        self.duration = duration_s(path)
        self.cmd = player_cmd(player, path) if enabled else None
        self.proc = None
        self.error = None

    def start(self):
        """Start playback; returns True if a player was started."""
        if self.cmd is None:
            return False
        try:                     # teleops 2026-11-03: the USB speaker chosen again now (speaker.py)
            import speaker
            speaker.refresh()
        except ImportError:
            pass
        try:
            self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return True
        except OSError as e:
            self.error = str(e)
            return False

    def finished(self):
        return self.proc is None or self.proc.poll() is not None

    def result(self):
        if self.proc is None:
            return dict(played=False, error=self.error)
        rc = self.proc.poll()
        err = self.proc.stderr.read().decode(errors="replace").strip() if rc is not None and self.proc.stderr else ""
        return dict(played=rc == 0, returncode=rc, error=err or self.error)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
