from __future__ import annotations

import os
import random
import sys
import threading
import urllib.request
import wave
from pathlib import Path
from typing import Callable, Optional

# Apple Silicon / Homebrew: libfluidsynth lives outside the dynamic library search path
# of non-Homebrew Pythons. pyfluidsynth respects HOMEBREW_PREFIX as a fallback hint.
if sys.platform == "darwin" and not os.environ.get("HOMEBREW_PREFIX"):
    for _prefix in ("/opt/homebrew", "/usr/local"):
        if os.path.exists(os.path.join(_prefix, "lib", "libfluidsynth.dylib")):
            os.environ["HOMEBREW_PREFIX"] = _prefix
            break

import fluidsynth  # noqa: E402
import numpy as np  # noqa: E402
from music21 import pitch  # noqa: E402


SAMPLE_RATE = 44100
GAIN = 1.0
SOUNDFONT_URL = "https://archive.org/download/fluidr3-gm-gs/FluidR3_GM_GS.sf2"
SOUNDFONT_PATH = Path(__file__).resolve().parent.parent / ".cache" / "soundfont.sf2"

ProgressCallback = Callable[[int, int], None]


def ensure_soundfont(progress: Optional[ProgressCallback] = None) -> Path:
    """Asegura que el soundfont exista localmente. Lo descarga si falta."""
    if SOUNDFONT_PATH.exists() and SOUNDFONT_PATH.stat().st_size > 1024 * 1024:
        return SOUNDFONT_PATH
    SOUNDFONT_PATH.parent.mkdir(exist_ok=True)
    tmp = SOUNDFONT_PATH.with_suffix(".sf2.partial")
    try:
        with urllib.request.urlopen(SOUNDFONT_URL, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            with tmp.open("wb") as out:
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if progress:
                        progress(downloaded, total)
        tmp.rename(SOUNDFONT_PATH)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return SOUNDFONT_PATH


@np.errstate(all="ignore")
def _note_to_midi(note_name: str) -> Optional[int]:
    try:
        return int(pitch.Pitch(note_name).midi)
    except Exception:
        return None


class FluidPlayer:
    """Reproductor en vivo basado en FluidSynth + SoundFont.

    Cada nota se envía como evento MIDI noteon; el noteoff se programa
    asíncronamente con threading.Timer. El audio sale por el driver nativo
    (coreaudio en macOS, portaudio/alsa como respaldo).
    """

    DRIVERS = ("coreaudio", "portaudio", "alsa", "pulseaudio")

    def __init__(self, soundfont_path: Path, gm_preset: int = 0) -> None:
        self.fs = fluidsynth.Synth(samplerate=float(SAMPLE_RATE), gain=GAIN)
        self._started = False
        for driver in self.DRIVERS:
            try:
                self.fs.start(driver=driver)
                self._started = True
                break
            except Exception:
                continue
        if not self._started:
            raise RuntimeError(
                f"No se pudo iniciar el audio. Drivers intentados: {self.DRIVERS}"
            )

        self.sfid = self.fs.sfload(str(soundfont_path))
        self.fs.program_select(0, self.sfid, 0, gm_preset)
        # Reverb integrado: ambiente moderado tipo sala de conciertos pequeña
        self.fs.set_reverb(roomsize=0.55, damping=0.4, width=0.7, level=0.45)
        self.fs.set_chorus(nr=3, level=1.0, speed=0.3, depth=8.0, type=0)

        self._active: dict[int, threading.Timer] = {}
        self._lock = threading.Lock()

    def set_instrument(self, gm_preset: int) -> None:
        self.all_notes_off()
        self.fs.program_select(0, self.sfid, 0, gm_preset)

    def play(self, note_name: str, duration: float, velocity: Optional[int] = None) -> None:
        midi = _note_to_midi(note_name)
        if midi is None:
            return
        vel = velocity if velocity is not None else random.randint(78, 95)
        with self._lock:
            timer = self._active.pop(midi, None)
            if timer:
                timer.cancel()
                self.fs.noteoff(0, midi)
        self.fs.noteon(0, midi, vel)
        off_after = max(0.05, duration * 0.92)
        t = threading.Timer(off_after, self._noteoff, args=(midi,))
        t.daemon = True
        with self._lock:
            self._active[midi] = t
        t.start()

    def _noteoff(self, midi: int) -> None:
        with self._lock:
            self._active.pop(midi, None)
        try:
            self.fs.noteoff(0, midi)
        except Exception:
            pass

    def all_notes_off(self) -> None:
        with self._lock:
            timers = list(self._active.values())
            notes = list(self._active.keys())
            self._active.clear()
        for t in timers:
            t.cancel()
        for midi in notes:
            try:
                self.fs.noteoff(0, midi)
            except Exception:
                pass

    def stop(self) -> None:
        self.all_notes_off()

    def shutdown(self) -> None:
        self.all_notes_off()
        try:
            self.fs.delete()
        except Exception:
            pass


def render_sequence_wav(
    notes: list[str],
    duration_per_note: float,
    soundfont_path: Path,
    out_path: str,
    gm_preset: int = 0,
) -> None:
    """Renderiza la secuencia a WAV usando FluidSynth en modo offline (sin driver).

    Llama get_samples() entre noteon/noteoff para obtener PCM exacto. Añade un
    'tail' al final para capturar la cola de release de la última nota.
    """
    fs = fluidsynth.Synth(samplerate=float(SAMPLE_RATE), gain=GAIN)
    sfid = fs.sfload(str(soundfont_path))
    fs.program_select(0, sfid, 0, gm_preset)
    fs.set_reverb(roomsize=0.55, damping=0.4, width=0.7, level=0.45)
    fs.set_chorus(nr=3, level=1.0, speed=0.3, depth=8.0, type=0)

    samples_per_note = int(SAMPLE_RATE * duration_per_note)
    on_samples = int(samples_per_note * 0.92)
    off_samples = samples_per_note - on_samples
    tail_samples = int(SAMPLE_RATE * 1.2)  # cola al final para release del piano

    chunks: list[np.ndarray] = []
    for note_name in notes:
        midi = _note_to_midi(note_name)
        if midi is None:
            continue
        vel = random.randint(78, 95)
        fs.noteon(0, midi, vel)
        chunks.append(np.array(fs.get_samples(on_samples), dtype=np.int16))
        fs.noteoff(0, midi)
        chunks.append(np.array(fs.get_samples(off_samples), dtype=np.int16))
    chunks.append(np.array(fs.get_samples(tail_samples), dtype=np.int16))

    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)

    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)  # fs.get_samples devuelve estéreo intercalado
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

    fs.delete()
