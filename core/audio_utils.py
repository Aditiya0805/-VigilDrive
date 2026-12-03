"""Audio helpers: alarm WAV generator (wave + struct) and non-blocking player (pygame)."""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path


def generate_alarm_wav(path: str | Path, freq: float = 880.0, tone_s: float = 0.6,
                       silence_s: float = 0.4, sample_rate: int = 44100,
                       volume: float = 0.6) -> Path:
    """Generate a loop-friendly 880 Hz warning beep (tone + short silence)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_tone = int(sample_rate * tone_s)
    n_sil = int(sample_rate * silence_s)
    fade = int(sample_rate * 0.01)  # 10 ms fade to avoid clicks
    amp = int(32767 * volume)
    frames = bytearray()
    for i in range(n_tone):
        env = 1.0
        if i < fade:
            env = i / fade
        elif i > n_tone - fade:
            env = (n_tone - i) / fade
        sample = int(amp * env * math.sin(2 * math.pi * freq * i / sample_rate))
        frames += struct.pack("<h", sample)
    frames += struct.pack("<h", 0) * n_sil
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path


def ensure_alarm_file(path: str | Path) -> Path:
    """Create assets/alarm.wav automatically if it does not exist."""
    path = Path(path)
    if not path.exists():
        generate_alarm_wav(path)
    return path


class AlarmPlayer:
    """Non-blocking looping alarm. Degrades silently if no audio device exists."""

    def __init__(self, wav_path: str | Path):
        self.wav_path = Path(wav_path)
        self.muted = False
        self._playing = False
        self._sound = None
        self._ok = False
        try:
            # pyrefly: ignore[missing-import]
            import pygame
            pygame.mixer.init()
            self._sound = pygame.mixer.Sound(str(self.wav_path))
            self._ok = True
        except Exception as exc:  # no audio device, missing pygame, etc.
            print(f"[AlarmPlayer] Audio disabled: {exc}")

    def play(self) -> None:
        if not self._ok or self.muted or self._playing:
            return
        self._sound.play(loops=-1)
        self._playing = True

    def stop(self) -> None:
        if self._ok and self._playing:
            self._sound.stop()
        self._playing = False

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            self.stop()

    def shutdown(self) -> None:
        self.stop()
        if self._ok:
            try:
                # pyrefly: ignore[missing-import]
                import pygame
                pygame.mixer.quit()
            except Exception:
                pass


if __name__ == "__main__":
    out = generate_alarm_wav(Path(__file__).resolve().parent.parent / "assets" / "alarm.wav")
    print(f"Generated {out}")
