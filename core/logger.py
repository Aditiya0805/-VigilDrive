"""CSV event logging and session summary statistics."""
from __future__ import annotations

import csv
import threading
import time
from datetime import datetime
from pathlib import Path


class SessionLogger:
    HEADER = ["timestamp", "event_type", "ear_value", "mar_value", "fatigue_score", "fps"]
    LOGGED_EVENTS = {"CALIBRATION", "YAWN", "MICROSLEEP", "HIGH_FATIGUE", "HEAD_NOD"}

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "session_logs.csv"
        self.summary_path = self.log_dir / "session_summary.txt"
        self._lock = threading.Lock()
        self._ensure_header()
        self._reset()

    def _ensure_header(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.HEADER)

    def _reset(self) -> None:
        self._start = None
        self._fps_sum = 0.0
        self._fps_n = 0
        self.yawns = 0
        self.microsleeps = 0
        self.high_fatigue_events = 0

    def start_session(self) -> None:
        with self._lock:
            self._reset()
            self._start = time.time()

    def add_fps(self, fps: float) -> None:
        if fps > 0:
            with self._lock:
                self._fps_sum += fps
                self._fps_n += 1

    def log_event(self, event) -> None:
        """event: detector_logic.Event (needs event_type, ear, mar, fatigue, fps)."""
        with self._lock:
            if event.event_type == "YAWN":
                self.yawns += 1
            elif event.event_type == "MICROSLEEP":
                self.microsleeps += 1
            elif event.event_type == "HIGH_FATIGUE":
                self.high_fatigue_events += 1
            if event.event_type not in self.LOGGED_EVENTS:
                return
            row = [datetime.now().isoformat(timespec="seconds"), event.event_type,
                   f"{event.ear:.4f}", f"{event.mar:.4f}", f"{event.fatigue:.1f}",
                   f"{event.fps:.1f}"]
            try:
                self._ensure_header()
                with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
            except PermissionError:
                print("[Logger] Cannot write CSV (file open in another program?).")

    def end_session(self) -> str:
        """Return (and save) the session summary for the final project report."""
        with self._lock:
            duration = (time.time() - self._start) if self._start else 0.0
            avg_fps = self._fps_sum / self._fps_n if self._fps_n else 0.0
            h, rem = divmod(int(duration), 3600)
            m, s = divmod(rem, 60)
            text = (
                "=== VigilDrive Session Summary ===\n"
                f"Date               : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                f"Average FPS        : {avg_fps:.1f}\n"
                f"Session Duration   : {h:02d}:{m:02d}:{s:02d} ({duration:.1f} s)\n"
                f"Total Yawns        : {self.yawns}\n"
                f"Total Microsleeps  : {self.microsleeps}\n"
                f"High Fatigue Alerts: {self.high_fatigue_events}\n"
            )
            try:
                with open(self.summary_path, "a", encoding="utf-8") as f:
                    f.write(text + "\n")
            except OSError:
                pass
            self._start = None
        print(text)
        return text
