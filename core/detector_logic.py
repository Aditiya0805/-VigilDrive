"""State machine, calibration, cumulative fatigue score and alert triggers.

All timing uses wall-clock seconds (time.time()), never frame counts, so the
logic is independent of FPS. This module has no dependency on OpenCV/MediaPipe.
"""
from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional

# ---------------- Tunable constants ----------------
DEFAULT_EAR_THRESHOLD = 0.21
EAR_CALIB_FACTOR = 0.75
CALIB_DURATION_S = 3.0
CALIB_MIN_SAMPLES = 10

MICROSLEEP_S = 1.5
EYES_CLOSING_WARN_S = 0.5      # eyes closed this long -> WARNING (before DANGER)
MAR_THRESHOLD = 0.65
YAWN_S = 1.5
YAWN_COOLDOWN_S = 4.0

PITCH_DEV_THRESHOLD = 0.10     # |pitch_ratio - baseline| considered abnormal
PITCH_ABNORMAL_S = 1.0
PITCH_AUTO_SAMPLES = 30        # silent auto-baseline when not calibrated

FATIGUE_YAWN = 15.0
FATIGUE_MICROSLEEP = 40.0
FATIGUE_HEAD = 5.0
FATIGUE_DECAY = 1.0
FATIGUE_DECAY_EVERY_S = 2.0
FATIGUE_WARN = 70.0
FATIGUE_REARM = 60.0           # hysteresis so HIGH_FATIGUE is not spammed

NO_FACE_RESET_S = 1.0


class Status(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DANGER = "DANGER"
    NO_FACE = "NO_FACE"


@dataclass
class Event:
    event_type: str
    message: str
    ear: float = 0.0
    mar: float = 0.0
    fatigue: float = 0.0
    fps: float = 0.0
    time: datetime = field(default_factory=datetime.now)


@dataclass
class DetectionResult:
    status: Status = Status.NORMAL
    status_text: str = "NORMAL"
    face_found: bool = False
    ear: float = 0.0
    mar: float = 0.0
    ear_threshold: float = DEFAULT_EAR_THRESHOLD
    fatigue: float = 0.0
    microsleep_count: int = 0
    yawn_count: int = 0
    alarm_on: bool = False
    calibrating: bool = False
    calib_remaining: float = 0.0
    calibrated: bool = False
    high_fatigue: bool = False
    events: List[Event] = field(default_factory=list)


class DrowsinessDetector:
    def __init__(self):
        self.ear_threshold = DEFAULT_EAR_THRESHOLD
        self.calibrated = False
        self.baseline_ear: Optional[float] = None
        self.pitch_baseline: Optional[float] = None
        self._pitch_auto: List[float] = []

        # calibration state
        self.calibrating = False
        self._calib_start = 0.0
        self._calib_ears: List[float] = []
        self._calib_pitch: List[float] = []

        self.reset_session()

    # ---------------- public API ----------------
    def reset_session(self) -> None:
        self.fatigue = 0.0
        self.microsleep_count = 0
        self.yawn_count = 0
        self.status = Status.NORMAL
        self._status_text = "NORMAL"
        self._high_fatigue_latched = False
        self._decay_tick = time.time()
        self._reset_timers()

    def start_calibration(self, now: Optional[float] = None) -> None:
        self.calibrating = True
        self._calib_start = time.time() if now is None else now
        self._calib_ears.clear()
        self._calib_pitch.clear()
        self._reset_timers()

    def reset_pitch_baseline(self) -> None:
        """Re-learn head pitch baseline (e.g. after switching camera angle)."""
        self.pitch_baseline = None
        self._pitch_auto.clear()
        self._pitch_start = None
        self._pitch_registered = False

    def update(self, m, now: Optional[float] = None, fps: float = 0.0) -> DetectionResult:
        """m: FaceMetrics (duck-typed: face_found, ear, mar, pitch_ratio)."""
        now = time.time() if now is None else now
        events: List[Event] = []

        def ev(kind: str, msg: str) -> None:
            events.append(Event(kind, msg, ear=m.ear, mar=m.mar,
                                fatigue=self.fatigue, fps=fps))

        # ----- calibration mode: detection paused -----
        if self.calibrating:
            self._run_calibration(m, now, ev)
            return self._snapshot(m, events, calib_remaining=max(
                0.0, CALIB_DURATION_S - (now - self._calib_start)))

        # ----- no face handling -----
        if not m.face_found:
            if self._no_face_since is None:
                self._no_face_since = now
            if now - self._no_face_since > NO_FACE_RESET_S:
                self._reset_timers()
                self.status = Status.NO_FACE
                self._status_text = "NO FACE DETECTED"
                self._decay_tick = now
            return self._snapshot(m, events)
        self._no_face_since = None

        # ----- eyes / microsleep -----
        if m.ear < self.ear_threshold:
            if self._closed_start is None:
                self._closed_start = now
            self.closed_eye_timer = now - self._closed_start
        else:
            self._closed_start = None
            self.closed_eye_timer = 0.0
            self._microsleep_active = False

        microsleep_now = self.closed_eye_timer >= MICROSLEEP_S
        if microsleep_now and not self._microsleep_active:
            self._microsleep_active = True
            self.microsleep_count += 1
            self._add_fatigue(FATIGUE_MICROSLEEP)
            ev("MICROSLEEP", "Microsleep detected (eyes closed >= 1.5 s)")

        # ----- yawn -----
        yawning = m.mar > MAR_THRESHOLD
        if yawning:
            if self._yawn_start is None:
                self._yawn_start = now
            if (now - self._yawn_start >= YAWN_S and not self._yawn_registered
                    and now - self._last_yawn >= YAWN_COOLDOWN_S):
                self._yawn_registered = True
                self._last_yawn = now
                self.yawn_count += 1
                self._add_fatigue(FATIGUE_YAWN)
                ev("YAWN", "Yawn detected")
        else:
            self._yawn_start = None
            self._yawn_registered = False

        # ----- head pitch -----
        head_abnormal = False
        if self.pitch_baseline is None:
            self._pitch_auto.append(m.pitch_ratio)
            if len(self._pitch_auto) >= PITCH_AUTO_SAMPLES:
                self.pitch_baseline = statistics.median(self._pitch_auto)
        else:
            if abs(m.pitch_ratio - self.pitch_baseline) > PITCH_DEV_THRESHOLD:
                if self._pitch_start is None:
                    self._pitch_start = now
                head_abnormal = now - self._pitch_start >= PITCH_ABNORMAL_S
                if head_abnormal and not self._pitch_registered:
                    self._pitch_registered = True
                    self._add_fatigue(FATIGUE_HEAD)
                    ev("HEAD_NOD", "Abnormal head pitch (nodding)")
            else:
                self._pitch_start = None
                self._pitch_registered = False

        # ----- high fatigue latch -----
        if self.fatigue > FATIGUE_WARN and not self._high_fatigue_latched:
            self._high_fatigue_latched = True
            ev("HIGH_FATIGUE", f"Fatigue score above {FATIGUE_WARN:.0f}%")
        elif self.fatigue < FATIGUE_REARM:
            self._high_fatigue_latched = False

        # ----- status -----
        if microsleep_now:
            self.status, self._status_text = Status.DANGER, "DANGER: MICROSLEEP"
        elif self.closed_eye_timer >= EYES_CLOSING_WARN_S:
            self.status, self._status_text = Status.WARNING, "WARNING: EYES CLOSING"
        elif yawning and self._yawn_start is not None:
            self.status, self._status_text = Status.WARNING, "WARNING: YAWNING"
        elif head_abnormal:
            self.status, self._status_text = Status.WARNING, "WARNING: HEAD NODDING"
        elif self.fatigue > FATIGUE_WARN:
            self.status, self._status_text = Status.WARNING, "WARNING: HIGH FATIGUE"
        else:
            self.status, self._status_text = Status.NORMAL, "NORMAL"

        # ----- slow decay only while NORMAL -----
        if self.status == Status.NORMAL:
            if now - self._decay_tick >= FATIGUE_DECAY_EVERY_S:
                self.fatigue = max(0.0, self.fatigue - FATIGUE_DECAY)
                self._decay_tick = now
        else:
            self._decay_tick = now

        return self._snapshot(m, events)

    # ---------------- internals ----------------
    def _reset_timers(self) -> None:
        self._closed_start: Optional[float] = None
        self.closed_eye_timer = 0.0
        self._microsleep_active = False
        self._yawn_start: Optional[float] = None
        self._yawn_registered = False
        self._last_yawn = float("-inf")
        self._pitch_start: Optional[float] = None
        self._pitch_registered = False
        self._no_face_since: Optional[float] = None

    def _add_fatigue(self, amount: float) -> None:
        self.fatigue = min(100.0, self.fatigue + amount)

    def _run_calibration(self, m, now: float, ev) -> None:
        if m.face_found:
            self._calib_ears.append(m.ear)
            self._calib_pitch.append(m.pitch_ratio)
        if now - self._calib_start < CALIB_DURATION_S:
            return
        self.calibrating = False
        if len(self._calib_ears) < CALIB_MIN_SAMPLES:
            ev("CALIBRATION_FAILED", "Calibration failed: face not visible. Try again.")
            return
        # median is robust against blinks during the 3 s window
        self.baseline_ear = statistics.median(self._calib_ears)
        self.ear_threshold = min(0.30, max(0.10, self.baseline_ear * EAR_CALIB_FACTOR))
        self.pitch_baseline = statistics.median(self._calib_pitch)
        self.calibrated = True
        self._reset_timers()
        self._decay_tick = now
        ev("CALIBRATION",
           f"Baseline EAR {self.baseline_ear:.3f} -> threshold {self.ear_threshold:.3f}")

    def _snapshot(self, m, events: List[Event], calib_remaining: float = 0.0
                  ) -> DetectionResult:
        # events were created before later score changes; refresh their fatigue value
        for e in events:
            e.fatigue = self.fatigue
        text = self._status_text
        if self.calibrating:
            text = f"CALIBRATING... {calib_remaining:.1f}s"
        return DetectionResult(
            status=self.status,
            status_text=text,
            face_found=m.face_found,
            ear=m.ear,
            mar=m.mar,
            ear_threshold=self.ear_threshold,
            fatigue=self.fatigue,
            microsleep_count=self.microsleep_count,
            yawn_count=self.yawn_count,
            alarm_on=(self.status == Status.DANGER and not self.calibrating),
            calibrating=self.calibrating,
            calib_remaining=calib_remaining,
            calibrated=self.calibrated,
            high_fatigue=self.fatigue > FATIGUE_WARN,
            events=events,
        )
