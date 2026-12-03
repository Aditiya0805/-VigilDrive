"""CustomTkinter dashboard + background video worker (keeps the Tk main thread free)."""
from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

# pyrefly: ignore[missing-import]
import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from core.audio_utils import AlarmPlayer
from core.detector_logic import DetectionResult, DrowsinessDetector, Status
from core.logger import SessionLogger
from core.vision_engine import VisionEngine

FRAME_W, FRAME_H = 640, 480

# BGR colours for OpenCV overlays
COL_BGR = {
    Status.NORMAL: (80, 200, 60),
    Status.WARNING: (0, 170, 255),
    Status.DANGER: (50, 50, 230),
    Status.NO_FACE: (128, 128, 128),
}
COL_HEX = {"green": "#2ecc71", "amber": "#f5a623", "red": "#e74c3c", "gray": "#8a8f98"}


def _camera_backend() -> int:
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def probe_cameras(
    max_index: int = 5,
    active_index: int | None = None,
    active_size: tuple[int, int] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[tuple[int, str]]:
    """Discover available camera indices in OpenCV order without interrupting active stream."""
    backend = _camera_backend()
    cameras: list[tuple[int, str]] = []
    misses = 0
    prev_log = cv2.getLogLevel()
    cv2.setLogLevel(0)
    try:
        for idx in range(max_index):
            if cancel_event and cancel_event.is_set():
                break
            if active_index is not None and idx == active_index:
                suffix = f"({active_size[0]}×{active_size[1]})" if active_size else "(Active)"
                cameras.append((idx, f"Camera {idx} {suffix}"))
                misses = 0
                continue

            cap = cv2.VideoCapture(idx, backend)
            try:
                if not cap.isOpened():
                    misses += 1
                    if misses >= 2 and idx >= 1:
                        break
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    misses += 1
                    if misses >= 2 and idx >= 1:
                        break
                    continue
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or frame.shape[1]
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or frame.shape[0]
                cameras.append((idx, f"Camera {idx} ({w}×{h})"))
                misses = 0
            finally:
                cap.release()
    finally:
        cv2.setLogLevel(prev_log)

    if not cameras:
        cameras.append((0, "Camera 0 (Default)"))
    return cameras


def draw_hud(frame: np.ndarray, r: DetectionResult, fps: float, camera_index: int = 0) -> None:
    """Top-left HUD (Cam / FPS / EAR / MAR / threshold) and bottom status banner."""
    h, w = frame.shape[:2]
    rh, rw = min(113, h), min(215, w)
    roi = frame[0:rh, 0:rw]
    frame[0:rh, 0:rw] = cv2.addWeighted(roi, 0.4, np.zeros_like(roi), 0.6, 0)
    lines = [f"Cam: {camera_index}", f"FPS: {fps:5.1f}", f"EAR: {r.ear:.3f}", f"MAR: {r.mar:.3f}",
             f"EAR Thr: {r.ear_threshold:.3f}" + ("" if r.calibrated else " (def)")]
    for i, txt in enumerate(lines):
        cv2.putText(frame, txt, (10, 20 + i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (240, 240, 240), 1, cv2.LINE_AA)

    color = (200, 140, 40) if r.calibrating else COL_BGR[r.status]
    cv2.rectangle(frame, (0, h - 46), (w, h), color, -1)
    (tw, th), _ = cv2.getTextSize(r.status_text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
    cv2.putText(frame, r.status_text, ((w - tw) // 2, h - 23 + th // 2),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


class VideoWorker(threading.Thread):
    """Capture -> vision -> detection -> overlay, all off the GUI thread."""

    def __init__(
        self,
        logger: SessionLogger,
        night_mode: bool,
        camera_index: int = 0,
        detector: DrowsinessDetector | None = None,
    ):
        super().__init__(daemon=True)
        self.logger = logger
        self.camera_index = camera_index
        self.frame_size: tuple[int, int] | None = None
        self.frame_q: queue.Queue = queue.Queue(maxsize=1)   # latest frame only
        self.msg_q: queue.Queue = queue.Queue()               # events / errors (lossless)
        self.stop_event = threading.Event()
        self.calibrate_event = threading.Event()
        self.night_event = threading.Event()
        if night_mode:
            self.night_event.set()
        self.detector = detector if detector is not None else DrowsinessDetector()

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index, _camera_backend())
        if not cap.isOpened():
            self.msg_q.put(("error", f"Cannot open Camera {self.camera_index}. Check that it is "
                                     "connected and not used by another app."))
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

        engine = VisionEngine()
        fps, prev = 0.0, time.time()
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.msg_q.put(("error", f"Camera {self.camera_index} frame read failed."))
                    break
                if self.frame_size is None:
                    self.frame_size = (frame.shape[1], frame.shape[0])
                frame = cv2.flip(frame, 1)  # mirror view
                now = time.time()
                dt = now - prev
                prev = now
                if dt > 0:
                    inst = 1.0 / dt
                    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

                frame, metrics = engine.process(frame, self.night_event.is_set())

                if self.calibrate_event.is_set():
                    self.calibrate_event.clear()
                    self.detector.start_calibration(now)

                result = self.detector.update(metrics, now, fps)
                for e in result.events:
                    self.logger.log_event(e)
                    self.msg_q.put(("event", e))
                self.logger.add_fps(fps)

                engine.draw_contours(frame, metrics)
                draw_hud(frame, result, fps, self.camera_index)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                try:  # drop stale frame, keep only the newest
                    self.frame_q.get_nowait()
                except queue.Empty:
                    pass
                self.frame_q.put_nowait((rgb, result))
        finally:
            cap.release()
            engine.close()


class VigilDriveApp(ctk.CTk):
    def __init__(self, base_dir: Path, alarm_path: Path):
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")
        super().__init__()
        self.title("VigilDrive — Driver Drowsiness & Fatigue Detection")
        self.geometry("1140x660")
        self.minsize(1000, 600)

        self.logger = SessionLogger(base_dir / "logs")
        self.alarm = AlarmPlayer(alarm_path)
        self.worker: VideoWorker | None = None
        self.running = False
        self.session_start = 0.0
        self._calib_ui_busy = False
        self._bar_color = None
        self.selected_camera_index = 0
        self._camera_map: dict[str, int] = {"Camera 0 (Default)": 0}
        self._cam_scan_q: queue.Queue = queue.Queue()
        self._probe_thread: threading.Thread | None = None
        self._probe_cancel = threading.Event()

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._refresh_cameras)
        self.after(15, self._poll)

    # ---------------- layout ----------------
    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=7, uniform="cols")
        self.grid_columnconfigure(1, weight=3, uniform="cols")
        self.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(self, corner_radius=12)
        left.grid(row=0, column=0, sticky="nsew", padx=(12, 6), pady=12)
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)
        self._blank = ctk.CTkImage(Image.new("RGB", (FRAME_W, FRAME_H), (18, 18, 22)),
                                   size=(FRAME_W, FRAME_H))
        self.video_label = ctk.CTkLabel(left, image=self._blank, text="Camera stopped\n"
                                        "Press “Start Camera”", compound="center",
                                        font=ctk.CTkFont(size=18), text_color="#777")
        self.video_label.grid(row=0, column=0, padx=10, pady=10)

        side = ctk.CTkFrame(self, corner_radius=12)
        side.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=12)
        side.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(side, text="VigilDrive", font=ctk.CTkFont(size=22, weight="bold")
                     ).grid(row=0, column=0, pady=(12, 6))

        ctk.CTkLabel(side, text="Camera Source", anchor="w"
                     ).grid(row=1, column=0, padx=16, pady=(2, 0), sticky="w")
        cam_row = ctk.CTkFrame(side, fg_color="transparent")
        cam_row.grid(row=2, column=0, padx=16, pady=(2, 6), sticky="ew")
        cam_row.grid_columnconfigure(0, weight=1)
        self.cam_menu = ctk.CTkOptionMenu(
            cam_row, values=list(self._camera_map.keys()), command=self._on_camera_select
        )
        self.cam_menu.grid(row=0, column=0, padx=(0, 6), sticky="ew")
        self.btn_refresh_cam = ctk.CTkButton(
            cam_row, text="↻", width=34, command=self._refresh_cameras
        )
        self.btn_refresh_cam.grid(row=0, column=1)

        self.btn_start = ctk.CTkButton(side, text="Start Camera", command=self._toggle_camera,
                                       fg_color="#1f8a4c", hover_color="#176b3a")
        self.btn_start.grid(row=3, column=0, padx=16, pady=4, sticky="ew")

        self.btn_calib = ctk.CTkButton(side, text="Calibrate (3s)", state="disabled",
                                       command=self._calibrate)
        self.btn_calib.grid(row=4, column=0, padx=16, pady=4, sticky="ew")

        self.sw_night = ctk.CTkSwitch(side, text="Night Mode (CLAHE)", command=self._on_night)
        self.sw_night.grid(row=5, column=0, padx=16, pady=(8, 2), sticky="w")
        self.sw_mute = ctk.CTkSwitch(side, text="Mute Alarm", command=self._on_mute)
        self.sw_mute.grid(row=6, column=0, padx=16, pady=2, sticky="w")

        self.lbl_fatigue = ctk.CTkLabel(side, text="Fatigue Score: 0%",
                                        font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_fatigue.grid(row=7, column=0, padx=16, pady=(10, 0), sticky="w")
        self.bar = ctk.CTkProgressBar(side, height=16)
        self.bar.set(0)
        self.bar.grid(row=8, column=0, padx=16, pady=4, sticky="ew")
        self.lbl_warn = ctk.CTkLabel(side, text="", text_color=COL_HEX["red"],
                                     font=ctk.CTkFont(size=13, weight="bold"))
        self.lbl_warn.grid(row=9, column=0, padx=16, sticky="w")

        self.lbl_micro = ctk.CTkLabel(side, text="Microsleep Count: 0")
        self.lbl_yawn = ctk.CTkLabel(side, text="Yawn Count: 0")
        self.lbl_dur = ctk.CTkLabel(side, text="Session Duration: 00:00:00")
        for i, lbl in enumerate((self.lbl_micro, self.lbl_yawn, self.lbl_dur)):
            lbl.grid(row=10 + i, column=0, padx=16, pady=1, sticky="w")

        ctk.CTkLabel(side, text="Recent Events", anchor="w"
                     ).grid(row=13, column=0, padx=16, pady=(8, 0), sticky="w")
        side.grid_rowconfigure(14, weight=1)
        self.log_box = ctk.CTkTextbox(side, state="disabled", wrap="word")
        self.log_box.grid(row=14, column=0, padx=16, pady=(2, 14), sticky="nsew")

    # ---------------- actions ----------------
    def _cancel_camera_scan(self) -> None:
        if self._probe_thread and self._probe_thread.is_alive():
            self._probe_cancel.set()
            self._probe_thread.join(timeout=1.5)

    def _refresh_cameras(self) -> None:
        if self._probe_thread and self._probe_thread.is_alive():
            return
        self._probe_cancel.clear()
        self.btn_refresh_cam.configure(state="disabled", text="...")
        active_idx = self.worker.camera_index if (self.running and self.worker) else None
        active_size = self.worker.frame_size if (self.running and self.worker) else None

        def worker() -> None:
            cams = probe_cameras(
                active_index=active_idx,
                active_size=active_size,
                cancel_event=self._probe_cancel,
            )
            if not self._probe_cancel.is_set():
                self._cam_scan_q.put(cams)

        self._probe_thread = threading.Thread(target=worker, daemon=True)
        self._probe_thread.start()

    def _apply_camera_list(self, cameras: list[tuple[int, str]]) -> None:
        self.btn_refresh_cam.configure(state="normal", text="↻")
        self._camera_map = {label: idx for idx, label in cameras}
        labels = list(self._camera_map.keys())
        self.cam_menu.configure(values=labels)
        matched = next((lbl for idx, lbl in cameras if idx == self.selected_camera_index), None)
        if matched is not None:
            self.cam_menu.set(matched)
        else:
            self.selected_camera_index = cameras[0][0]
            self.cam_menu.set(labels[0])

    def _on_camera_select(self, choice: str) -> None:
        idx = self._camera_map.get(choice)
        if idx is None or idx == self.selected_camera_index:
            return
        self.selected_camera_index = idx
        if self.running:
            self._switch_camera(idx)

    def _switch_camera(self, camera_index: int) -> None:
        self._cancel_camera_scan()
        detector: DrowsinessDetector | None = None
        if self.worker:
            self.worker.stop_event.set()
            self.worker.join(timeout=3)
            if not self.worker.is_alive():
                detector = self.worker.detector
                detector.reset_pitch_baseline()
            self.worker = None
        self.alarm.stop()
        if detector is None or not detector.calibrating:
            self._calib_ui_busy = False
            self.btn_calib.configure(state="normal", text="Calibrate (3s)")
        self.btn_refresh_cam.configure(state="normal", text="↻")
        self.video_label.configure(image=self._blank, text=f"Switching to Camera {camera_index}...")
        self.worker = VideoWorker(
            self.logger,
            bool(self.sw_night.get()),
            camera_index=camera_index,
            detector=detector,
        )
        self.worker.start()
        self._append_log(f"[Camera] Switched to Camera {camera_index}")

    def _toggle_camera(self) -> None:
        self._stop_camera() if self.running else self._start_camera()

    def _start_camera(self) -> None:
        self._cancel_camera_scan()
        self.btn_refresh_cam.configure(state="normal", text="↻")
        self.logger.start_session()
        self.worker = VideoWorker(
            self.logger,
            bool(self.sw_night.get()),
            camera_index=self.selected_camera_index,
        )
        self.worker.start()
        self.running = True
        self.session_start = time.time()
        self.btn_start.configure(text="Stop Camera", fg_color="#b03a2e", hover_color="#8e2e24")
        self.btn_calib.configure(state="normal")
        self.video_label.configure(text=f"Starting Camera {self.selected_camera_index}...")

    def _stop_camera(self) -> None:
        if not self.running:
            return
        self.running = False
        if self.worker:
            self.worker.stop_event.set()
            self.worker.join(timeout=3)
            self.worker = None
        self.alarm.stop()
        self.video_label.configure(image=self._blank, text="Camera stopped\n"
                                   "Press “Start Camera”")
        self.btn_start.configure(text="Start Camera", fg_color="#1f8a4c", hover_color="#176b3a")
        self.btn_calib.configure(text="Calibrate (3s)", state="disabled")
        self._calib_ui_busy = False
        self.lbl_warn.configure(text="")
        self._append_log("\n" + self.logger.end_session())

    def _calibrate(self) -> None:
        if self.worker:
            self.worker.calibrate_event.set()
            self.btn_calib.configure(state="disabled", text="Calibrating... 3.0s")
            self._calib_ui_busy = True

    def _on_night(self) -> None:
        if self.worker:
            (self.worker.night_event.set if self.sw_night.get()
             else self.worker.night_event.clear)()

    def _on_mute(self) -> None:
        self.alarm.set_muted(bool(self.sw_mute.get()))

    def _append_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ---------------- polling loop ----------------
    def _poll(self) -> None:
        try:
            while True:
                try:
                    cameras = self._cam_scan_q.get_nowait()
                    self._apply_camera_list(cameras)
                except queue.Empty:
                    break
            if self.worker:
                self._drain_messages()
                if self.running and self.worker:
                    try:
                        rgb, res = self.worker.frame_q.get_nowait()
                        self._render(rgb, res)
                    except queue.Empty:
                        pass
            if self.running:
                self._update_duration()
        finally:
            self.after(15, self._poll)

    def _drain_messages(self) -> None:
        while self.worker:
            try:
                kind, payload = self.worker.msg_q.get_nowait()
            except queue.Empty:
                return
            if kind == "event":
                self._append_log(f"[{payload.time:%H:%M:%S}] {payload.event_type}: "
                                 f"{payload.message}")
                if payload.event_type in ("CALIBRATION", "CALIBRATION_FAILED"):
                    self._calib_ui_busy = False
            elif kind == "error":
                self._append_log(f"ERROR: {payload}")
                self._stop_camera()
                self._refresh_cameras()
                return

    def _render(self, rgb: np.ndarray, r: DetectionResult) -> None:
        img = ctk.CTkImage(Image.fromarray(rgb), size=(rgb.shape[1], rgb.shape[0]))
        self.video_label.configure(image=img, text="")
        self._img_ref = img  # keep a reference

        # alarm
        if r.alarm_on and not self.alarm.muted:
            self.alarm.play()
        else:
            self.alarm.stop()

        # calibration button feedback
        if r.calibrating:
            self.btn_calib.configure(state="disabled",
                                     text=f"Calibrating... {r.calib_remaining:.1f}s")
        elif not self._calib_ui_busy:
            self.btn_calib.configure(state="normal", text="Calibrate (3s)")

        # fatigue
        pct = r.fatigue
        self.bar.set(pct / 100.0)
        color = COL_HEX["green"] if pct < 40 else COL_HEX["amber"] if pct < 70 else COL_HEX["red"]
        if color != self._bar_color:
            self.bar.configure(progress_color=color)
            self._bar_color = color
        self.lbl_fatigue.configure(text=f"Fatigue Score: {pct:.0f}%")
        self.lbl_warn.configure(text="⚠ HIGH FATIGUE — take a break!" if r.high_fatigue else "")
        self.lbl_micro.configure(text=f"Microsleep Count: {r.microsleep_count}")
        self.lbl_yawn.configure(text=f"Yawn Count: {r.yawn_count}")

    def _update_duration(self) -> None:
        s = int(time.time() - self.session_start)
        self.lbl_dur.configure(text=f"Session Duration: {s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}")

    def _on_close(self) -> None:
        self._cancel_camera_scan()
        self._stop_camera()
        self.alarm.shutdown()
        self.destroy()
