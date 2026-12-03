"""VigilDrive entry point."""
from pathlib import Path

from core.audio_utils import ensure_alarm_file
from ui.app_window import VigilDriveApp

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    alarm_path = ensure_alarm_file(BASE_DIR / "assets" / "alarm.wav")  # auto-generate if missing
    (BASE_DIR / "logs").mkdir(exist_ok=True)
    app = VigilDriveApp(BASE_DIR, alarm_path)
    app.mainloop()


if __name__ == "__main__":
    main()
