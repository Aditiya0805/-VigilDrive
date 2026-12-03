# VigilDrive — Real-Time Driver Drowsiness & Fatigue Detection

## Instalasi & Menjalankan
```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python main.py
```
Python 3.10 – 3.12. `assets/alarm.wav` dibuat otomatis (880 Hz) jika belum ada.

## Cara Pakai
1. **Start Camera** → 2. **Calibrate (3s)** sambil menatap lurus ke depan → 3. berkendara/uji.
4. **Stop Camera** menampilkan ringkasan sesi (juga disimpan ke `logs/session_summary.txt`).
Log event: `logs/session_logs.csv` (`timestamp,event_type,ear_value,mar_value,fatigue_score,fps`).

## Parameter yang bisa di-tuning (`core/detector_logic.py`)
`MICROSLEEP_S`, `MAR_THRESHOLD`, `YAWN_S`, `PITCH_DEV_THRESHOLD`, `EAR_CALIB_FACTOR`, dll.
