# VigilDrive — Penjelasan Project & Panduan Menjalankan

**VigilDrive** adalah aplikasi desktop berbasis Python untuk **deteksi kantuk dan kelelahan pengemudi secara real-time** (*Real-Time Driver Drowsiness & Fatigue Detection*) menggunakan webcam, *computer vision* (OpenCV + MediaPipe Face Mesh), dan antarmuka GUI Dark Mode (CustomTkinter).

---

## Apa yang Dilakukan Project Ini?

Aplikasi membaca video dari webcam secara langsung, melacak landmark wajah, menghitung metrik kantuk/kelelahan, menampilkan status pada video & dashboard, membunyikan alarm saat kondisi berbahaya, serta mencatat seluruh kejadian ke file log.

### Fitur Utama

1. **Deteksi Mata Tertutup & Microsleep (EAR — *Eye Aspect Ratio*)**
   - Menghitung rasio bukaan mata kiri dan kanan dari landmark mata MediaPipe Face Mesh.
   - Jika mata tertutup ≥ `0.5` detik (`EYES_CLOSING_WARN_S`), status menjadi `WARNING: EYES CLOSING`.
   - Jika mata tertutup ≥ `1.5` detik (`MICROSLEEP_S`), status menjadi `DANGER: MICROSLEEP`, alarm berbunyi, hitungan *Microsleep* bertambah, dan *Fatigue Score* naik `+40`.

2. **Deteksi Menguap (MAR — *Mouth Aspect Ratio*)**
   - Mengukur rasio bukaan mulut.
   - Jika `MAR > 0.65` (`MAR_THRESHOLD`) selama ≥ `1.5` detik (`YAWN_S`) dengan masa jeda `4.0` detik (`YAWN_COOLDOWN_S`), tercatat sebagai `YAWN`, status menampilkan `WARNING: YAWNING`, dan *Fatigue Score* naik `+15`.

3. **Deteksi Kepala Menunduk / Mengangguk (*Head Pitch*)**
   - Memantau pergeseran vertikal ujung hidung relatif terhadap dahi dan dagu (`pitch_ratio`).
   - Jika penyimpangan melebihi `0.10` (`PITCH_DEV_THRESHOLD`) dari *baseline* selama ≥ `1.0` detik (`PITCH_ABNORMAL_S`), tercatat sebagai `HEAD_NOD`, status menjadi `WARNING: HEAD NODDING`, dan *Fatigue Score* naik `+5`.
   - Jika pengguna belum menjalankan kalibrasi manual, *baseline* kepala dihitung otomatis dari `30` sampel wajah pertama (`PITCH_AUTO_SAMPLES`).

4. **Skor Kelelahan Kumulatif (*Fatigue Score* 0–100%)**
   - Skor meningkat setiap terjadi `MICROSLEEP` (`+40`), `YAWN` (`+15`), atau `HEAD_NOD` (`+5`).
   - Skor perlahan turun (`-1.0` setiap `2.0` detik) hanya ketika status kembali `NORMAL`.
   - Jika skor melewati `70%` (`FATIGUE_WARN`), muncul peringatan **HIGH FATIGUE** dan event `HIGH_FATIGUE` dicatat (dengan *hysteresis* `60%` agar peringatan tidak berulang terus-menerus).

5. **Kalibrasi Personal 3 Detik (`Calibrate (3s)`)**
   - Mengukur kondisi wajah normal pengguna selama `3.0` detik (`CALIB_DURATION_S`, minimal `10` sampel wajah) menggunakan nilai median agar tahan terhadap kedipan mata biasa.
   - Menyesuaikan ambang batas EAR personal: `min(0.30, max(0.10, baseline_ear * 0.75))` serta memperbarui *baseline* kemiringan kepala.
   - Sebelum kalibrasi dijalankan, aplikasi memakai ambang default `0.21` (`DEFAULT_EAR_THRESHOLD`).

6. **Night Mode (CLAHE)**
   - Opsi *switch* **Night Mode (CLAHE)** meningkatkan kontras pencahayaan rendah menggunakan CLAHE pada channel `L` di ruang warna `LAB` sebelum wajah diproses oleh MediaPipe.

7. **Alarm Audio Otomatis & Non-Blocking**
   - Memutar file `assets/alarm.wav` secara berulang (*looping*) via `pygame.mixer` saat status `DANGER`.
   - Jika `assets/alarm.wav` belum ada, file nada beep `880 Hz` akan dibuat otomatis saat startup. Tersedia juga tombol *switch* **Mute Alarm**.

8. **Logging Sesi & Ringkasan Otomatis**
   - Event (`CALIBRATION`, `YAWN`, `MICROSLEEP`, `HIGH_FATIGUE`, `HEAD_NOD`) disimpan ke `logs/session_logs.csv`.
   - Saat kamera dihentikan (**Stop Camera**), ringkasan sesi (tanggal, rata-rata FPS, durasi, total yawn, microsleep, dan alert high fatigue) ditampilkan di UI dan ditambahkan ke `logs/session_summary.txt`.

---

## Struktur Folder & Fungsi File

```text
vigildrive/
├── main.py                  # Entry point aplikasi (menyiapkan alarm.wav, folder logs/, dan menjalankan GUI)
├── requirements.txt         # Daftar dependensi dengan versi yang di-pin
├── README.md                # Ringkasan singkat bawaan repository
├── PANDUAN.md               # Penjelasan lengkap & panduan menjalankan project ini
├── assets/
│   └── alarm.wav            # Audio alarm 880 Hz (dibuat otomatis jika belum ada)
├── logs/
│   ├── session_logs.csv     # Log event per sesi (otomatis dibuat saat runtime)
│   └── session_summary.txt  # Ringkasan akhir sesi saat Stop Camera ditekan
├── core/
│   ├── vision_engine.py     # CLAHE Night Mode, MediaPipe Face Mesh, perhitungan EAR/MAR/Pitch & gambar kontur
│   ├── detector_logic.py    # State machine berbasis waktu (wall-clock), kalibrasi, fatigue score, status & event
│   ├── audio_utils.py       # Generator alarm.wav (wave + struct) & pemutar audio non-blocking (pygame)
│   └── logger.py            # Penulis log CSV dan ringkasan sesi
└── ui/
    └── app_window.py        # Dashboard CustomTkinter & background thread VideoWorker untuk kamera
```

---

## Prasyarat Penting Sebelum Menjalankan

1. **Python 3.10 – 3.12** (wajib sesuai `README.md`).
   - Jangan gunakan Python 3.9 bawaan macOS (`/usr/bin/python3`), karena versi Python tersebut memakai Tk 8.5 yang usang dan tidak sesuai spesifikasi project.
2. **Webcam** terhubung dan memiliki izin akses kamera (di macOS, pastikan aplikasi Terminal / IDE yang dipakai diizinkan mengakses kamera pada *System Settings → Privacy & Security → Camera*).
3. **Versi Library Harus Sesuai `requirements.txt`**:
   - `mediapipe==0.10.14` (wajib, karena `core/vision_engine.py` memakai API `mp.solutions.face_mesh` yang sudah dihapus pada versi MediaPipe terbaru seperti `0.10.35`).
   - `numpy<2` dan `opencv-python>=4.8,<4.11` (kompatibel dengan `mediapipe==0.10.14`).
   - `scipy>=1.10`, `customtkinter>=5.2.0`, `Pillow>=10.0`, `pygame>=2.5`.

---

## Cara Instalasi & Menjalankan

### Opsi 1 — Menggunakan `uv` (Direkomendasikan untuk macOS / Apple Silicon)

Jika `uv` sudah terpasang di sistem Anda:

1. Masuk ke folder project:
   ```bash
   cd /Users/aditiyapratama/Downloads/vigildrive
   ```
2. Buat ulang virtual environment `.venv` menggunakan Python 3.12 (atau 3.11):
   ```bash
   uv venv --clear --python 3.12
   ```
   *(Jika tampilan UI `customtkinter` di Python 3.12 / Tk 9.0 terasa ada kendala di macOS, Anda bisa memakai `--python 3.11`.)*
3. Install seluruh dependensi dari `requirements.txt`:
   ```bash
   uv pip install -r requirements.txt
   ```
4. Jalankan aplikasi:
   ```bash
   .venv/bin/python main.py
   ```

---

### Opsi 2 — Menggunakan `venv` + `pip` Standar

#### macOS / Linux
Pastikan memakai `python3.11` atau `python3.12` (bukan Python 3.9):

```bash
cd /Users/aditiyapratama/Downloads/vigildrive
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

#### Windows (PowerShell / CMD)
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

---

## Cara Menggunakan Aplikasi

1. Jalankan `main.py` hingga jendela **VigilDrive** terbuka.
2. Pilih urutan kamera pada dropdown **Camera Source** (misalnya `Camera 0 (...)` atau `Camera 1 (...)`). Klik tombol **↻** jika ingin scan ulang kamera yang baru terhubung/terputus.
3. Klik **Start Camera** untuk menyalakan webcam. Saat kamera sedang berjalan, Anda tetap bisa mengganti pilihan di **Camera Source** untuk berpindah kamera secara *real-time* (indeks kamera aktif juga tampil sebagai `Cam: <index>` di pojok kiri atas video).
4. Klik **Calibrate (3s)** sambil menatap lurus ke kamera dengan mata terbuka normal selama 3 detik agar ambang batas EAR dan posisi kepala disesuaikan dengan wajah Anda.
5. Uji atau gunakan aplikasi:
   - Panel kanan menampilkan **Fatigue Score (%)**, **Microsleep Count**, **Yawn Count**, **Session Duration**, dan daftar **Recent Events**.
   - Aktifkan **Night Mode (CLAHE)** jika kondisi cahaya ruangan/kabin redup.
   - Aktifkan **Mute Alarm** jika ingin menonaktifkan suara alarm tanpa mematikan deteksi.
6. Klik **Stop Camera** untuk menghentikan kamera dan melihat ringkasan sesi pada panel log (serta menyimpannya ke `logs/session_summary.txt`).

---

## Parameter yang Bisa Di-tuning

Semua ambang batas deteksi berada di bagian atas [core/detector_logic.py](core/detector_logic.py):

| Konstanta | Default | Fungsi |
| :--- | :--- | :--- |
| `DEFAULT_EAR_THRESHOLD` | `0.21` | Ambang EAR sebelum kalibrasi dilakukan |
| `EAR_CALIB_FACTOR` | `0.75` | Pengali dari median EAR hasil kalibrasi |
| `EYES_CLOSING_WARN_S` | `0.5` | Durasi mata tertutup (detik) untuk memicu `WARNING` |
| `MICROSLEEP_S` | `1.5` | Durasi mata tertutup (detik) untuk memicu `DANGER: MICROSLEEP` |
| `MAR_THRESHOLD` | `0.65` | Ambang MAR untuk mendeteksi mulut terbuka saat menguap |
| `YAWN_S` | `1.5` | Durasi minimal mulut terbuka (detik) agar dihitung sebagai menguap |
| `PITCH_DEV_THRESHOLD` | `0.10` | Deviasi rasio posisi hidung dari baseline untuk deteksi kepala menunduk |
| `FATIGUE_WARN` | `70.0` | Batas persentase skor untuk peringatan `HIGH FATIGUE` |

---

## Troubleshooting Singkat

- **`ModuleNotFoundError: No module named 'customtkinter'`**  
  Artinya dependensi belum ter-install di environment aktif, atau Anda menjalankan di luar `.venv`. Pastikan `.venv` sudah ter-install `requirements.txt` dan jalankan menggunakan `.venv/bin/python main.py`.
- **`AttributeError: module 'mediapipe' has no attribute 'solutions'`**  
  Versi `mediapipe` yang terpakai terlalu baru (misalnya `0.10.35`). Pastikan memakai `mediapipe==0.10.14` di dalam `.venv`.
- **`ERROR: Cannot open camera...`**  
  Kamera sedang dipakai aplikasi lain, kamera indeks `0` tidak tersedia, atau izin akses kamera di macOS belum diberikan kepada Terminal/IDE yang menjalankan script.
