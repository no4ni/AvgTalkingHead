# AvgTalkingHead

Audio-driven talking head video synthesis (`256x256` & `512x512`) powered by multi-frame retrieval, 478-point Delaunay mesh warping, and sliding-window texture synthesis.


## Preview (Mode 1 vs Mode 2 on Black Background)

| Mode 1 (`256x256`, Fast Retrieval) | Mode 2 (`512x512`, 3s Window + Delaunay Mesh) |
| :---: | :---: |
| ![Mode 1 256x256](examples/preview_mode1_256.png) | ![Mode 2 512x512](examples/preview_mode2_512.png) |

[Пример видео](https://rutube.ru/video/748eba88a3192ca572f178703f277134/)

## Features

- **Two Rendering Modes (`--mode 1 | 2 | both`)**:
  - **Mode 1 (`--mode 1`)**: Fast real-time retrieval & blending (`256x256`) with rigid skull alignment, lip inertia, and natural head motion.
  - **Mode 2 (`--mode 2 --out_size 512`)**: High-definition `512x512` synthesis using a 3-second sliding-window texture average, 938-triangle Delaunay mesh warping, rigid skull stabilization (`estimateAffinePartial2D`), multi-step triangle gap filling, and `CLAHE + Unsharp` enhancement.
- **Transparent Circular Overlay (`--alpha`)**: Exports `VP9` WebM with alpha channel (`yuva420p`) and soft glowing circular border using `MiDaS` human segmentation.
- **Vocal-Only Articulation (`--vocal_only`)**: Band-pass filters vocal frequencies (`220-3600 Hz` by default) + accompaniment noise gate for lip-sync analysis while keeping the full original audio track in the output video.
- **Anonymized Dataset Pipeline**: Includes scripts (`collect.py`, `dedup.py`, `anonymize_db.py`, `clean_db.py`, `apply_wb.py`) to build and anonymize custom SQLite face databases.

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/AvgTalkingHead.git
cd AvgTalkingHead
pip install -r requirements.txt
```

Make sure `ffmpeg` is installed and available in your `PATH`.

## Dataset Setup (GitHub Releases)

Because the prebuilt anonymized face database exceeds GitHub's 100 MB file limit, it is distributed via **GitHub Releases**:

1. Open the **[Releases](../../releases)** page of this repository.
2. Download **`groups_anon.db`** (~389 MB).
3. Place it into `data/groups_anon.db` (the default `--db` path).

## Quick Start

### 1. HD Talking Head (`512x512`, Mode 2)
```bash
python generate2.py --mode 2 --out_size 512 --audio examples/demo_speech.wav --out out_512.mp4
```

### 2. Transparent WebM Circle (`512x512`, `yuva420p`)
```bash
python generate2.py --mode 2 --out_size 512 --alpha --audio examples/demo_speech.wav --out circle_512.webm
```

### 3. Music Track with Vocal-Only Lip Sync
```bash
python generate2.py --mode 2 --out_size 512 --alpha --vocal_only --audio song.wav --out singing_circle.webm
```

## CLI Reference (`generate2.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--audio` | `—` | Path to input audio file (WAV/MP3/OGG/etc.) |
| `--db` | `'data/groups_anon.db'` | Path to SQLite face database |
| `--out` | `'out.mp4'` | Output video path (.mp4 or .webm) |
| `--fps` | `CFG.get('video_fps', 25.0)` | Output video frame rate |
| `--temporal_alpha` | `0.92` | Temporal smoothing factor between consecutive frames |
| `--target_color` | `'auto'` | auto (медиана пула), none или B,G,R |
| `--gender` | `'auto'` | Speaker voice/face profile filter (auto, female, male) |
| `--speaker_pool` | `1200` | Number of candidate frames selected for the speaker pool |
| `--rms_threshold` | `0.02` | Silence RMS energy threshold for closed-mouth gating |
| `--top_k_retrieve` | `100` | Top-K nearest audio embedding candidates retrieved per frame |
| `--top_n_blend` | `20` | Top-N candidates blended for background/mouth synthesis |
| `--max_rigid_dist` | `28.0` | Max allowed rigid skull landmark distance during candidate filtering |
| `--top1_rigid_dist` | `16.0` | Max allowed rigid skull jump for top-1 anchor frame |
| `--lip_inertia_weight` | `0.45` | Weight of lip trajectory smoothness penalty |
| `--lip_inertia_scale` | `14.0` | Scale factor for lip trajectory smoothness penalty |
| `--head_motion` | `1.0` | Амплитуда живых поворотов головы (0 = выкл) |
| `--head_pose_weight` | `0.28` | Вес совпадения позы головы при отборе |
| `--alpha` | `False` | Сохранить с прозрачным фоном в WebM (VP9 yuva420p) |
| `--bg_model` | `'u2net_human_seg'` | Модель rembg для маски человека |
| `--mode` | `'1'` | Режим рендера: 1 = быстрый базовый, 2 = 3-сек текстура окна + жёсткий череп, both = оба варианта |
| `--mesh_window` | `3.0` | Окно усреднения текстуры лица для 2-го варианта (сек) |
| `--sharpen` | `1.0` | Сила постобработки чёткости и контраста (0 = выкл, 1.0 = норма, 1.5 = ярко) |
| `--out_size` | `512` | Разрешение выходного видео для 2-го варианта (например 256 или 512) |
| `--vocal_only` | `False` | Фильтровать только частоты вокала (220-3600 Гц) для анализа губ, оставляя исходный звук на выходе |
| `--vocal_band` | `'220,3600'` | Полоса частот вокала в Гц (low,high) при --vocal_only |

## Project Structure

- `generate2.py` — Main talking head generator (Modes 1 & 2, head motion, `--alpha` WebM circle, `--vocal_only`).
- `generate.py` — Baseline audio-driven retrieval generator.
- `collect.py` — Extracts aligned `256x256` face crops, 478 MediaPipe landmarks, and 40-D audio embeddings into SQLite.
- `dedup.py` — Groups and averages frames by quantized lip/eye geometry.
- `anonymize_db.py` — Blends distinct identities into an anonymized database.
- `clean_db.py` & `apply_wb.py` — Removes corrupted frames and normalizes skin white balance.
- `config.json` — Default audio/video parameters (`16 kHz`, `25 fps`, `crop_size: 256`).

## License

MIT License — see [LICENSE](LICENSE).
