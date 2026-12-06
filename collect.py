"""collect.py — видео -> raw SQLite (q, img_jpg, audio_emb).

Схема:
1. FaceDetector (full_range) находит лицо на кадре.
2. Вырезаем кроп с паддингом.
3. FaceLandmarker ищет 478 точек на кропе.
4. Координаты пересчитываются в систему исходного кадра.
5. Выравнивание по глазам, кроп 256x256, точки в 256x256 (uint8).
6. Аудио-окно 30 мс вокруг кадра -> log-mel эмбеддинг.
7. JPG-сжатие и запись в SQLite базу.
"""
import os
import sys
import contextlib

# --- Подавление логов TensorFlow/MediaPipe (ДО их импорта!) ---
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["GLOG_logtostderr"] = "0"
os.environ["ABSL_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import argparse
import json
import subprocess
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

@contextlib.contextmanager
def suppress_stderr():
    stderr_fd = sys.stderr.fileno()
    with open(os.devnull, 'w') as devnull:
        old_stderr = os.dup(stderr_fd)
        os.dup2(devnull.fileno(), stderr_fd)
        try: yield
        finally:
            os.dup2(old_stderr, stderr_fd)
            os.close(old_stderr)

CFG_PATH = Path(__file__).parent / "config.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))

_MODEL_LM = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
_MODEL_DET = Path(__file__).resolve().parent / "models" / "blaze_face_full_range.tflite"

_FACE_LANDMARKER = None
_FACE_DETECTOR = None

def _get_landmarker():
    global _FACE_LANDMARKER
    if _FACE_LANDMARKER is not None: return _FACE_LANDMARKER
    try:
        base_options = mp_python.BaseOptions(model_asset_path=str(_MODEL_LM))
        options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1, running_mode=vision.RunningMode.IMAGE)
        with suppress_stderr(): _FACE_LANDMARKER = vision.FaceLandmarker.create_from_options(options)
        return _FACE_LANDMARKER
    except Exception as e:
        print(f"FaceLandmarker init error: {e}", file=sys.stderr); _FACE_LANDMARKER = False; return None

def _get_detector():
    global _FACE_DETECTOR
    if _FACE_DETECTOR is not None: return _FACE_DETECTOR
    try:
        base_options = mp_python.BaseOptions(model_asset_path=str(_MODEL_DET))
        options = vision.FaceDetectorOptions(base_options=base_options, running_mode=vision.RunningMode.IMAGE)
        with suppress_stderr(): _FACE_DETECTOR = vision.FaceDetector.create_from_options(options)
        return _FACE_DETECTOR
    except Exception as e:
        print(f"FaceDetector init error: {e}", file=sys.stderr); _FACE_DETECTOR = False; return None

def close_models():
    global _FACE_LANDMARKER, _FACE_DETECTOR
    try:
        if _FACE_LANDMARKER: 
            with suppress_stderr(): _FACE_LANDMARKER.close()
    except: pass
    try:
        if _FACE_DETECTOR: 
            with suppress_stderr(): _FACE_DETECTOR.close()
    except: pass
    _FACE_LANDMARKER = None
    _FACE_DETECTOR = None

def detect_face(img_bgr):
    det, lm = _get_detector(), _get_landmarker()
    if det is None or lm is None: return None
    try:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with suppress_stderr(): det_res = det.detect(mp_image)
        if len(det_res.detections) != 1: return None
            
        bb = det_res.detections[0].bounding_box
        h, w = img_bgr.shape[:2]
        x, y, bw, bh = bb.origin_x, bb.origin_y, bb.width, bb.height
        px, py = int(bw * 0.4), int(bh * 0.4)
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(w, x + bw + px), min(h, y + bh + py)
        crop = img_bgr[y0:y1, x0:x1]
        if crop.size == 0: return None
        
        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        with suppress_stderr(): lm_res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_crop))
        if not lm_res.face_landmarks: return None
            
        ch, cw = crop.shape[:2]
        return np.array([[x0 + p.x * cw, y0 + p.y * ch] for p in lm_res.face_landmarks[0]], dtype=np.float32)
    except Exception: return None


_FB_CACHE = {}
def audio_embed(pcm, sr=16000, n_mels=80, n_fft=512, hop=160):
    if len(pcm) < n_fft: pcm = np.pad(pcm, (0, n_fft - len(pcm)))
    x = pcm.astype(np.float32) / 32768.0
    if (sr, n_fft, n_mels) not in _FB_CACHE: _FB_CACHE[(sr, n_fft, n_mels)] = _mel_filterbank(sr, n_fft, n_mels)
    fb = _FB_CACHE[(sr, n_fft, n_mels)]
    win = np.hanning(n_fft).astype(np.float32)
    frames = [np.log(fb @ (np.abs(np.fft.rfft(x[s:s+n_fft] * win)) ** 2) + 1e-8) for s in range(0, len(x) - n_fft + 1, hop)]
    return np.mean(np.stack(frames), axis=0).astype(np.float32) if frames else np.zeros(n_mels, np.float32)

def align_face(img, lm, size=256, pad=0.25):
    eye_center = (lm[33] + lm[263]) / 2.0
    mouth_center = (lm[61] + lm[291]) / 2.0
    dx, dy = eye_center[0] - mouth_center[0], eye_center[1] - mouth_center[1]
    angle = np.clip(np.degrees(np.arctan2(dx, -dy)), -45, 45)
    
    min_x, min_y, max_x, max_y = np.min(lm[:,0]), np.min(lm[:,1]), np.max(lm[:,0]), np.max(lm[:,1])
    cx, cy = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    
    M_rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    lm_ones = np.hstack([lm, np.ones((len(lm), 1), np.float32)])
    lm_rot = (M_rot @ lm_ones.T).T
    
    min_x_rot, min_y_rot, max_x_rot, max_y_rot = np.min(lm_rot[:,0]), np.min(lm_rot[:,1]), np.max(lm_rot[:,0]), np.max(lm_rot[:,1])
    cx_rot, cy_rot = (min_x_rot + max_x_rot) / 2.0, (min_y_rot + max_y_rot) / 2.0
    max_dim = max(max_x_rot - min_x_rot, max_y_rot - min_y_rot)
    scale = size / (max_dim * (1.0 + pad))
    
    M_scale = np.array([[scale, 0, size/2.0 - cx_rot*scale], [0, scale, size/2.0 - cy_rot*scale]], dtype=np.float32)
    M_total = np.vstack([M_scale, [0, 0, 1]]) @ np.vstack([M_rot, [0, 0, 1]])
    M_total_2x3 = M_total[:2, :]

    out = cv2.warpAffine(img, M_total_2x3, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    mask = np.ones(img.shape[:2], dtype=np.float32)
    mask_w = cv2.warpAffine(mask, M_total_2x3, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask_w = cv2.GaussianBlur(mask_w, (51, 51), 0)[..., np.newaxis]
    gray = np.full_like(out, 180, dtype=np.uint8)
    out = (out * mask_w + gray * (1 - mask_w)).astype(np.uint8)
    return out, (M_total_2x3 @ lm_ones.T).T

def extract_audio(video_path, sr=16000):
    p = subprocess.run(["ffmpeg", "-y", "-i", str(video_path), "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1", "-"], capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.int16) if p.returncode == 0 else np.array([], dtype=np.int16)

def _mel_filterbank(sr, n_fft, n_mels, fmin=80.0, fmax=4000.0):
    def hz2mel(h): return 2595.0 * np.log10(1.0 + h / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    bins = np.floor((n_fft + 1) * mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)) / sr).astype(int)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        for k in range(l, c):
            if c > l: fb[i, k] = (k - l) / (c - l)
        for k in range(c, r):
            if r > c: fb[i, k] = (r - k) / (r - c)
    return fb

def process_video(video, cur, max_frames=None, stride=1):
    video = Path(video)
    cur.execute("SELECT 1 FROM processed_videos WHERE name=?", (video.name,))
    if cur.fetchone(): print(f"[skip] {video.name} уже обработан", flush=True); return 0

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened(): return 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    sr = int(CFG["audio_sample_rate"])
    win = int(round(CFG["audio_window_ms"] * sr / 1000.0))
    audio = extract_audio(video, sr=sr)
    if len(audio) == 0: print(f"[skip] {video.name}: нет аудио", flush=True); cap.release(); return 0

    print(f"{video.name}: fps={fps:.2f}, audio={len(audio)/sr:.2f}s", flush=True)
    frame_idx, added = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            if frame_idx % stride != 0: frame_idx += 1; continue
            if max_frames is not None and added >= max_frames: break
            if frame_idx % 100 == 0: print(f"  кадр {frame_idx}...", flush=True)

            lm = detect_face(frame)
            if lm is not None:
                img_al, lm_al = align_face(frame, lm, size=int(CFG["crop_size"]))
                q = np.clip(np.round(lm_al), 0, 255).astype(np.uint8)
                
                c = int(round((frame_idx / fps) * sr))
                a = audio[max(0, c - win // 2) : max(0, c - win // 2) + win]
                if len(a) < win: a = np.pad(a, (0, win - len(a)))
                emb = audio_embed(a, sr=sr)

                _, jpg = cv2.imencode('.jpg', img_al, [cv2.IMWRITE_JPEG_QUALITY, 90])
                cur.execute("INSERT INTO raw (q, img_jpg, audio_emb) VALUES (?, ?, ?)", 
                            (q.tobytes(), jpg.tobytes(), emb.tobytes()))
                added += 1
            frame_idx += 1
    except KeyboardInterrupt:
        print(f"\n[!] Прервано, сохранено {added} кадров", flush=True)
    finally:
        cap.release()

    if added > 0:
        cur.execute("INSERT INTO processed_videos (name) VALUES (?)", (video.name,))
    print(f"[done] {video.name}: {added} кадров", flush=True)
    return added

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    db_path = Path(__file__).parent / "data/raw.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS raw (q BLOB, img_jpg BLOB, audio_emb BLOB)")
    cur.execute("CREATE TABLE IF NOT EXISTS processed_videos (name TEXT PRIMARY KEY)")
    con.commit()

    src = Path(args.src)
    videos = sorted([p for p in src.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm"}]) if src.is_dir() else [src]

    total = 0
    try:
        for v in videos:
            total += process_video(v, cur, stride=args.stride)
            con.commit()
    finally:
        close_models()
        con.close()
    print(f"Итого: {total}", flush=True)

if __name__ == "__main__":
    main()