"""make_video.py — главный скрипт. Принимает только звук, выдает готовое видео 24fps."""
import argparse
import subprocess
import cv2
import numpy as np
import os
import sys
from pathlib import Path

# Импортируем генератор (он в той же папке)
sys.path.append(str(Path(__file__).parent))
import generate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="Путь к аудиофайлу")
    ap.add_argument("--out", default="final_video.mp4", help="Выходной файл")
    args = ap.parse_args()

    base_dir = Path(__file__).parent
    audio_path = Path(args.audio).absolute()
    if not audio_path.exists():
        print(f"Аудиофайл не найден: {audio_path}", file=sys.stderr)
        sys.exit(1)
    
    # 1. Генерируем 60fps видео (вызываем generate.main напрямую)
    temp_60fps = base_dir / "data" / "temp_60fps.mp4"
    print("1/3 Генерация 60fps видео...", flush=True)
    
    old_argv = sys.argv
    sys.argv = [
        "generate.py",
        "--audio", str(audio_path),
        "--db", str(base_dir / "data/groups_copy.db"),
        "--out", str(temp_60fps),
        "--fps", "60",
        "--target_color", "none"
    ]
    try:
        generate.main()
    finally:
        sys.argv = old_argv
    
    # generate.py создает temp_60fps_with_audio.mp4 и удаляет temp_60fps.mp4
    video_60 = base_dir / "data" / "temp_60fps_with_audio.mp4"
    if not video_60.exists():
        print(f"Ошибка: видео {video_60} не создалось", file=sys.stderr)
        sys.exit(1)
    
    # 2. Блендинг в 24fps
    print("2/3 Блендинг в 24fps...", flush=True)
    cap = cv2.VideoCapture(str(video_60))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    
    fps_in = 60
    fps_out = 24
    total_in = len(frames)
    total_out = int(total_in * fps_out / fps_in)
    
    temp_24fps = base_dir / "data" / "temp_24fps.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(temp_24fps), fourcc, fps_out, (256, 256))
    
    for i in range(total_out):
        f_idx = i * (fps_in / fps_out)
        f0 = int(np.floor(f_idx))
        f1 = int(np.ceil(f_idx))
        alpha = f_idx - f0
        
        if f0 >= total_in: break
        frame0 = frames[f0].astype(np.float32)
        
        if f1 < total_in and f0 != f1:
            frame1 = frames[f1].astype(np.float32)
            blended = frame0 * (1.0 - alpha) + frame1 * alpha
        else:
            blended = frame0
            
        out.write(np.clip(blended, 0, 255).astype(np.uint8))
        
    out.release()
    
    # 3. Добавляем звук
    print("3/3 Добавление звука...", flush=True)
    final_out = Path(args.out).absolute()
    cmd = [
        "ffmpeg", "-y",
        "-i", str(temp_24fps),
        "-i", str(audio_path),
        "-c:v", "copy", "-c:a", "aac",
        "-shortest", str(final_out)
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    
    # Уборка
    try: video_60.unlink()
    except: pass
    try: temp_24fps.unlink()
    except: pass
    
    print(f"[done] Готовое видео: {final_out}", flush=True)

if __name__ == "__main__":
    main()