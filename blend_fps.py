import cv2
import numpy as np
import subprocess
import os
from pathlib import Path

video_in = str(Path(__file__).resolve().parent / "data" / "out_60fps_with_audio.mp4")
audio_in = str(Path(__file__).resolve().parent / "data" / "brain_10s_real.wav")
tmp_out = str(Path(__file__).resolve().parent / "data" / "tmp_24fps.mp4")
final_out = str(Path(__file__).resolve().parent / "data" / "out_24fps_blended.mp4")

print("Читаем 60fps видео...", flush=True)
cap = cv2.VideoCapture(video_in)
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
print(f"Входных кадров: {total_in}, выходных кадров: {total_out}", flush=True)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(tmp_out, fourcc, fps_out, (256, 256))

for i in range(total_out):
    # Позиция текущего 24fps кадра во времени (в секундах)
    # Находим соответствие в 60fps видео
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
    
    if i % 50 == 0:
        print(f"Смешано {i}/{total_out}...", flush=True)

out.release()

print("Склеиваем со звуком...", flush=True)
cmd = ["ffmpeg", "-y", "-i", tmp_out, "-i", audio_in, "-c:v", "copy", "-c:a", "aac", "-shortest", final_out]
try:
    subprocess.run(cmd, check=True, capture_output=True)
    os.remove(tmp_out)
    print(f"[done] {final_out}", flush=True)
except subprocess.CalledProcessError as e:
    print(f"Ошибка склейки: {e}", flush=True)