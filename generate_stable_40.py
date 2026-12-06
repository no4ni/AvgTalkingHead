"""generate.py — аудио -> видео 256x256 (EMA-сглаживание 0.85)."""
import argparse
import json
import subprocess
import sys
import os
import sqlite3
from pathlib import Path

import numpy as np
import cv2

CFG_PATH = Path(__file__).parent / "config.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {}

def extract_audio(path, sr=16000):
    cmd = ["ffmpeg", "-y", "-i", str(path), "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0: raise RuntimeError("ffmpeg audio error")
    return np.frombuffer(p.stdout, dtype=np.int16)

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

_FB_CACHE = {}
def audio_embed(pcm, sr=16000, n_mels=80, n_fft=512, hop=160):
    if len(pcm) < n_fft: pcm = np.pad(pcm, (0, n_fft - len(pcm)))
    x = pcm.astype(np.float32) / 32768.0
    if (sr, n_fft, n_mels) not in _FB_CACHE: _FB_CACHE[(sr, n_fft, n_mels)] = _mel_filterbank(sr, n_fft, n_mels)
    fb = _FB_CACHE[(sr, n_fft, n_mels)]
    win = np.hanning(n_fft).astype(np.float32)
    frames = [np.log(fb @ (np.abs(np.fft.rfft(x[s:s+n_fft] * win)) ** 2) + 1e-8) for s in range(0, len(x) - n_fft + 1, hop)]
    return np.mean(np.stack(frames), axis=0).astype(np.float32) if frames else np.zeros(n_mels, np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--db", default="data/groups.db")
    ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--fps", type=float, default=CFG.get("video_fps", 25.0))
    ap.add_argument("--temporal_alpha", type=float, default=0.85, help="Сглаживание по времени")
    ap.add_argument("--high_top1_weight", type=float, default=0.6, help="Вес топ-1 при сильном изменении губ")
    ap.add_argument("--lips_max_thresh", type=float, default=15.0, help="Максимальная разница губ для веса top1")
    ap.add_argument("--max_rigid_dist", type=float, default=30.0, help="Максимальное расстояние для пула 40")
    ap.add_argument("--top1_rigid_dist", type=float, default=15.0, help="Строгое расстояние для топ-1")
    ap.add_argument("--lip_bonus_weight", type=float, default=0.05, help="Бонус за движение губ")
    ap.add_argument("--lip_blend_weight", type=float, default=0.8, help="Вес топ-1 в области губ")
    ap.add_argument("--shape_weight", type=float, default=0.2, help="Вес формы головы (0-1)")
    ap.add_argument("--target_color", type=str, default="130,140,170", help="Целевой средний цвет B,G,R")
    ap.add_argument("--top_k_retrieve", type=int, default=100)
    ap.add_argument("--top_n_blend", type=int, default=80)
    ap.add_argument("--dist_scale", type=float, default=40.0)
    ap.add_argument("--weight_tau", type=float, default=0.1)
    ap.add_argument("--rms_threshold", type=float, default=0.02)
    ap.add_argument("--top1_weight", type=float, default=0.4, help="Вес топ-1 кадра")
    args = ap.parse_args()

    db_path = Path(args.db)
    if not db_path.is_absolute(): db_path = Path(__file__).parent / db_path
    if not db_path.exists(): print(f"Нет базы: {db_path}", file=sys.stderr); return

    print("Загрузка базы...", flush=True)
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("SELECT rowid, q, sum_emb FROM groups")
    
    rowids, embs, qs = [], [], []
    for r_id, q_blob, emb_blob in cur:
        rowids.append(r_id)
        qs.append(np.frombuffer(q_blob, dtype=np.uint8).reshape(-1))
        embs.append(np.frombuffer(emb_blob, dtype=np.float64).astype(np.float32))
    
    if not embs: print("База пуста", file=sys.stderr); return
    
    embs = np.stack(embs)
    qs = np.stack(qs).astype(np.float32)
    
    embs_norm = np.linalg.norm(embs, axis=1, keepdims=True); embs_norm[embs_norm == 0] = 1.0
    embs = embs / embs_norm
    n_db = len(embs)
    print(f"В базе: {n_db}", flush=True)

    sr = int(CFG.get("audio_sample_rate", 16000))
    win = int(round(CFG.get("audio_window_ms", 100) * sr / 1000.0))

    audio = extract_audio(args.audio, sr=sr)
    total_frames = int(len(audio) / sr * args.fps)
    print(f"Аудио: {len(audio)/sr:.2f}s -> {total_frames} кадров", flush=True)

    out_path = Path(args.out)
    if not out_path.is_absolute(): out_path = Path(__file__).parent / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, args.fps, (256, 256))
    if not out.isOpened(): print("Ошибка VideoWriter", file=sys.stderr); return

    k_retrieve = min(args.top_k_retrieve, n_db)
    k_blend = min(args.top_n_blend, k_retrieve)
    
    rigid_pts = [1, 6, 33, 168, 197, 234, 263, 454]
    rigid_idx = []
    for p in rigid_pts:
        rigid_idx.extend([p*2, p*2+1])
    
    prev_q = None
    prev_frame = None
    prev_top_idx = None
    prev_top1_lips_q = None
    prev_top_retrieve_idx = None
    boost_count = 0
    max_lips_dist = 0.0
    lips_dists_all = []
    
    for i in range(total_frames):
        lips_dist = 0.0
        c = int(i / args.fps * sr)
        a = audio[max(0, c - win // 2) : max(0, c - win // 2) + win]
        if len(a) < win: a = np.pad(a, (0, win - len(a)))

        rms = np.sqrt(np.mean(a.astype(np.float32)**2)) / 32768.0
        vol_scale = np.clip(rms / args.rms_threshold, 0.0, 1.0)
        
        emb = audio_embed(a, sr=sr)
        nn = np.linalg.norm(emb)
        if nn > 0: emb = emb / nn
        
        sims = (embs @ emb) * vol_scale
        
        # Ищем только по аудио
        valid_sims = np.maximum(sims, 0)
        top_retrieve_idx = np.argpartition(-valid_sims, k_retrieve - 1)[:k_retrieve]
        
        # Фильтр по жестким точкам (чтобы не прыгать на другого человека)
        if prev_q is not None:
            rigid_dists = np.linalg.norm(qs[top_retrieve_idx][:, rigid_idx] - prev_q[rigid_idx], axis=1)
            keep = rigid_dists < args.max_rigid_dist
            if np.sum(keep) >= k_blend:
                top_retrieve_idx = top_retrieve_idx[keep]
            else:
                # Если прошедших мало, берем просто самых близких по форме
                sort_idx = np.argsort(rigid_dists)
                top_retrieve_idx = top_retrieve_idx[sort_idx][:k_blend]
                
        k_blend_actual = min(k_blend, len(top_retrieve_idx))
        cand_qs = qs[top_retrieve_idx]
        # Консенсус по всем точкам
        dists = np.linalg.norm(cand_qs[:, None, :] - cand_qs[None, :, :], axis=-1)
        sum_dists = np.sum(np.sort(dists, axis=1)[:, :k_blend_actual], axis=1)
        center_idx = np.argmin(sum_dists)
        best_neighbors = np.argsort(dists[center_idx])[:k_blend_actual]
        top_idx = top_retrieve_idx[best_neighbors]
        
        # Сортируем по аудио с бонусом за губы
        lips_pts = [61, 291, 13, 14, 0, 17]
        lips_idx = []
        for p in lips_pts:
            lips_idx.extend([p*2, p*2+1])
            
        if prev_top1_lips_q is not None:
            cand_lips = qs[top_idx][:, lips_idx]
            lips_dists = np.linalg.norm(cand_lips - prev_top1_lips_q, axis=1)
            # Бонус тем, у кого губы сильнее отличаются (и есть звук)
            lip_bonus = lips_dists * vol_scale * args.lip_bonus_weight
            sort_scores = valid_sims[top_idx] + lip_bonus
        else:
            sort_scores = valid_sims[top_idx]
            
        top_idx = top_idx[np.argsort(-sort_scores)]
        
        # Строгая проверка для топ-1
        if prev_q is not None:
            top_rigid_dists = np.linalg.norm(qs[top_idx][:, rigid_idx] - prev_q[rigid_idx], axis=1)
            if top_rigid_dists[0] > args.top1_rigid_dist:
                good_mask = top_rigid_dists < args.top1_rigid_dist
                if np.sum(good_mask) > 0:
                    good_idx = top_idx[good_mask]
                    bad_idx = top_idx[~good_mask]
                    good_idx = good_idx[np.argsort(-valid_sims[good_idx])]
                    bad_idx = bad_idx[np.argsort(-valid_sims[bad_idx])]
                    top_idx = np.concatenate([good_idx, bad_idx])
        top_scores = valid_sims[top_idx]
        min_c, max_c = top_scores.min(), top_scores.max()
        top_norm = (top_scores - min_c) / (max_c - min_c) if max_c - min_c > 1e-6 else np.ones_like(top_scores)
        w = np.exp((top_norm - top_norm.max()) / args.weight_tau)
        w = w / w.sum()
        
        # Динамический вес топ-1 в зависимости от изменения дисперсии губ
        lips_pts = [61, 291, 13, 14, 0, 17]
        lips_idx = []
        for p in lips_pts:
            lips_idx.extend([p*2, p*2+1])
            
        curr_top1_q = qs[top_idx[0]]
        if prev_top1_lips_q is not None:
            lips_dist = np.linalg.norm(curr_top1_q[lips_idx] - prev_top1_lips_q)
            max_lips_dist = max(max_lips_dist, lips_dist)
            lips_dists_all.append(lips_dist)
            
            # Линейная интерполяция веса
            ratio = min(lips_dist / args.lips_max_thresh, 1.0)
            current_top1_weight = args.top1_weight + ratio * (args.high_top1_weight - args.top1_weight)
            boost_count += ratio
        else:
            current_top1_weight = args.top1_weight
            
        prev_top1_lips_q = curr_top1_q[lips_idx].copy()

        # Принудительно ставим вес топ-1, остальные масштабируем
        if k_blend_actual > 1:
            if w[1:].sum() > 0:
                w[1:] = w[1:] / w[1:].sum() * (1.0 - current_top1_weight)
            else:
                w[1:] = (1.0 - current_top1_weight) / (k_blend_actual - 1)
            w[0] = current_top1_weight
        else:
            w[0] = 1.0

        # Собираем картинку
        imgs = []
        for idx in top_idx:
            cur.execute("SELECT img_jpg FROM groups WHERE rowid=?", (rowids[idx],))
            jpg_blob = cur.fetchone()[0]
            imgs.append(cv2.imdecode(np.frombuffer(jpg_blob, np.uint8), cv2.IMREAD_COLOR))
        
        imgs = np.stack(imgs).astype(np.float32)
        blended = imgs[-1]
        for j in range(k_blend_actual - 1, 0, -1):
            blended = blended * (1.0 - w[j]) + imgs[j] * w[j]
            
        # Накладываем топ-1 с переменным весом (маска губ)
        top1_q = qs[top_idx[0]].reshape(478, 2)
        lip_pts = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409]
        lip_pts_array = top1_q[lip_pts].astype(np.int32)
        
        mask = np.zeros((256, 256), dtype=np.float32)
        cv2.fillPoly(mask, [cv2.convexHull(lip_pts_array)], 1.0)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        mask = mask[..., np.newaxis]  # 256x256x1
        
        # Вес топ-1: 0.8 в губах, 0.4 снаружи
        w_map = current_top1_weight + (args.lip_blend_weight - current_top1_weight) * mask
        
        blended = blended * (1.0 - w_map) + imgs[0] * w_map
        new_frame = np.clip(blended, 0, 255).astype(np.uint8)
        
        # EMA-сглаживание (85% старого + 15% нового)
        if prev_frame is None:
            frame = new_frame
        else:
            frame = (args.temporal_alpha * prev_frame.astype(np.float32) + (1.0 - args.temporal_alpha) * new_frame.astype(np.float32)).astype(np.uint8)
            
        # Цветокоррекция (White Balance)
        if args.target_color:
            target = np.array([float(x) for x in args.target_color.split(",")])
            curr_mean = frame.mean(axis=(0, 1))
            curr_mean = np.maximum(curr_mean, 1.0)
            gain = target / curr_mean
            frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        prev_frame = frame.copy()
        # Сглаживаем форму лица для предотвращения скачков поворота головы
        if prev_q is None:
            prev_q = qs[top_idx[0]].copy()
        else:
            prev_q = 0.8 * prev_q + 0.2 * qs[top_idx[0]]
        
        out.write(frame)

        if i % 50 == 0 or i >= total_frames - 2:
            print(f"  кадр {i}/{total_frames}: rowid={rowids[top_idx[0]]}, вес={w[0]:.2f}, lips={lips_dist:.1f}", flush=True)

    print(f"\n[stats] Всего кадров: {total_frames}", flush=True)
    print(f"[stats] Суммарный буст веса: {boost_count:.1f}", flush=True)
    print(f"[stats] Максимальное расстояние губ: {max_lips_dist:.2f} px", flush=True)
    if lips_dists_all:
        p25 = np.percentile(lips_dists_all, 25)
        p50 = np.percentile(lips_dists_all, 50)
        p75 = np.percentile(lips_dists_all, 75)
        print(f"[stats] Перцентили губ: 25%={p25:.2f}, 50%={p50:.2f}, 75%={p75:.2f}", flush=True)

    out.release()
    con.close()

    final_out = str(out_path).replace(".mp4", "_with_audio.mp4")
    cmd = ["ffmpeg", "-y", "-i", str(out_path), "-i", str(args.audio), "-c:v", "copy", "-c:a", "aac", "-shortest", final_out]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        os.remove(out_path)
        print(f"[done] {final_out}", flush=True)
    except subprocess.CalledProcessError:
        print(f"[done, без звука] {out_path}", flush=True)

if __name__ == "__main__":
    main()