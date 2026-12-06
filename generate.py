"""generate.py — аудио -> говорящая голова 256x256 (гибридный выбор + варпинг губ)."""
import argparse
import json
import subprocess
import sys
import os
import sqlite3
import wave
from pathlib import Path

import numpy as np
import cv2

CFG_PATH = Path(__file__).parent / "config.json"
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {}


def extract_audio(path, sr=16000):
    if str(path).lower().endswith(".wav"):
        with wave.open(str(path), "rb") as wf:
            n_ch, sw, fr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if n_ch > 1:
                pcm = pcm.reshape(-1, n_ch).mean(axis=1)
            if fr != sr and len(pcm) > 0:
                target_len = int(round(len(pcm) * sr / fr))
                pcm = np.interp(np.linspace(0, len(pcm) - 1, target_len), np.arange(len(pcm)), pcm)
            return pcm.astype(np.int16)
    cmd = ["ffmpeg", "-y", "-i", str(path), "-f", "s16le", "-acodec", "pcm_s16le", "-ar", str(sr), "-ac", "1", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg audio error")
    return np.frombuffer(p.stdout, dtype=np.int16)


def _mel_filterbank(sr, n_fft, n_mels, fmin=80.0, fmax=4000.0):
    def hz2mel(h):
        return 2595.0 * np.log10(1.0 + h / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    bins = np.floor((n_fft + 1) * mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)) / sr).astype(int)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        for k in range(l, c):
            if c > l:
                fb[i, k] = (k - l) / (c - l)
        for k in range(c, r):
            if r > c:
                fb[i, k] = (r - k) / (r - c)
    return fb


_FB_CACHE = {}


def audio_embed(pcm, sr=16000, n_mels=80, n_fft=512, hop=160):
    if len(pcm) < n_fft:
        pcm = np.pad(pcm, (0, n_fft - len(pcm)))
    x = pcm.astype(np.float32) / 32768.0
    if (sr, n_fft, n_mels) not in _FB_CACHE:
        _FB_CACHE[(sr, n_fft, n_mels)] = _mel_filterbank(sr, n_fft, n_mels)
    fb = _FB_CACHE[(sr, n_fft, n_mels)]
    win = np.hanning(n_fft).astype(np.float32)
    frames = [
        np.log(fb @ (np.abs(np.fft.rfft(x[s:s + n_fft] * win)) ** 2) + 1e-8)
        for s in range(0, len(x) - n_fft + 1, hop)
    ]
    return np.mean(np.stack(frames), axis=0).astype(np.float32) if frames else np.zeros(n_mels, np.float32)
def estimate_pitch_f0(pcm, sr=16000, rms_thresh=0.02):
    x = pcm.astype(np.float32) / 32768.0
    frame_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    min_lag = int(sr / 320.0)
    max_lag = int(sr / 75.0)
    f0s = []
    for s in range(0, len(x) - frame_len, hop):
        seg = x[s:s + frame_len]
        if float(np.sqrt(np.mean(seg ** 2))) < rms_thresh:
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1:]
        if ac[0] <= 1e-8:
            continue
        ac = ac / ac[0]
        peak_lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))
        if ac[peak_lag] > 0.35:
            f0s.append(sr / float(peak_lag))
    return float(np.median(f0s)) if f0s else 140.0


def _face_signature(qs_478):
    eye_w = np.linalg.norm(qs_478[:, 33] - qs_478[:, 263], axis=1) + 1e-5
    inner_eye = np.linalg.norm(qs_478[:, 133] - qs_478[:, 362], axis=1) / eye_w
    nose_h = np.linalg.norm(qs_478[:, 168] - qs_478[:, 2], axis=1) / eye_w
    nose_w = np.linalg.norm(qs_478[:, 129] - qs_478[:, 358], axis=1) / eye_w
    cheek_w = np.linalg.norm(qs_478[:, 234] - qs_478[:, 454], axis=1) / eye_w
    jaw_w = np.linalg.norm(qs_478[:, 172] - qs_478[:, 397], axis=1) / eye_w
    brow_w = np.linalg.norm(qs_478[:, 105] - qs_478[:, 334], axis=1) / eye_w
    brow_eye_l = np.linalg.norm(qs_478[:, 105] - qs_478[:, 159], axis=1) / eye_w
    brow_eye_r = np.linalg.norm(qs_478[:, 334] - qs_478[:, 386], axis=1) / eye_w
    mouth_w = np.linalg.norm(qs_478[:, 61] - qs_478[:, 291], axis=1) / eye_w
    upper_lip = np.linalg.norm(qs_478[:, 2] - qs_478[:, 0], axis=1) / eye_w
    jaw_len = np.linalg.norm(qs_478[:, 152] - qs_478[:, 2], axis=1) / eye_w
    return np.stack([
        inner_eye, nose_h, nose_w, cheek_w, jaw_w,
        brow_w, brow_eye_l, brow_eye_r, mouth_w, upper_lip, jaw_len,
    ], axis=1)


def _warp_triangle(img_src, img_dst, t_src, t_dst):
    r1 = cv2.boundingRect(np.float32([t_src]))
    r2 = cv2.boundingRect(np.float32([t_dst]))
    if r1[2] <= 0 or r1[3] <= 0 or r2[2] <= 0 or r2[3] <= 0:
        return
    t1_rect = [((t_src[i][0] - r1[0]), (t_src[i][1] - r1[1])) for i in range(3)]
    t2_rect = [((t_dst[i][0] - r2[0]), (t_dst[i][1] - r2[1])) for i in range(3)]
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0), 16, 0)
    img1_rect = img_src[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
    if img1_rect.size == 0:
        return
    M = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
    img2_rect = cv2.warpAffine(
        img1_rect, M, (r2[2], r2[3]), None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    dst_slice = img_dst[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]]
    if dst_slice.shape[:2] == img2_rect.shape[:2]:
        img_dst[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]] = dst_slice * (1.0 - mask) + img2_rect * mask


_MOUTH_TRIS = [
    (0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 6), (0, 6, 7), (0, 7, 1),
    (1, 8, 9), (1, 9, 2), (2, 9, 10), (2, 10, 3), (3, 10, 11), (3, 11, 4),
    (4, 11, 12), (4, 12, 5), (5, 12, 13), (5, 13, 6), (6, 13, 14), (6, 14, 7), (7, 14, 8), (7, 8, 1),
    (8, 15, 16), (8, 16, 9), (9, 16, 17), (9, 17, 10), (10, 17, 18), (10, 18, 11),
    (11, 18, 19), (11, 19, 12), (12, 19, 20), (12, 20, 13), (13, 20, 21), (13, 21, 14), (14, 21, 15), (14, 15, 8),
]
_MOUTH_LANDMARKS = [
    13,
    61, 40, 0, 270, 291, 321, 17, 181,
    57, 164, 287, 375, 152, 146,
    205, 2, 425, 436, 175, 216, 92,
]


def warp_mouth_to_target(base_img, src_q478, dst_q478, strength=0.72):
    # Считаем дельту губ в системе координат переносицы (точка 6),
    # чтобы поворот головы в dst_q478 не выворачивал треугольники наизнанку.
    src_anchor = src_q478.__getitem__(6)
    dst_anchor = dst_q478.__getitem__(6)
    src_pts = src_q478[_MOUTH_LANDMARKS].copy()
    rel_dst = (dst_q478[_MOUTH_LANDMARKS] - dst_anchor) + src_anchor
    dst_pts = src_pts + np.clip(rel_dst - src_pts, -9.0, 9.0) * float(strength)
    dst_pts[15:] = src_pts[15:]
    out = base_img.astype(np.float32).copy()
    src_f = base_img.astype(np.float32)
    for i0, i1, i2 in _MOUTH_TRIS:
        t_s = list((src_pts[i0], src_pts[i1], src_pts[i2]))
        t_d = list((dst_pts[i0], dst_pts[i1], dst_pts[i2]))
        # Проверка ориентации (знак площади) — защита от выворачивания треугольников
        area_s = (t_s[1][0] - t_s[0][0]) * (t_s[2][1] - t_s[0][1]) - (t_s[1][1] - t_s[0][1]) * (t_s[2][0] - t_s[0][0])
        area_d = (t_d[1][0] - t_d[0][0]) * (t_d[2][1] - t_d[0][1]) - (t_d[1][1] - t_d[0][1]) * (t_d[2][0] - t_d[0][0])
        if area_s * area_d <= 1e-3:
            continue
        _warp_triangle(src_f, out, t_s, t_d)
    return np.clip(out, 0, 255).astype(np.uint8)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--db", default="data/groups.db")
    ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--fps", type=float, default=CFG.get("video_fps", 25.0))
    ap.add_argument("--temporal_alpha", type=float, default=0.92)
    ap.add_argument("--target_color", type=str, default="auto", help="auto (медиана пула), none или B,G,R")
    ap.add_argument("--gender", default="auto", choices=list(("auto", "female", "male")))
    ap.add_argument("--speaker_pool", type=int, default=1200)
    ap.add_argument("--rms_threshold", type=float, default=0.02)
    ap.add_argument("--top_k_retrieve", type=int, default=100)
    ap.add_argument("--top_n_blend", type=int, default=20)
    ap.add_argument("--max_rigid_dist", type=float, default=28.0)
    ap.add_argument("--top1_rigid_dist", type=float, default=16.0)
    ap.add_argument("--lip_inertia_weight", type=float, default=0.45)
    ap.add_argument("--lip_inertia_scale", type=float, default=14.0)
    args = ap.parse_args()

    db_path = Path(args.db) if Path(args.db).is_absolute() else (Path(__file__).parent / args.db)
    if not db_path.exists():
        print(f"Нет базы: {db_path}", file=sys.stderr)
        return

    sr = int(CFG.get("audio_sample_rate", 16000))
    win = int(round(CFG.get("audio_window_ms", 100) * sr / 1000.0))

    audio = extract_audio(args.audio, sr=sr)
    f0 = estimate_pitch_f0(audio, sr=sr, rms_thresh=args.rms_threshold)
    detected_gender = ("female" if f0 >= 165.0 else "male") if args.gender == "auto" else args.gender
    print(f"Голос: F0={f0:.1f} Гц -> профиль спикера: {detected_gender}", flush=True)

    speech_embs = list()
    for s in range(0, max(1, len(audio) - win), win):
        seg = audio[s:s + win]
        rms = float(np.sqrt(np.mean((seg.astype(np.float32) / 32768.0) ** 2)))
        if rms >= args.rms_threshold:
            e = audio_embed(seg, sr=sr)
            n = np.linalg.norm(e)
            if n > 0:
                speech_embs.append(e / n)

    mean_voice_emb = np.mean(np.stack(speech_embs), axis=0) if speech_embs else None
    if mean_voice_emb is not None and np.linalg.norm(mean_voice_emb) > 0:
        mean_voice_emb /= np.linalg.norm(mean_voice_emb)

    print("Загрузка базы...", flush=True)
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("SELECT rowid, q, sum_emb FROM groups")

    rowids, embs, qs = list(), list(), list()
    for r_id, q_blob, emb_blob in cur:
        rowids.append(r_id)
        qs.append(np.frombuffer(q_blob, dtype=np.uint8).reshape(-1))
        embs.append(np.frombuffer(emb_blob, dtype=np.float64).astype(np.float32))

    if not embs:
        print("База пуста", file=sys.stderr)
        return

    rowids = np.array(rowids, dtype=np.int64)
    embs_raw = np.stack(embs)
    qs = np.stack(qs).astype(np.float32)

    low_band = np.mean(embs_raw[:, :12], axis=1)
    mid_high_band = np.mean(embs_raw[:, 16:48], axis=1)
    timbre_ratio = mid_high_band - low_band
    med_timbre = float(np.median(timbre_ratio))

    embs_norm = np.linalg.norm(embs_raw, axis=1, keepdims=True)
    embs_norm[embs_norm == 0] = 1.0
    embs = embs_raw / embs_norm

    if detected_gender == "female":
        gender_mask = timbre_ratio >= np.percentile(timbre_ratio, 45)
    else:
        gender_mask = timbre_ratio <= np.percentile(timbre_ratio, 55)

    qs_478 = qs.reshape(-1, 478, 2)
    sigs = _face_signature(qs_478)

    cand_indices = np.where(gender_mask).__getitem__(0)
    if len(cand_indices) == 0:
        cand_indices = np.arange(len(embs))
    if mean_voice_emb is not None:
        voice_scores = embs[cand_indices] @ mean_voice_emb
        top_k_anchor = min(600, len(cand_indices))
        top_local = np.argsort(-voice_scores)[:top_k_anchor]
        anchor_indices = cand_indices[top_local]
        anchor_sig = np.median(sigs[anchor_indices], axis=0)
    else:
        anchor_sig = np.median(sigs[cand_indices], axis=0)
    sig_dists = np.linalg.norm(sigs - anchor_sig, axis=1)
    timbre_penalty = np.where(gender_mask, 0.0, 0.15)
    # Сохраняем полный гендерный словарь фонем для богатой артикуляции губ,
    # а визуальные кадры берём из узкого пула одного спикера.
    phoneme_idx = np.where(gender_mask).__getitem__(0)
    if len(phoneme_idx) == 0:
        phoneme_idx = np.arange(len(embs))
    embs_phon = embs[phoneme_idx]
    qs_phon = qs_478[phoneme_idx]

    keep_idx = np.argsort(sig_dists + timbre_penalty)[:min(args.speaker_pool, len(embs))]
    rowids = rowids[keep_idx]
    embs = embs[keep_idx]
    qs_478 = qs_478[keep_idx]
    print(f"Отобран пул спикера ({detected_gender}): {len(embs)} кадров (медиана тембра БД={med_timbre:.2f})", flush=True)

    # Вычисляем эталонный цветовой профиль (LAB mean/std) по 24 кадрам пула спикера
    ref_lab_mean = None
    ref_lab_std = None
    if args.target_color and args.target_color.lower() != "none":
        sample_step = max(1, len(rowids) // 24)
        sample_labs = list()
        for s_rid in rowids[::sample_step][:24]:
            cur.execute("SELECT img_jpg FROM groups WHERE rowid=?", (int(s_rid),))
            s_blob = cur.fetchone().__getitem__(0)
            s_img = cv2.imdecode(np.frombuffer(s_blob, np.uint8), cv2.IMREAD_COLOR)
            if s_img is not None:
                s_lab = cv2.cvtColor(s_img, cv2.COLOR_BGR2LAB).astype(np.float32)
                sample_labs.append((s_lab.mean(axis=(0, 1)), s_lab.std(axis=(0, 1))))
        if sample_labs:
            ref_lab_mean = np.median(np.array(list((x.__getitem__(0) for x in sample_labs))), axis=0)
            ref_lab_std = np.median(np.array(list((x.__getitem__(1) for x in sample_labs))), axis=0)
        if args.target_color.lower() != "auto":
            t_bgr = np.uint8(np.clip(np.array(list((float(x) for x in args.target_color.split(",")))).reshape(1, 1, 3), 0, 255))
            ref_lab_mean = cv2.cvtColor(t_bgr, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(3)

    def _norm_frame_color(img_bgr):
        if ref_lab_mean is None:
            return img_bgr.astype(np.float32)
        lab_f = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        for ch in range(3):
            m = float(lab_f[:, :, ch].mean())
            s = float(lab_f[:, :, ch].std()) + 1e-4
            target_m = float(ref_lab_mean[ch])
            target_s = float(ref_lab_std[ch]) if ref_lab_std is not None else s
            # Хрому (A, B) выравниваем жёстче, чтобы убрать красный/синий сдвиг
            gain = float(np.clip(target_s / s, 0.72, 1.32)) if ch == 0 else float(np.clip(target_s / s, 0.60, 1.25))
            blend_k = 0.85 if ch == 0 else 0.95
            aligned = np.clip((lab_f[:, :, ch] - m) * gain + target_m, 0, 255)
            lab_f[:, :, ch] = lab_f[:, :, ch] * (1.0 - blend_k) + aligned * blend_k
        return cv2.cvtColor(np.clip(lab_f, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    total_frames = int(len(audio) / sr * args.fps)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (Path(__file__).parent / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (256, 256))
    if not out.isOpened():
        print("Ошибка VideoWriter", file=sys.stderr)
        return

    n_pool = len(embs)
    k_retrieve = min(args.top_k_retrieve, n_pool)
    k_blend = min(args.top_n_blend, k_retrieve)
    rigid_pts = list((1, 6, 33, 168, 197, 234, 263, 454))
    lips_pts = list((61, 291, 13, 14, 0, 17, 40, 270, 181, 321))
    lower_face_pts = list((61, 291, 13, 14, 0, 17, 152, 148, 176, 377, 400, 378))
    qs_flat = qs_478.reshape(n_pool, -1)

    prev_q = None
    prev_lips_q = None
    prev_target_q = None
    smooth_bg = None
    prev_frame = None
    ref_lum = None
    lips_steps = list()
    unique_rowids = set()

    for i in range(total_frames):
        c = int(i / args.fps * sr)
        a = audio[max(0, c - win // 2): max(0, c - win // 2) + win]
        if len(a) < win:
            a = np.pad(a, (0, win - len(a)))
        rms = float(np.sqrt(np.mean(a.astype(np.float32) ** 2)) / 32768.0)
        vol_scale = float(np.clip(rms / args.rms_threshold, 0.0, 1.0))

        emb = audio_embed(a, sr=sr)
        nn = np.linalg.norm(emb)
        if nn > 0:
            emb = emb / nn
        valid_sims = np.maximum((embs @ emb) * vol_scale, 0.0)

        top_retrieve_idx = np.argpartition(-valid_sims, k_retrieve - 1)[:k_retrieve]

        if prev_q is not None:
            rigid_dists = np.linalg.norm(
                (qs_478[top_retrieve_idx][:, rigid_pts] - prev_q[rigid_pts]).reshape(len(top_retrieve_idx), -1),
                axis=1,
            )
            keep = rigid_dists < args.max_rigid_dist
            if int(np.sum(keep)) >= k_blend:
                top_retrieve_idx = top_retrieve_idx[keep]
            else:
                top_retrieve_idx = top_retrieve_idx[np.argsort(rigid_dists)[:k_blend]]

        k_actual = min(k_blend, len(top_retrieve_idx))
        cand_qs = qs_flat[top_retrieve_idx]
        dists = np.linalg.norm(cand_qs[:, None, :] - cand_qs[None, :, :], axis=-1)
        sum_dists = np.sum(np.sort(dists, axis=1)[:, :k_actual], axis=1)
        center_idx = int(np.argmin(sum_dists))
        best_neighbors = np.argsort(dists[center_idx])[:k_actual]
        top_idx = top_retrieve_idx[best_neighbors]

        if prev_lips_q is not None:
            cand_lips = qs_478[top_idx][:, lips_pts].reshape(k_actual, -1)
            lips_dists = np.linalg.norm(cand_lips - prev_lips_q, axis=1)
            lips_sim = np.exp(-lips_dists / args.lip_inertia_scale)
            sort_scores = valid_sims[top_idx] + args.lip_inertia_weight * lips_sim
        else:
            sort_scores = valid_sims[top_idx]

        top_idx = top_idx[np.argsort(-sort_scores)]

        if prev_q is not None:
            top_rigid_dists = np.linalg.norm(
                (qs_478[top_idx][:, rigid_pts] - prev_q[rigid_pts]).reshape(len(top_idx), -1),
                axis=1,
            )
            if top_rigid_dists.__getitem__(0) > args.top1_rigid_dist:
                good_mask = top_rigid_dists < args.top1_rigid_dist
                if int(np.sum(good_mask)) > 0:
                    good_idx = top_idx[good_mask]
                    bad_idx = top_idx[~good_mask]
                    good_idx = good_idx[np.argsort(-valid_sims[good_idx])]
                    bad_idx = bad_idx[np.argsort(-valid_sims[bad_idx])]
                    top_idx = np.concatenate((good_idx, bad_idx))

        top_scores = valid_sims[top_idx]
        min_c, max_c = float(top_scores.min()), float(top_scores.max())
        top_norm = (top_scores - min_c) / (max_c - min_c) if max_c - min_c > 1e-6 else np.ones_like(top_scores)
        w = np.exp((top_norm - float(top_norm.max())) / 0.1)
        w = w / w.sum()

        best_i = int(top_idx.__getitem__(0))
        chosen_rowid = int(rowids[best_i])
        unique_rowids.add(chosen_rowid)
        top1_q = qs_478[best_i]

        phon_sims = np.maximum((embs_phon @ emb) * vol_scale, 0.0)
        k_ph = min(15, len(embs_phon))
        ph_top = np.argpartition(-phon_sims, k_ph - 1)[:k_ph]
        ph_s = phon_sims[ph_top]
        ph_w = np.exp((ph_s - float(ph_s.max())) / 0.04)
        ph_w = ph_w / max(float(ph_w.sum()), 1e-6)
        target_q = np.tensordot(ph_w, qs_phon[ph_top], axes=(0, 0)).astype(np.float32)
        if prev_target_q is not None:
            target_q = 0.20 * prev_target_q + 0.80 * target_q
        prev_target_q = target_q.copy()

        bg_k = min(6, k_actual)
        bg_imgs = list()
        for idx_k in top_idx[:bg_k]:
            cur.execute("SELECT img_jpg FROM groups WHERE rowid=?", (int(rowids[idx_k]),))
            blob = cur.fetchone().__getitem__(0)
            raw_bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            bg_imgs.append(_norm_frame_color(raw_bgr))

        top1_img = bg_imgs.__getitem__(0).copy()
        w_bg = w[:bg_k] / max(float(w[:bg_k].sum()), 1e-6)
        bg_blend = np.zeros_like(top1_img)
        for k_j in range(bg_k):
            bg_blend += bg_imgs[k_j] * float(w_bg[k_j])

        warped_top1 = warp_mouth_to_target(top1_img.astype(np.uint8), top1_q, target_q).astype(np.float32)

        lab = cv2.cvtColor(warped_top1.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        cur_lum = float(np.mean(lab[:, :, 0]))
        if ref_lum is None:
            ref_lum = cur_lum
        else:
            diff = np.clip(ref_lum - cur_lum, -14.0, 14.0)
            lab[:, :, 0] = np.clip(lab[:, :, 0] + diff * 0.65, 0, 255)
        warped_top1 = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        ref_lum = 0.92 * ref_lum + 0.08 * cur_lum

        if prev_frame is None:
            smooth_bg = bg_blend
        else:
            alpha = float(args.temporal_alpha)
            smooth_bg = alpha * prev_frame + (1.0 - alpha) * bg_blend

        mouth_only_pts = list((61, 40, 0, 270, 291, 321, 17, 181, 146, 375))
        hull = cv2.convexHull(top1_q[mouth_only_pts].astype(np.int32))
        mask_mouth = np.zeros((256, 256), dtype=np.uint8)
        cv2.fillPoly(mask_mouth, list((hull,)), 255)
        mask_blur_2d = cv2.GaussianBlur(mask_mouth, (27, 27), 0).astype(np.float32) / 255.0

        # Выравниваем цвет и яркость (LAB) зоны губ под smooth_bg,
        # чтобы исключить белые/тёмные пятна от кадров с другим светом или помадой.
        m_idx = mask_blur_2d > 0.05
        if np.any(m_idx):
            bg_lab = cv2.cvtColor(np.clip(smooth_bg, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
            wp_lab = cv2.cvtColor(np.clip(warped_top1, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
            for ch in range(3):
                bg_vals = bg_lab[:, :, ch][m_idx]
                wp_vals = wp_lab[:, :, ch][m_idx]
                bg_m, bg_s = float(np.mean(bg_vals)), float(np.std(bg_vals)) + 1e-4
                wp_m, wp_s = float(np.mean(wp_vals)), float(np.std(wp_vals)) + 1e-4
                scale = float(np.clip(bg_s / wp_s, 0.65, 1.35))
                wp_lab[:, :, ch] = np.clip((wp_lab[:, :, ch] - wp_m) * scale + bg_m, 0, 255)
            warped_matched = cv2.cvtColor(wp_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        else:
            warped_matched = warped_top1

        mask_blur = (mask_blur_2d * 0.88)[..., np.newaxis]
        frame_f = smooth_bg * (1.0 - mask_blur) + warped_matched * mask_blur

        if ref_lab_mean is not None and prev_frame is not None:
            # Финальная мягкая стабилизация хромы кадра против остаточного дрейфа
            f_lab = cv2.cvtColor(np.clip(frame_f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
            for ch in (1, 2):
                diff_c = float(ref_lab_mean[ch]) - float(f_lab[:, :, ch].mean())
                f_lab[:, :, ch] = np.clip(f_lab[:, :, ch] + diff_c * 0.85, 0, 255)
            frame_f = cv2.cvtColor(f_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

        frame_u8 = np.clip(frame_f, 0, 255).astype(np.uint8)
        prev_frame = frame_u8.astype(np.float32)

        if prev_q is not None:
            lips_steps.append(float(np.mean(np.linalg.norm(target_q[lips_pts] - prev_q[lips_pts], axis=1))))
            prev_q = 0.75 * prev_q + 0.25 * top1_q
        else:
            prev_q = top1_q.copy()
        prev_lips_q = top1_q[lips_pts].reshape(-1).copy()

        out.write(frame_u8)
        if i % 50 == 0 or i >= total_frames - 2:
            print(f"  кадр {i}/{total_frames}: rowid={chosen_rowid}, sim={valid_sims[best_i]:.3f}", flush=True)

    if lips_steps:
        print(f"[stats] Уникальных кадров: {len(unique_rowids)}/{total_frames}, шаг губ: медиана={np.median(lips_steps):.2f}px, макс={np.max(lips_steps):.2f}px", flush=True)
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