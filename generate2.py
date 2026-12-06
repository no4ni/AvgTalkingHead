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


def _head_pose(qs_478):
    """Оценка поворота головы (yaw, pitch) в нормированных единицах по 478 точкам."""
    eye_mid = 0.5 * (qs_478[:, 33] + qs_478[:, 263])
    eye_w = np.linalg.norm(qs_478[:, 33] - qs_478[:, 263], axis=1) + 1e-5
    nose = qs_478[:, 1]
    left_cheek = qs_478[:, 234]
    right_cheek = qs_478[:, 454]
    d_l = np.linalg.norm(nose - left_cheek, axis=1)
    d_r = np.linalg.norm(nose - right_cheek, axis=1)
    yaw = (d_r - d_l) / (d_r + d_l + 1e-5)
    pitch = (nose[:, 1] - eye_mid[:, 1]) / eye_w
    return yaw.astype(np.float32), pitch.astype(np.float32)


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
        if area_s * area_d <= 1e-5:
            continue
        _warp_triangle(src_f, out, t_s, t_d)
    return np.clip(out, 0, 255).astype(np.uint8)


def _build_full_delaunay(canon_pts, img_size=256):
    """Строит список треугольников Делонэ по 468 точкам лица + 8 краевым точкам кадра img_size x img_size."""
    max_c = float(img_size - 1)
    subdiv = cv2.Subdiv2D((0, 0, img_size, img_size))
    pts_clipped = np.clip(canon_pts, 0.0, max_c).astype(np.float32)
    for pt in pts_clipped:
        subdiv.insert((float(pt[0]), float(pt[1])))
    tri_list = subdiv.getTriangleList()
    tris = list()
    for t in tri_list:
        pts3 = np.array([[t[0], t[1]], [t[2], t[3]], [t[4], t[5]]], dtype=np.float32)
        if np.any(pts3 < 0) or np.any(pts3 > max_c):
            continue
        idxs = list()
        ok = True
        for k in range(3):
            dists = np.linalg.norm(pts_clipped - pts3[k], axis=1)
            j = int(np.argmin(dists))
            if dists[j] > 1.5:
                ok = False
                break
            idxs.append(j)
        if ok and len(set(idxs)) == 3:
            tris.append((idxs[0], idxs[1], idxs[2]))
    return tris


def _warp_full_mesh(src_img_f, src_pts, dst_pts, tris):
    """Бесшовно переносит изображение из сетки src_pts в dst_pts с мягким перекрытием границ треугольников."""
    h, w = src_img_f.shape[:2]
    accum_img = np.zeros((h, w, 3), dtype=np.float32)
    accum_w = np.zeros((h, w, 1), dtype=np.float32)
    for i0, i1, i2 in tris:
        t_s = [src_pts[i0], src_pts[i1], src_pts[i2]]
        t_d = [dst_pts[i0], dst_pts[i1], dst_pts[i2]]
        if (abs(t_d[0][0] - t_s[0][0]) + abs(t_d[0][1] - t_s[0][1]) +
            abs(t_d[1][0] - t_s[1][0]) + abs(t_d[1][1] - t_s[1][1]) +
            abs(t_d[2][0] - t_s[2][0]) + abs(t_d[2][1] - t_s[2][1])) < 0.12:
            continue
        area_s = (t_s[1][0] - t_s[0][0]) * (t_s[2][1] - t_s[0][1]) - (t_s[1][1] - t_s[0][1]) * (t_s[2][0] - t_s[0][0])
        area_d = (t_d[1][0] - t_d[0][0]) * (t_d[2][1] - t_d[0][1]) - (t_d[1][1] - t_d[0][1]) * (t_d[2][0] - t_d[0][0])
        if area_s * area_d <= 1e-3:
            continue
        r1 = cv2.boundingRect(np.float32([t_s]))
        r2 = cv2.boundingRect(np.float32([t_d]))
        if r1[2] <= 0 or r1[3] <= 0 or r2[2] <= 0 or r2[3] <= 0:
            continue
        # Расширяем целевой прямоугольник на 1 пиксель по краям, чтобы мягкая граница перекрыла соседний треугольник
        x0 = max(0, r2[0] - 1)
        y0 = max(0, r2[1] - 1)
        x1 = min(w, r2[0] + r2[2] + 1)
        y1 = min(h, r2[1] + r2[3] + 1)
        bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0:
            continue
        t1_rect = [((t_s[k][0] - r1[0]), (t_s[k][1] - r1[1])) for k in range(3)]
        t2_rect = [((t_d[k][0] - x0), (t_d[k][1] - y0)) for k in range(3)]
        img1_rect = src_img_f[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
        if img1_rect.size == 0:
            continue
        M = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
        img2_rect = cv2.warpAffine(img1_rect, M, (bw, bh), None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask_2d = np.zeros((bh, bw), dtype=np.float32)
        cv2.fillConvexPoly(mask_2d, np.int32(t2_rect), 1.0, 16, 0)
        soft_w = cv2.GaussianBlur(mask_2d, (3, 3), 0.75)[..., np.newaxis]
        accum_img[y0:y1, x0:x1] += img2_rect * soft_w
        accum_w[y0:y1, x0:x1] += soft_w
    # Итеративно затягиваем любые микродырки и щели на стыках треугольников (где accum_w < 0.25)
    fill_img = accum_img.copy()
    fill_w = accum_w.copy()
    for _ in range(5):
        low_mask = fill_w < 0.25
        if not np.any(low_mask):
            break
        b_img = cv2.GaussianBlur(fill_img, (9, 9), 2.2)
        b_w = cv2.GaussianBlur(fill_w, (9, 9), 2.2)[..., np.newaxis]
        can_fill = low_mask & (b_w > 1e-5)
        fill_img = np.where(can_fill, b_img, fill_img)
        fill_w = np.where(can_fill, b_w, fill_w)

    valid = fill_w > 1e-5
    out = np.where(valid, fill_img / np.maximum(fill_w, 1e-5), src_img_f)
    return out



def _enhance_sharpness_contrast(frame_u8, strength=1.0):
    """Сглаживает сеточные стыки (bilateralFilter) и повышает локальный контраст + чёткость деталей лица."""
    s = float(strength)
    if s <= 0.0:
        return frame_u8
    # Мягко убираем 1-пиксельные сеточные ступеньки, не размывая контуры глаз и губ
    clean_bgr = cv2.bilateralFilter(frame_u8, d=5, sigmaColor=18, sigmaSpace=3)
    lab = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    # 1. Адаптивный микроконтраст CLAHE
    clahe = cv2.createCLAHE(clipLimit=1.6 * s, tileGridSize=(4, 4))
    l_clahe = clahe.apply(l_ch)
    l_mix = cv2.addWeighted(l_ch, max(0.0, 1.0 - 0.55 * s), l_clahe, min(1.0, 0.55 * s), 0)
    # 2. Мягкое растяжение контраста (убираем серую дымку усреднения)
    l_f = l_mix.astype(np.float32)
    p2, p98 = float(np.percentile(l_f, 2)), float(np.percentile(l_f, 98))
    if p98 - p2 > 20.0:
        l_stretch = np.clip((l_f - p2) * (235.0 / (p98 - p2)) + 10.0, 0, 255)
        l_f = l_f * (1.0 - 0.35 * min(s, 1.5)) + l_stretch * (0.35 * min(s, 1.5))
    # 3. Unsharp Mask для чёткости глаз, ресниц, носа и губ
    blur = cv2.GaussianBlur(l_f, (0, 0), 1.15)
    l_sharp = np.clip(l_f + (l_f - blur) * (0.75 * s), 0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(cv2.merge((l_sharp, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return out_bgr


def render_window_texture_video(frames_u8, render_qs468, fps, audio_path, out_mp4_path, win_sec=3.0, sharpen_strength=1.0, out_size=512, seg_fn=None, use_alpha=False):
    """Второй вариант рендера: 3-секундное окно (Multi-Frame SR) -> средняя текстура -> отрисовка по точным точкам в out_size x out_size."""
    n = len(frames_u8)
    if n == 0:
        return
    sz = max(256, int(out_size))
    sc_up = float(sz) / 256.0
    max_c = float(sz - 1)
    print(f"Рендер 2-го варианта ({sz}x{sz}, окно текстуры {win_sec:.1f}с + 468 точек Делонэ, {n} кадров)...", flush=True)
    border_pts = np.array([
        [0.0, 0.0], [max_c * 0.5, 0.0], [max_c, 0.0],
        [max_c, max_c * 0.5], [max_c, max_c], [max_c * 0.5, max_c],
        [0.0, max_c], [0.0, max_c * 0.5],
    ], dtype=np.float32)

    raw_468 = np.array([q[:468] * sc_up for q in render_qs468], dtype=np.float32)
    canon_468 = np.median(raw_468, axis=0).astype(np.float32)

    skull_ref_idx = np.array([33, 133, 362, 263, 6, 168, 197, 1, 2], dtype=np.int32)
    mouth_idx = np.unique(np.concatenate([
        np.array(_MOUTH_LANDMARKS, dtype=np.int32),
        np.array([152, 148, 176, 377, 400, 378, 13, 14, 78, 308, 82, 312, 87, 317], dtype=np.int32),
    ]))
    brow_idx = np.array([105, 334, 70, 300, 66, 296, 107, 336, 55, 285, 46, 276], dtype=np.int32)

    rigid_poses = np.zeros_like(raw_468)
    mouth_deltas = np.zeros_like(raw_468)
    brow_deltas = np.zeros_like(raw_468)
    for i in range(n):
        M_sim, _ = cv2.estimateAffinePartial2D(canon_468[skull_ref_idx], raw_468[i][skull_ref_idx], method=cv2.LMEDS)
        if M_sim is None:
            M_sim = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        sc = float(np.hypot(M_sim[0, 0], M_sim[0, 1]))
        if sc > 1e-5:
            target_sc = float(np.clip(sc, 0.96, 1.04))
            M_sim[:, :2] *= (target_sc / sc)
        ones = np.ones((468, 1), dtype=np.float32)
        rigid_468 = (np.hstack((canon_468, ones)) @ M_sim.T).astype(np.float32)
        rigid_poses[i] = rigid_468

        mouth_deltas[i][mouth_idx] = np.clip(raw_468[i][mouth_idx] - rigid_468[mouth_idx], -11.0 * sc_up, 11.0 * sc_up)
        brow_deltas[i][brow_idx] = np.clip(raw_468[i][brow_idx] - rigid_468[brow_idx], -4.5 * sc_up, 4.5 * sc_up)

    # Сильное EMA для черепа (0.86) и бровей (0.88), быстрое для губ (0.35)
    smooth_rigid = rigid_poses.copy()
    smooth_mouth = mouth_deltas.copy()
    smooth_brow = brow_deltas.copy()
    for i in range(1, n):
        smooth_rigid[i] = 0.86 * smooth_rigid[i - 1] + 0.14 * rigid_poses[i]
        smooth_brow[i] = 0.88 * smooth_brow[i - 1] + 0.12 * brow_deltas[i]
        smooth_mouth[i] = 0.35 * smooth_mouth[i - 1] + 0.65 * mouth_deltas[i]

    smooth_468 = smooth_rigid + smooth_brow + smooth_mouth
    smooth_pts = np.array([np.vstack((smooth_468[i], border_pts)) for i in range(n)], dtype=np.float32)
    canon_pts = np.vstack((canon_468, border_pts)).astype(np.float32)
    tris = _build_full_delaunay(canon_pts, img_size=sz)
    print(f"  [mesh] Построена сетка {sz}x{sz}: {len(tris)} треугольников, проецирую в UV-развёртку...", flush=True)

    half_w = max(1, int(round(win_sec * float(fps) * 0.5)))
    uv_cache = dict()
    def _get_uv(idx):
        u = uv_cache.get(idx)
        if u is None:
            f_up = cv2.resize(frames_u8[idx], (sz, sz), interpolation=cv2.INTER_CUBIC).astype(np.float32) if sz != 256 else frames_u8[idx].astype(np.float32)
            u = _warp_full_mesh(f_up, smooth_pts[idx], canon_pts, tris)
            uv_cache[idx] = u
        return u

    cur_lo = 0
    cur_hi = min(n, half_w + 1)
    win_sum = np.zeros((sz, sz, 3), dtype=np.float64)
    for k_init in range(cur_lo, cur_hi):
        win_sum += _get_uv(k_init)

    if use_alpha and seg_fn is not None:
        bitrate = "2400k" if sz >= 512 else "1200k"
        ff_cmd = list((
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{sz}x{sz}", "-r", str(fps), "-i", "-",
            "-i", str(audio_path),
            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
            "-deadline", "realtime", "-cpu-used", "6", "-row-mt", "1", "-b:v", bitrate,
            "-c:a", "libopus", "-live", "1", "-shortest", str(out_mp4_path),
        ))
        out_mesh = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        _yy, _xx = np.mgrid.__getitem__((slice(0, sz), slice(0, sz))).astype(np.float32) / max_c
        _rad_r = np.sqrt(((_xx - 0.5) / 0.47) ** 2 + ((_yy - 0.50) / 0.47) ** 2)
        _ring_boost = (1.0 + np.exp(-((_rad_r - 0.965) / 0.018) ** 2))[..., np.newaxis]
        prev_alpha_m = None
        erode_k = max(5, int(round(5 * sc_up)) | 1)
        alpha_blur_k = max(5, int(round(5 * sc_up)) | 1)
    else:
        out_mesh = cv2.VideoWriter(str(out_mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (sz, sz))
    mesh_steps = list()
    prev_m = None
    mouth_in_pts = np.array([61, 40, 0, 270, 291, 321, 17, 181, 146, 375], dtype=np.int32)
    blur_k = max(15, int(round(15 * sc_up)) | 1)
    c_y0, c_y1 = int(round(32 * sc_up)), int(round(224 * sc_up))
    c_x0, c_x1 = int(round(48 * sc_up)), int(round(208 * sc_up))

    rendered_count = 0
    try:
        for i in range(n):
            lo = max(0, i - half_w)
            hi = min(n, i + half_w + 1)
            while cur_lo < lo:
                win_sum -= _get_uv(cur_lo)
                uv_cache.pop(cur_lo, None)
                cur_lo += 1
            while cur_hi < hi:
                win_sum += _get_uv(cur_hi)
                cur_hi += 1

            avg_tex = (win_sum / float(max(1, hi - lo))).astype(np.float32)
            rendered_f = _warp_full_mesh(avg_tex, canon_pts, smooth_pts[i], tris)
            hull = cv2.convexHull(smooth_pts[i][mouth_in_pts].astype(np.int32))
            m_mask = np.zeros((sz, sz), dtype=np.uint8)
            cv2.fillPoly(m_mask, [hull], 255)
            m_blur = (cv2.GaussianBlur(m_mask, (blur_k, blur_k), 0).astype(np.float32) / 255.0 * 0.65)[..., np.newaxis]
            f_src_up = cv2.resize(frames_u8[i], (sz, sz), interpolation=cv2.INTER_CUBIC).astype(np.float32) if sz != 256 else frames_u8[i].astype(np.float32)
            final_f = rendered_f * (1.0 - m_blur) + f_src_up * m_blur
            frame_m = _enhance_sharpness_contrast(np.clip(final_f, 0, 255).astype(np.uint8), strength=sharpen_strength)
            if prev_m is not None:
                mesh_steps.append(float(np.mean(np.abs(frame_m[c_y0:c_y1, c_x0:c_x1].astype(np.float32) - prev_m[c_y0:c_y1, c_x0:c_x1]))))
            prev_m = frame_m.astype(np.float32)
            if use_alpha and seg_fn is not None:
                alpha_256 = seg_fn(frame_m)
                alpha_f = cv2.resize(alpha_256, (sz, sz), interpolation=cv2.INTER_LINEAR) if sz != 256 else alpha_256
                face_hull = cv2.convexHull(smooth_pts[i][:468].astype(np.int32))
                face_mask = np.zeros((sz, sz), dtype=np.uint8)
                cv2.fillPoly(face_mask, [face_hull], 255)
                face_mask = cv2.erode(face_mask, np.ones((erode_k, erode_k), np.uint8), iterations=1)
                alpha_f = np.maximum(alpha_f, face_mask.astype(np.float32))
                if prev_alpha_m is not None:
                    alpha_f = 0.78 * prev_alpha_m + 0.22 * alpha_f
                prev_alpha_m = alpha_f.copy()
                alpha_u8 = cv2.GaussianBlur(np.clip(alpha_f, 0, 255).astype(np.uint8), (alpha_blur_k, alpha_blur_k), 0)
                frame_ring_u8 = np.clip(frame_m.astype(np.float32) * _ring_boost, 0, 255).astype(np.uint8)
                bgra_u8 = np.dstack((frame_ring_u8, alpha_u8))
                out_mesh.stdin.write(bgra_u8.tobytes())
                if (i + 1) % 25 == 0:
                    out_mesh.stdin.flush()
            else:
                out_mesh.write(frame_m)
            rendered_count = i + 1
            if (i + 1) % 100 == 0 or i == n - 1:
                print(f"  [mesh render] {i + 1}/{n}", flush=True)
    finally:
        med_m = float(np.median(mesh_steps)) if mesh_steps else 0.0
        p95_m = float(np.percentile(mesh_steps, 95)) if mesh_steps else 0.0
        print(f"[stats mesh {sz}x{sz}] Отрендерено: {rendered_count}/{n} | Треугольников: {len(tris)} | виз.скачок MAE: медиана={med_m:.2f}, p95={p95_m:.2f}", flush=True)

        if use_alpha and seg_fn is not None:
            try:
                out_mesh.stdin.close()
            except Exception:
                pass
            _, ff_err = out_mesh.communicate()
            if out_mesh.returncode == 0 and rendered_count > 0:
                print(f"[done, 2-й вариант alpha WebM кружок {sz}x{sz}] {out_mp4_path} ({rendered_count}/{n} кадров)", flush=True)
            else:
                print(f"❌ ffmpeg WebM error: {ff_err.decode('utf-8', errors='replace')[-400:]}", file=sys.stderr)
        else:
            out_mesh.release()
            if rendered_count > 0:
                final_mesh_out = str(out_mp4_path).replace(".mp4", "_with_audio.mp4")
                cmd = ["ffmpeg", "-y", "-i", str(out_mp4_path), "-i", str(audio_path), "-c:v", "copy", "-c:a", "aac", "-shortest", final_mesh_out]
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                    os.remove(out_mp4_path)
                    print(f"[done, 2-й вариант mesh {sz}x{sz}] {final_mesh_out} ({rendered_count}/{n} кадров)", flush=True)
                except subprocess.CalledProcessError:
                    print(f"[done, 2-й вариант mesh без звука] {out_mp4_path}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--db", default="data/groups_anon.db")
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
    ap.add_argument("--head_motion", type=float, default=1.0, help="Амплитуда живых поворотов головы (0 = выкл)")
    ap.add_argument("--head_pose_weight", type=float, default=0.28, help="Вес совпадения позы головы при отборе")
    ap.add_argument("--alpha", action="store_true", help="Сохранить с прозрачным фоном в WebM (VP9 yuva420p)")
    ap.add_argument("--bg_model", type=str, default="u2net_human_seg", help="Модель rembg для маски человека")
    ap.add_argument("--mode", type=str, default="1", choices=list(("1", "2", "both")), help="Режим рендера: 1 = быстрый базовый, 2 = 3-сек текстура окна + жёсткий череп, both = оба варианта")
    ap.add_argument("--mesh_window", type=float, default=3.0, help="Окно усреднения текстуры лица для 2-го варианта (сек)")
    ap.add_argument("--sharpen", type=float, default=1.0, help="Сила постобработки чёткости и контраста (0 = выкл, 1.0 = норма, 1.5 = ярко)")
    ap.add_argument("--out_size", type=int, default=512, help="Разрешение выходного видео для 2-го варианта (например 256 или 512)")
    ap.add_argument("--vocal_only", action="store_true", help="Фильтровать только частоты вокала (220-3600 Гц) для анализа губ, оставляя исходный звук на выходе")
    ap.add_argument("--vocal_band", type=str, default="220,3600", help="Полоса частот вокала в Гц (low,high) при --vocal_only")
    args = ap.parse_args()

    db_path = Path(args.db) if Path(args.db).is_absolute() else (Path(__file__).parent / args.db)
    if not db_path.exists():
        print(f"Нет базы: {db_path}", file=sys.stderr)
        return

    sr = int(CFG.get("audio_sample_rate", 16000))
    win = int(round(CFG.get("audio_window_ms", 100) * sr / 1000.0))

    audio_path = Path(args.audio)
    if not audio_path.is_absolute() and not audio_path.exists():
        cand_audio = Path(sys.argv[0]).resolve().parent / audio_path
        if cand_audio.exists():
            audio_path = cand_audio
    if not audio_path.exists():
        print('Нет аудиофайла:', audio_path, file=sys.stderr)
        return
    audio = extract_audio(audio_path, sr=sr)
    if getattr(args, "vocal_only", False) and len(audio) > 64:
        try:
            from scipy.signal import butter, sosfiltfilt
            parts = [float(x.strip()) for x in str(getattr(args, "vocal_band", "220,3600")).split(",") if x.strip()]
            f_lo = max(60.0, parts[0] if len(parts) >= 1 else 220.0)
            f_hi = min(float(sr) * 0.45, parts[1] if len(parts) >= 2 else 3600.0)
            if f_hi > f_lo + 40.0:
                sos_v = butter(4, [f_lo, f_hi], btype="bandpass", fs=float(sr), output="sos")
                audio_v = sosfiltfilt(sos_v, audio.astype(np.float64)).astype(np.float32)
                # Подавляем тихий инструментальный фон (ниже 38-го перцентиля огибающей), чтобы губы закрывались между фразами вокала
                win_g = max(1, int(sr * 0.04))
                env = np.sqrt(np.convolve(audio_v ** 2, np.ones(win_g, dtype=np.float32) / win_g, mode="same") + 1e-12)
                thr_g = float(np.percentile(env, 38))
                gate_w = np.clip((env - thr_g * 0.85) / (max(thr_g * 0.6, 1e-5)), 0.0, 1.0)
                audio = (audio_v * (gate_w ** 1.5)).astype(np.float32)
                print(f"🎤 Режим --vocal_only: полоса вокала {f_lo:.0f}-{f_hi:.0f} Гц + подавление аккомпанемента (порог={thr_g:.4f})", flush=True)
        except Exception as e_voc:
            print(f"⚠️ Ошибка фильтрации вокала ({e_voc}), использую полный спектр", flush=True)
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

    # Привязываем пул к визуальной внешности якорного спикера (32x32 LAB лица),
    # чтобы в пул не попадали разные люди с похожей геометрией точек
    pre_idx = np.argsort(sig_dists + timbre_penalty)[:min(args.speaker_pool * 2, len(embs))]
    anchor_rid = int(rowids[pre_idx[0]])
    cur.execute("SELECT img_jpg FROM groups WHERE rowid=?", (anchor_rid,))
    anc_bgr = cv2.imdecode(np.frombuffer(cur.fetchone().__getitem__(0), np.uint8), cv2.IMREAD_COLOR)
    anc_lab32 = cv2.resize(cv2.cvtColor(anc_bgr, cv2.COLOR_BGR2LAB), (32, 32)).astype(np.float32)
    anc_crop = anc_lab32[4:28, 6:26]
    anc_crop = anc_crop - np.mean(anc_crop, axis=(0, 1), keepdims=True)

    app_dists = np.zeros(len(pre_idx), dtype=np.float32)
    for k_p, idx_p in enumerate(pre_idx):
        cur.execute("SELECT img_jpg FROM groups WHERE rowid=?", (int(rowids[idx_p]),))
        b_im = cv2.imdecode(np.frombuffer(cur.fetchone().__getitem__(0), np.uint8), cv2.IMREAD_COLOR)
        l32 = cv2.resize(cv2.cvtColor(b_im, cv2.COLOR_BGR2LAB), (32, 32)).astype(np.float32)[4:28, 6:26]
        l32 = l32 - np.mean(l32, axis=(0, 1), keepdims=True)
        app_dists[k_p] = float(np.mean(np.abs(l32 - anc_crop)))

    pool_rank = (sig_dists[pre_idx] + timbre_penalty[pre_idx]) + (app_dists / 45.0)
    keep_idx = pre_idx[np.argsort(pool_rank)[:min(args.speaker_pool, len(pre_idx))]]
    rowids = rowids[keep_idx]
    embs = embs[keep_idx]
    qs_478 = qs_478[keep_idx]
    pool_yaw_raw, pool_pitch_raw = _head_pose(qs_478)
    med_yaw_raw = float(np.median(pool_yaw_raw))
    med_pitch_raw = float(np.median(pool_pitch_raw))
    pool_yaw = pool_yaw_raw - med_yaw_raw
    pool_pitch = pool_pitch_raw - med_pitch_raw
    yaw_scale = max(float(np.percentile(np.abs(pool_yaw), 80)), 0.04)
    pitch_scale = max(float(np.percentile(np.abs(pool_pitch), 80)), 0.03)
    print(f"Отобран пул спикера ({detected_gender}): {len(embs)} кадров (медиана тембра БД={med_timbre:.2f}, размах yaw={yaw_scale:.3f}/pitch={pitch_scale:.3f})", flush=True)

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
    use_alpha = bool(args.alpha) or (out_path.suffix.lower() == ".webm")
    run_v1 = (args.mode in ("1", "both"))
    run_v2 = (args.mode in ("2", "both"))
    if use_alpha and out_path.suffix.lower() != ".webm":
        out_path = out_path.with_name(out_path.stem + "_alpha.webm")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seg_fn = None
    ffmpeg_proc = None
    out = None
    if use_alpha:
        def _build_human_segmenter(model_name):
            import onnxruntime as ort
            midas_path = Path(__file__).resolve().parent / "models" / "midas_v21_small_256.onnx"
            if not midas_path.exists():
                midas_path.parent.mkdir(parents=True, exist_ok=True)
                import urllib.request
                urllib.request.urlretrieve("https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx", str(midas_path))
            avail = set(ort.get_available_providers())
            pref = list((p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in avail)) or list(("CPUExecutionProvider",))
            sess = None
            for prov in pref:
                try:
                    sess = ort.InferenceSession(str(midas_path), providers=list((prov,)))
                    break
                except Exception as e:
                    print(f"⚠️ ONNX provider {prov} недоступен ({e}), пробую следующий...", flush=True)
            if sess is None:
                sess = ort.InferenceSession(str(midas_path), providers=list(("CPUExecutionProvider",)))
            print(f"ONNX providers (MiDaS alpha): {sess.get_providers()}", flush=True)
            in_name = next(iter(sess.get_inputs())).name
            yy, xx = np.mgrid.__getitem__((slice(0, 256), slice(0, 256))).astype(np.float32) / 255.0
            top_cut = np.maximum(0.0, 0.35 - yy) ** 2 * 1.4
            side_cut = ((xx - 0.5) ** 2) * 0.85
            neck_boost = np.maximum(0.0, yy - 0.65) * 0.42
            center_w = 1.0 - top_cut - side_cut + neck_boost
            alpha_hist = list()

            def _predict_mask(bgr_img):
                rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                if rgb.shape.__getitem__(0) != 256 or rgb.shape.__getitem__(1) != 256:
                    rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
                inp = rgb.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
                raw_depth = np.asarray(next(iter(sess.run(None, {in_name: inp}))), dtype=np.float32).squeeze()
                d_min, d_max = float(raw_depth.min()), float(raw_depth.max())
                d_norm = (raw_depth - d_min) / (d_max - d_min) if (d_max - d_min) > 1e-6 else np.zeros_like(raw_depth)
                score = d_norm * center_w
                thr = float(np.percentile(score, 30.0))
                soft = np.clip((score - (thr - 0.03)) / 0.06, 0.0, 1.0)
                soft = cv2.GaussianBlur(soft.astype(np.float32), (0, 0), 1.8)
                cur_alpha = np.clip(soft * 255.0, 0, 255).astype(np.float32)
                alpha_hist.append(cur_alpha)
                if len(alpha_hist) > 5:
                    alpha_hist.pop(0)
                res_alpha = np.min(np.stack(alpha_hist, axis=0), axis=0).astype(np.float32); _rad = np.sqrt(((xx - 0.5) / 0.47) ** 2 + ((yy - 0.50) / 0.47) ** 2); _circle = np.clip((1.0 - _rad) / 0.03, 0.0, 1.0); _ring = np.exp(-((_rad - 0.965) / 0.018) ** 2) * 190.0; return np.maximum(res_alpha * (_circle * _circle * (3.0 - 2.0 * _circle)), _ring)

            return _predict_mask

        print(f"Загрузка ONNX-модели сегментации ({args.bg_model})...", flush=True)
        seg_fn = _build_human_segmenter(args.bg_model)
        if run_v1:
            ff_cmd = list((
                "ffmpeg", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgra", "-s", "256x256", "-r", str(args.fps), "-i", "-",
                "-i", str(audio_path),
                "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0", "-b:v", "1200k",
                "-c:a", "libopus", "-shortest", str(out_path),
            ))
            ffmpeg_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    elif run_v1:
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

    R_flat = qs_478[:, rigid_pts].reshape(n_pool, -1)
    X_pose = np.column_stack((pool_yaw, pool_pitch, np.ones(n_pool, dtype=np.float32)))
    beta_pose, _, _, _ = np.linalg.lstsq(X_pose, R_flat, rcond=None)
    dR_dyaw = beta_pose.__getitem__(0).reshape(len(rigid_pts), 2)
    dR_dpitch = beta_pose.__getitem__(1).reshape(len(rigid_pts), 2)

    prev_q = None
    prev_lips_q = None
    prev_target_q = None
    smooth_ty = 0.0
    smooth_tp = 0.0
    smooth_alpha = float(args.temporal_alpha)
    smooth_bg = None
    prev_frame = None
    prev_alpha = None
    ref_lum = None
    lips_steps = list()
    vis_steps = list()
    anchor_drifts = list()
    first_crop_ref = None
    saved_frames_u8 = list()
    saved_render_qs = list()
    chosen_yaws = list()
    chosen_pitchs = list()
    nose_xs = list()
    nose_ys = list()
    unique_rowids = set()
    img_cache = dict()

    def _get_pool_img(pool_idx):
        rid = int(rowids[pool_idx])
        im = img_cache.get(rid)
        if im is None:
            cur.execute("SELECT img_jpg FROM groups WHERE rowid=?", (rid,))
            blob = cur.fetchone().__getitem__(0)
            raw_bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            im = _norm_frame_color(raw_bgr)
            img_cache[rid] = im
        return im

    anchor_pool_crop = _get_pool_img(0)[32:224, 48:208]
    anchor_pool_mean = float(np.mean(anchor_pool_crop))
    # Степень раскрытия рта для каждого кадра пула (нормированная на ширину глаз)
    _eye_w_pool = np.linalg.norm(qs_478[:, 33] - qs_478[:, 263], axis=1) + 1e-5
    pool_mouth_open = np.linalg.norm(qs_478[:, 13] - qs_478[:, 14], axis=1) / _eye_w_pool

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

        if vol_scale < 0.35 and n_pool > k_retrieve:
            # На паузах и проигрышах берём расширенный пул кандидатов, чтобы было из чего выбрать точное совпадение по картинке
            k_ext = min(n_pool, k_retrieve * 3)
            top_retrieve_idx = np.argpartition(-valid_sims, k_ext - 1)[:k_ext]
        else:
            top_retrieve_idx = np.argpartition(-valid_sims, k_retrieve - 1)[:k_retrieve]

        t_sec = i / max(float(args.fps), 1e-3)
        if args.head_motion > 0.0:
            cand_w = np.maximum(valid_sims[top_retrieve_idx], 1e-4) ** 2
            cand_w = cand_w / max(float(np.sum(cand_w)), 1e-8)
            avail_yaw = float(np.sum(cand_w * pool_yaw[top_retrieve_idx]))
            avail_pitch = float(np.sum(cand_w * pool_pitch[top_retrieve_idx]))
            # Медленные плавные повороты головы (~11-18 сек период), чтобы сохранять высокую temporal_alpha без шлейфа
            raw_ty = 0.65 * np.sin(2.0 * np.pi * 0.085 * t_sec + 0.4) + 0.35 * np.sin(2.0 * np.pi * 0.041 * t_sec + 1.9)
            raw_tp = 0.65 * np.sin(2.0 * np.pi * 0.11 * t_sec + 1.1) + 0.35 * np.cos(2.0 * np.pi * 0.052 * t_sec)
            osc_yaw = float(np.clip(raw_ty, -1.0, 1.0)) * yaw_scale * float(args.head_motion)
            osc_pitch = float(np.clip(raw_tp * 1.25, -1.3, 1.3)) * pitch_scale * float(args.head_motion)
            if prev_q is not None:
                _cy, _cp = _head_pose(prev_q[None, :, :])
                cur_yaw_rel = float(_cy.__getitem__(0)) - med_yaw_raw
                cur_pitch_rel = float(_cp.__getitem__(0)) - med_pitch_raw
            else:
                cur_yaw_rel, cur_pitch_rel = osc_yaw, osc_pitch
            # Разрешаем не двигать лицо, если базе проще удержать текущую позу
            goal_yaw = 0.45 * osc_yaw + 0.30 * avail_yaw + 0.25 * cur_yaw_rel
            goal_pitch = 0.50 * osc_pitch + 0.25 * avail_pitch + 0.25 * cur_pitch_rel
            if i == 0:
                smooth_ty, smooth_tp = goal_yaw, goal_pitch
            else:
                smooth_ty = 0.92 * smooth_ty + 0.08 * goal_yaw
                smooth_tp = 0.90 * smooth_tp + 0.10 * goal_pitch
            target_yaw, target_pitch = smooth_ty, smooth_tp
        else:
            target_yaw, target_pitch = 0.0, 0.0

        exp_rigid = None
        if prev_q is not None:
            if args.head_motion > 0.0:
                py, pp = _head_pose(prev_q[None, :, :])
                py_rel = float(py.__getitem__(0)) - med_yaw_raw
                pp_rel = float(pp.__getitem__(0)) - med_pitch_raw
                exp_rigid = prev_q[rigid_pts] + (target_yaw - py_rel) * dR_dyaw + (target_pitch - pp_rel) * dR_dpitch
            else:
                exp_rigid = prev_q[rigid_pts]
            rigid_dists = np.linalg.norm(
                (qs_478[top_retrieve_idx][:, rigid_pts] - exp_rigid).reshape(len(top_retrieve_idx), -1),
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

        if args.head_motion > 0.0:
            pose_err = np.sqrt(
                ((pool_yaw[top_idx] - target_yaw) / yaw_scale) ** 2
                + ((pool_pitch[top_idx] - target_pitch) / pitch_scale) ** 2
            )
            pose_sim = np.exp(-pose_err / 0.85)
        else:
            pose_sim = 0.0

        anc_maes = np.empty(k_actual, dtype=np.float32)
        for k_i in range(k_actual):
            c_crop = _get_pool_img(int(top_idx[k_i]))[32:224, 48:208]
            c_anc = c_crop + (anchor_pool_mean - float(np.mean(c_crop)))
            anc_maes[k_i] = float(np.mean(np.abs(c_anc - anchor_pool_crop)))
        anc_sim = np.exp(-anc_maes / 18.0)

        if prev_frame is not None:
            prev_crop = prev_frame[32:224, 48:208]
            prev_mean = float(np.mean(prev_crop))
            vis_maes = np.empty(k_actual, dtype=np.float32)
            for k_i in range(k_actual):
                c_crop = _get_pool_img(int(top_idx[k_i]))[32:224, 48:208]
                c_shift = c_crop + (prev_mean - float(np.mean(c_crop)))
                vis_maes[k_i] = float(np.mean(np.abs(c_shift - prev_crop)))
            step_vis_sim = np.exp(-vis_maes / 14.0)
            sim_video_arr = 0.65 * step_vis_sim + 0.35 * anc_sim
        else:
            sim_video_arr = anc_sim

        # Чем слабее совпадение по звуку (пауза/инструментал), тем сильнее опираемся на картинку и закрытый рот
        audio_conf = float(np.clip(np.max(valid_sims[top_idx]), 0.0, 1.0))
        w_video = 0.75 + 0.85 * (1.0 - audio_conf)
        silence_factor = max(0.0, 1.0 - vol_scale * 2.0)
        mouth_rest_sim = np.exp(-pool_mouth_open[top_idx] / 0.08) * silence_factor

        if prev_lips_q is not None:
            cand_lips = qs_478[top_idx][:, lips_pts].reshape(k_actual, -1)
            lips_dists = np.linalg.norm(cand_lips - prev_lips_q, axis=1)
            lips_sim = np.exp(-lips_dists / args.lip_inertia_scale)
            sort_scores = (
                valid_sims[top_idx]
                + args.lip_inertia_weight * lips_sim
                + float(args.head_pose_weight) * pose_sim
                + w_video * sim_video_arr
                + 0.45 * mouth_rest_sim
            )
        else:
            sort_scores = (
                valid_sims[top_idx]
                + float(args.head_pose_weight) * pose_sim
                + w_video * sim_video_arr
                + 0.45 * mouth_rest_sim
            )

        order = np.argsort(-sort_scores)
        top_idx = top_idx[order]
        sort_scores = sort_scores[order]
        if prev_q is not None and exp_rigid is not None:
            top_rigid_dists = np.linalg.norm(
                (qs_478[top_idx][:, rigid_pts] - exp_rigid).reshape(len(top_idx), -1),
                axis=1,
                )
            if top_rigid_dists.__getitem__(0) > args.top1_rigid_dist:
                good_mask = top_rigid_dists < args.top1_rigid_dist
                if int(np.sum(good_mask)) > 0:
                    good_idx = top_idx[good_mask][np.argsort(-sort_scores[good_mask])]
                    bad_idx = top_idx[~good_mask][np.argsort(-sort_scores[~good_mask])]
                    top_idx = np.concatenate((good_idx, bad_idx))
            top_scores = valid_sims[top_idx]
        top_scores = valid_sims[top_idx]
        min_c, max_c = float(top_scores.min()), float(top_scores.max())
        top_norm = (top_scores - min_c) / (max_c - min_c) if max_c - min_c > 1e-6 else np.ones_like(top_scores)
        w = np.exp((top_norm - float(top_norm.max())) / 0.1)
        w = w / w.sum()
        best_i = int(top_idx.__getitem__(0))
        best_sim_video = float(sim_video_arr.__getitem__(0))
        chosen_rowid = int(rowids[best_i])
        unique_rowids.add(chosen_rowid)
        top1_q = qs_478[best_i]
        chosen_yaws.append(float(pool_yaw[best_i]))
        chosen_pitchs.append(float(pool_pitch[best_i]))
        nose_xs.append(float(top1_q.__getitem__((1, 0))))
        nose_ys.append(float(top1_q.__getitem__((1, 1))))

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
        bg_imgs = list((_get_pool_img(int(idx_k)) for idx_k in top_idx[:bg_k]))

        top1_img = bg_imgs.__getitem__(0).copy()
        aligned_mask = np.array([
            float(np.mean(np.linalg.norm(qs_478[top_idx[k_j]][rigid_pts] - top1_q[rigid_pts], axis=1))) < 2.2
            for k_j in range(bg_k)
        ], dtype=bool)
        w_bg = np.where(aligned_mask, w[:bg_k], 0.0)
        w_bg[0] = max(float(w_bg[0]), 1e-4)
        w_bg = w_bg / float(w_bg.sum())
        bg_blend = np.zeros_like(top1_img)
        for k_j in range(bg_k):
            if w_bg[k_j] > 0.0:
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

        if prev_frame is None or prev_q is None:
            smooth_bg = bg_blend
        else:
            head_shift = float(np.mean(np.linalg.norm(top1_q[rigid_pts] - prev_q[rigid_pts], axis=1)))
            motion_damp = float(np.clip(head_shift / 6.0, 0.0, 1.0))
            raw_alpha = max(0.78, float(args.temporal_alpha) * (1.0 - 0.18 * motion_damp))
            smooth_alpha = 0.88 * smooth_alpha + 0.12 * raw_alpha
            smooth_bg = smooth_alpha * prev_frame + (1.0 - smooth_alpha) * bg_blend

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
        if run_v2:
            saved_frames_u8.append(frame_u8.copy())
            # Усредняем точки головы и бровей по всем соосным топ-K кандидатам (w_bg), чтобы убрать дрожание бровей
            blend_q = np.zeros_like(top1_q)
            for k_j in range(bg_k):
                if w_bg[k_j] > 0.0:
                    blend_q += qs_478[top_idx[k_j]] * float(w_bg[k_j])
            cur_render_q = blend_q.copy()
            src_anc = blend_q[6]
            dst_anc = target_q[6]
            rel_mouth = (target_q[_MOUTH_LANDMARKS] - dst_anc) + src_anc
            cur_render_q[_MOUTH_LANDMARKS] = blend_q[_MOUTH_LANDMARKS] + np.clip(rel_mouth - blend_q[_MOUTH_LANDMARKS], -9.0, 9.0) * 0.78
            saved_render_qs.append(cur_render_q[:468].copy())
        cur_crop_f = frame_u8[32:224, 48:208].astype(np.float32)
        if first_crop_ref is None:
            first_crop_ref = cur_crop_f.copy()
        else:
            # Считаем дрейф относительно стартового лица с поправкой на среднюю яркость
            c_norm = cur_crop_f + (float(np.mean(first_crop_ref)) - float(np.mean(cur_crop_f)))
            anchor_drifts.append(float(np.mean(np.abs(c_norm - first_crop_ref))))
        if prev_frame is not None:
            step_mae = float(np.mean(np.abs(cur_crop_f - prev_frame[32:224, 48:208])))
            vis_steps.append(step_mae)
        prev_frame = frame_u8.astype(np.float32)

        if prev_q is not None:
            lips_steps.append(float(np.mean(np.linalg.norm(target_q[lips_pts] - prev_q[lips_pts], axis=1))))
            prev_q = 0.75 * prev_q + 0.25 * top1_q
        else:
            prev_q = top1_q.copy()
        prev_lips_q = top1_q[lips_pts].reshape(-1).copy()

        if use_alpha and run_v1 and ffmpeg_proc is not None:
            alpha_f = seg_fn(frame_u8)
            face_hull = cv2.convexHull(top1_q.astype(np.int32))
            face_mask = np.zeros((256, 256), dtype=np.uint8)
            cv2.fillPoly(face_mask, list((face_hull,)), 255)
            face_mask = cv2.erode(face_mask, np.ones((5, 5), np.uint8), iterations=1)
            alpha_f = np.maximum(alpha_f, face_mask.astype(np.float32))
            if prev_alpha is not None:
                alpha_f = 0.78 * prev_alpha + 0.22 * alpha_f
            prev_alpha = alpha_f.copy()
            alpha_u8 = cv2.GaussianBlur(np.clip(alpha_f, 0, 255).astype(np.uint8), (5, 5), 0)
            _yy, _xx = np.mgrid.__getitem__((slice(0, 256), slice(0, 256))).astype(np.float32) / 255.0
            _rad_r = np.sqrt(((_xx - 0.5) / 0.47) ** 2 + ((_yy - 0.50) / 0.47) ** 2)
            _ring_boost = (1.0 + np.exp(-((_rad_r - 0.965) / 0.018) ** 2))[..., np.newaxis]
            frame_ring_u8 = np.clip(frame_u8.astype(np.float32) * _ring_boost, 0, 255).astype(np.uint8)
            bgra_u8 = np.dstack((frame_ring_u8, alpha_u8))
            ffmpeg_proc.stdin.write(bgra_u8.tobytes())
        elif run_v1 and out is not None:
            out.write(_enhance_sharpness_contrast(frame_u8, strength=float(args.sharpen)))

        if i % 10 == 0 or i >= total_frames - 2:
            print(f'  кадр {i}/{total_frames}: rowid={chosen_rowid}, sim_audio={valid_sims[best_i]:.3f}, sim_video={best_sim_video:.3f}', flush=True)

    if lips_steps:
        yaw_span = (max(chosen_yaws) - min(chosen_yaws)) if chosen_yaws else 0.0
        pitch_span = (max(chosen_pitchs) - min(chosen_pitchs)) if chosen_pitchs else 0.0
        nose_dx = (max(nose_xs) - min(nose_xs)) if nose_xs else 0.0
        nose_dy = (max(nose_ys) - min(nose_ys)) if nose_ys else 0.0
        vis_med = float(np.median(vis_steps)) if vis_steps else 0.0
        vis_p95 = float(np.percentile(vis_steps, 95)) if vis_steps else 0.0
        vis_jumps = int(sum(1 for v in vis_steps if v > 15.0))
        drift_med = float(np.median(anchor_drifts)) if anchor_drifts else 0.0
        drift_p95 = float(np.percentile(anchor_drifts, 95)) if anchor_drifts else 0.0
        drift_end = float(anchor_drifts[-1]) if anchor_drifts else 0.0
        print(f'[stats] Уникальных кадров: {len(unique_rowids)}/{total_frames}, шаг губ: медиана={np.median(lips_steps):.2f}px, макс={np.max(lips_steps):.2f}px | поворот: yaw={yaw_span:.3f} ({nose_dx:.1f}px), pitch={pitch_span:.3f} ({nose_dy:.1f}px) | виз.скачок MAE: медиана={vis_med:.2f}, p95={vis_p95:.2f}, прыжков(>15)={vis_jumps} | дрейф от старта MAE: медиана={drift_med:.2f}, p95={drift_p95:.2f}, финиш={drift_end:.2f}', flush=True)
    con.close()

    if use_alpha and run_v1 and ffmpeg_proc is not None:
        ffmpeg_proc.stdin.close()
        _, ff_err = ffmpeg_proc.communicate()
        if ffmpeg_proc.returncode == 0:
            print(f'[done, alpha WebM] {out_path}', flush=True)
        else:
            print(f'ffmpeg WebM error: {ff_err.decode("utf-8", errors="replace")[-400:]}', file=sys.stderr)
    elif (not use_alpha) and run_v1 and out is not None:
        out.release()
        final_out = str(out_path).replace('.mp4', '_with_audio.mp4')
        cmd = ['ffmpeg', '-y', '-i', str(out_path), '-i', str(audio_path), '-c:v', 'copy', '-c:a', 'aac', '-shortest', final_out]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            os.remove(out_path)
            print(f'[done] {final_out}', flush=True)
        except subprocess.CalledProcessError:
            print(f'[done, без звука] {out_path}', flush=True)

    if run_v2 and saved_frames_u8:
        if args.mode == '2':
            mesh_out = str(out_path)
        else:
            ext = '.webm' if use_alpha else '.mp4'
            mesh_out = str(out_path).replace(ext, f'_mesh{ext}')
            if mesh_out == str(out_path):
                mesh_out = str(out_path) + f'_mesh{ext}'
        render_window_texture_video(
            saved_frames_u8, saved_render_qs, args.fps, audio_path, mesh_out,
            win_sec=max(0.5, float(args.mesh_window)), sharpen_strength=float(args.sharpen),
            out_size=int(args.out_size), seg_fn=seg_fn, use_alpha=use_alpha,
        )


if __name__ == '__main__':
    main()
