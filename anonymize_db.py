import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import cv2

BORDER_PTS = np.array((
    (0, 0), (128, 0), (255, 0),
    (0, 128), (255, 128),
    (0, 255), (128, 255), (255, 255),
), dtype=np.float32)


def face_signature(qs_478):
    center = np.mean(qs_478, axis=1, keepdims=True)
    scale = np.linalg.norm(qs_478[:, 33] - qs_478[:, 263], axis=1, keepdims=True) + 1e-4
    norm = (qs_478 - center) / scale[:, :, None]
    idx = (1, 33, 263, 61, 291, 199, 10, 152, 234, 454, 70, 300)
    return norm[:, idx, :].reshape(len(qs_478), -1)


def pose_and_mouth_vec(qs_478):
    nose = qs_478[:, 1]
    eye_l = qs_478[:, 33]
    eye_r = qs_478[:, 263]
    chin = qs_478[:, 152]
    eye_mid = 0.5 * (eye_l + eye_r)
    scale = np.linalg.norm(eye_l - eye_r, axis=1) + 1e-4
    yaw = (nose[:, 0] - eye_mid[:, 0]) / scale
    pitch = (nose[:, 1] - eye_mid[:, 1]) / scale
    roll = (eye_r[:, 1] - eye_l[:, 1]) / scale
    mouth_h = np.linalg.norm(qs_478[:, 13] - qs_478[:, 14], axis=1) / scale
    mouth_w = np.linalg.norm(qs_478[:, 61] - qs_478[:, 291], axis=1) / scale
    head_len = np.linalg.norm(chin - eye_mid, axis=1) / scale
    return np.stack((yaw * 2.0, pitch * 2.0, roll * 1.5, mouth_h * 3.0, mouth_w * 2.0, head_len), axis=1)


def warp_triangle(img_src, img_dst, t_src, t_dst):
    rx1, ry1, rw1, rh1 = cv2.boundingRect(np.float32((t_src,)))
    rx2, ry2, rw2, rh2 = cv2.boundingRect(np.float32((t_dst,)))
    if rw1 <= 0 or rh1 <= 0 or rw2 <= 0 or rh2 <= 0:
        return
    t1_rect = tuple((sx - rx1, sy - ry1) for sx, sy in t_src)
    t2_rect = tuple((dx - rx2, dy - ry2) for dx, dy in t_dst)
    mask = np.zeros((rh2, rw2, 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0), 16, 0)
    img1_rect = img_src[ry1:ry1 + rh1, rx1:rx1 + rw1]
    if img1_rect.size == 0:
        return
    M = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
    warped = cv2.warpAffine(img1_rect, M, (rw2, rh2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    dst_slice = img_dst[ry2:ry2 + rh2, rx2:rx2 + rw2]
    img_dst[ry2:ry2 + rh2, rx2:rx2 + rw2] = dst_slice * (1.0 - mask) + warped * mask


def build_delaunay_indices(pts):
    subdiv = cv2.Subdiv2D((0, 0, 256, 256))
    for px, py in pts:
        subdiv.insert((float(np.clip(px, 0, 255)), float(np.clip(py, 0, 255))))
    tris = subdiv.getTriangleList()
    indices = list()
    for x1, y1, x2, y2, x3, y3 in tris:
        tri_pts = np.array(((x1, y1), (x2, y2), (x3, y3)), dtype=np.float32)
        if np.any(tri_pts < 0) or np.any(tri_pts > 255):
            continue
        idx = list()
        ok = True
        for tp in tri_pts:
            d = np.linalg.norm(pts - tp, axis=1)
            k = int(np.argmin(d))
            if d.item(k) > 1.5:
                ok = False
                break
            idx.append(k)
        if ok and len(set(idx)) == 3:
            indices.append(tuple(idx))
    return indices


def _worker_morph(task):
    jpg_a, q_a, cnt_a, emb_a, jpg_b, q_b, cnt_b, emb_b = task
    img_a = cv2.imdecode(np.frombuffer(jpg_a, np.uint8), cv2.IMREAD_COLOR)
    img_b = cv2.imdecode(np.frombuffer(jpg_b, np.uint8), cv2.IMREAD_COLOR)
    if img_a is None or img_b is None:
        return None
    q_mid = 0.5 * (q_a + q_b)
    pts_a = np.vstack((q_a, BORDER_PTS))
    pts_b = np.vstack((q_b, BORDER_PTS))
    pts_m = np.vstack((q_mid, BORDER_PTS))
    tri_idx = build_delaunay_indices(pts_m)
    out_a = img_a.astype(np.float32).copy()
    out_b = img_b.astype(np.float32).copy()
    for i0, i1, i2 in tri_idx:
        t_m = (pts_m[i0], pts_m[i1], pts_m[i2])
        warp_triangle(img_a, out_a, (pts_a[i0], pts_a[i1], pts_a[i2]), t_m)
        warp_triangle(img_b, out_b, (pts_b[i0], pts_b[i1], pts_b[i2]), t_m)
    blended = np.clip(0.5 * out_a + 0.5 * out_b, 0, 255).astype(np.uint8)
    merged_q = np.clip(np.rint(q_mid), 0, 255).astype(np.uint8)
    _, jpg_buf = cv2.imencode(".jpg", blended, (int(cv2.IMWRITE_JPEG_QUALITY), 85))
    new_count = int(cnt_a) + int(cnt_b)
    new_emb = (np.frombuffer(emb_a, dtype=np.float64) + np.frombuffer(emb_b, dtype=np.float64)).tobytes()
    q_bytes = merged_q.tobytes()
    return (q_bytes, q_bytes, new_count, jpg_buf.tobytes(), new_emb)


def main():
    t0 = time.time()
    base_dir = Path(__file__).parent / "data"
    src_db = base_dir / "groups.db"
    dst_db = base_dir / "groups_anon.db"
    existing_count = 0
    if dst_db.exists():
        _tmp = sqlite3.connect(str(dst_db))
        existing_count = int(_tmp.execute("SELECT COUNT(*) FROM groups").fetchone().item(0) if hasattr(_tmp.execute("SELECT COUNT(*) FROM groups").fetchone(), 'item') else _tmp.execute("SELECT COUNT(*) FROM groups").fetchone().__getitem__(0))
        _tmp.close()
        print(f"Найдена существующая база: {existing_count} кадров, дописываем остаток...", flush=True)

    print("Чтение метаданных из groups.db...", flush=True)
    con = sqlite3.connect(str(src_db))
    meta = con.execute("SELECT rowid, q, sum_emb FROM groups").fetchall()
    n = len(meta)
    print(f"Загружено {n} строк за {time.time() - t0:.1f}с", flush=True)

    rowids = np.array(tuple(r_id for r_id, _, _ in meta), dtype=np.int64)
    qs = np.array(tuple(np.frombuffer(q_b, dtype=np.uint8).reshape(478, 2).astype(np.float32) for _, q_b, _ in meta))
    embs_raw = np.array(tuple(np.frombuffer(emb_b, dtype=np.float64).astype(np.float32) for _, _, emb_b in meta))
    embs = embs_raw / (np.linalg.norm(embs_raw, axis=1, keepdims=True) + 1e-8)
    del meta, embs_raw

    sigs = face_signature(qs)
    poses = pose_and_mouth_vec(qs)

    print("Подбор пар (другой спикер + близкий звук и поза)...", flush=True)
    used = np.zeros(n, dtype=bool)
    pairs = list()
    block_size = 2048
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        pool_idx = np.where(~used)[0]
        if len(pool_idx) < 2:
            break
        if len(pool_idx) > 6000:
            rng = np.random.default_rng(start)
            cand_pool = rng.choice(pool_idx, size=6000, replace=False)
        else:
            cand_pool = pool_idx

        cand_embs = embs[cand_pool]
        cand_sigs = sigs[cand_pool]
        cand_poses = poses[cand_pool]

        for i in range(start, end):
            if used.item(i):
                continue
            sig_d = np.linalg.norm(cand_sigs - sigs[i], axis=1)
            mask = (cand_pool != i) & (~used[cand_pool]) & (sig_d > 0.14)
            valid_pos = np.where(mask)[0]
            if len(valid_pos) == 0:
                continue
            v_sim = cand_embs[valid_pos] @ embs[i]
            p_d = np.linalg.norm(cand_poses[valid_pos] - poses[i], axis=1)
            scores = v_sim * 2.0 - p_d * 0.45
            best_local = int(valid_pos.item(int(np.argmax(scores))))
            j = int(cand_pool.item(best_local))
            used.__setitem__(i, True)
            used.__setitem__(j, True)
            pairs.append((i, j))

        if (start // block_size) % 8 == 0:
            print(f"  обработано {end}/{n}, собрано пар: {len(pairs)} ({time.time() - t0:.1f}с)", flush=True)

    workers = max(2, min(8, (os.cpu_count() or 4)))
    print(f"Всего собрано пар: {len(pairs)}. Запуск параллельного морфинга ({workers} воркеров)...", flush=True)

    out_con = sqlite3.connect(str(dst_db))
    out_con.execute("PRAGMA journal_mode=OFF")
    out_con.execute("PRAGMA synchronous=OFF")
    out_con.execute("CREATE TABLE IF NOT EXISTS groups (key BLOB PRIMARY KEY, q BLOB, count INTEGER, img_jpg BLOB, sum_emb BLOB)")

    cur = con.cursor()
    written = existing_count
    chunk_sz = 400
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for c_start in range(existing_count, len(pairs), chunk_sz):
            chunk_pairs = pairs[c_start:c_start + chunk_sz]
            tasks = list()
            for i, j in chunk_pairs:
                rid_a, rid_b = int(rowids.item(i)), int(rowids.item(j))
                row_a = cur.execute("SELECT count, img_jpg, sum_emb FROM groups WHERE rowid=?", (rid_a,)).fetchone()
                row_b = cur.execute("SELECT count, img_jpg, sum_emb FROM groups WHERE rowid=?", (rid_b,)).fetchone()
                if row_a and row_b:
                    cnt_a, jpg_a, emb_a = row_a
                    cnt_b, jpg_b, emb_b = row_b
                    tasks.append((jpg_a, qs[i], cnt_a, emb_a, jpg_b, qs[j], cnt_b, emb_b))
            res_rows = list(r for r in ex.map(_worker_morph, tasks, chunksize=25) if r is not None)
            if res_rows:
                out_con.executemany("INSERT OR IGNORE INTO groups (key, q, count, img_jpg, sum_emb) VALUES (?, ?, ?, ?, ?)", res_rows)
                out_con.commit()
                written += len(res_rows)
            print(f"  записано {written}/{len(pairs)} кадров ({time.time() - t0:.1f}с)", flush=True)

    out_con.close()
    con.close()
    mb = dst_db.stat().st_size / (1024 * 1024)
    print(f"✅ Готово! Записано {written} кадров в {dst_db} ({mb:.1f} МБ) за {time.time() - t0:.1f}с", flush=True)


if __name__ == "__main__":
    main()