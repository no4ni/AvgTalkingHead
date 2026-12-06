import sqlite3
from pathlib import Path
import numpy as np
import cv2

BORDER_PTS = np.array([
    [0, 0], [127, 0], [255, 0],
    [0, 127], [255, 127],
    [0, 255], [127, 255], [255, 255]
], dtype=np.float32)


def face_signature(qs_478):
    center = np.mean(qs_478, axis=1, keepdims=True)
    scale = np.linalg.norm(qs_478[:, 33] - qs_478[:, 263], axis=1, keepdims=True) + 1e-4
    norm = (qs_478 - center) / scale[:, :, None]
    idx = [10, 152, 234, 454, 33, 133, 362, 263, 1, 4, 61, 291, 70, 300]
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
    return np.stack([yaw * 2.0, pitch * 2.0, roll * 1.5, mouth_h * 3.0, mouth_w * 2.0, head_len], axis=1)


def warp_triangle(img_src, img_dst, t_src, t_dst):
    r1 = cv2.boundingRect(np.float32([t_src]))
    r2 = cv2.boundingRect(np.float32([t_dst]))
    if r1[2] <= 0 or r1[3] <= 0 or r2[2] <= 0 or r2[3] <= 0:
        return
    t1_rect = [(t_src[i][0] - r1[0], t_src[i][1] - r1[1]) for i in range(3)]
    t2_rect = [(t_dst[i][0] - r2[0], t_dst[i][1] - r2[1]) for i in range(3)]
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0), 16, 0)
    img1_rect = img_src[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
    if img1_rect.size == 0:
        return
    M = cv2.getAffineTransform(np.float32(t1_rect), np.float32(t2_rect))
    warped = cv2.warpAffine(img1_rect, M, (r2[2], r2[3]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    dst_slice = img_dst[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]]
    img_dst[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]] = dst_slice * (1.0 - mask) + warped * mask


def build_delaunay_indices(pts):
    subdiv = cv2.Subdiv2D((0, 0, 256, 256))
    for p in pts:
        subdiv.insert((float(np.clip(p[0], 0, 255)), float(np.clip(p[1], 0, 255))))
    tris = subdiv.getTriangleList()
    indices = []
    for t in tris:
        tri_pts = np.array([[t[0], t[1]], [t[2], t[3]], [t[4], t[5]]], dtype=np.float32)
        if np.any(tri_pts < 0) or np.any(tri_pts > 255):
            continue
        idx = []
        ok = True
        for tp in tri_pts:
            d = np.linalg.norm(pts - tp, axis=1)
            k = int(np.argmin(d))
            if d[k] > 1.5:
                ok = False
                break
            idx.append(k)
        if ok and len(set(idx)) == 3:
            indices.append(tuple(idx))
    return indices


def morph_pair(img_a, q_a, img_b, q_b):
    q_mid = 0.5 * (q_a + q_b)
    pts_a = np.vstack([q_a, BORDER_PTS])
    pts_b = np.vstack([q_b, BORDER_PTS])
    pts_m = np.vstack([q_mid, BORDER_PTS])
    tri_idx = build_delaunay_indices(pts_m)
    out_a = img_a.astype(np.float32).copy()
    out_b = img_b.astype(np.float32).copy()
    for i0, i1, i2 in tri_idx:
        t_m = [pts_m[i0], pts_m[i1], pts_m[i2]]
        warp_triangle(img_a, out_a, [pts_a[i0], pts_a[i1], pts_a[i2]], t_m)
        warp_triangle(img_b, out_b, [pts_b[i0], pts_b[i1], pts_b[i2]], t_m)
    blended = np.clip(0.5 * out_a + 0.5 * out_b, 0, 255).astype(np.uint8)
    return blended, np.clip(np.rint(q_mid), 0, 255).astype(np.uint8)


def main():
    base_dir = Path(__file__).parent / "data"
    src_db = base_dir / "groups.db"
    dst_db = base_dir / "test_anon.db"
    if dst_db.exists():
        dst_db.unlink()

    con = sqlite3.connect(str(src_db))
    total = con.execute("SELECT COUNT(*) FROM groups").fetchone()[0]
    step = max(1, total // 1200)
    rows = con.execute("SELECT rowid, q, count, img_jpg, sum_emb FROM groups WHERE rowid % ? = 0 LIMIT 1200", (step,)).fetchall()
    con.close()

    qs = np.array([np.frombuffer(r[1], dtype=np.uint8).reshape(478, 2).astype(np.float32) for r in rows])
    embs_raw = np.array([np.frombuffer(r[4], dtype=np.float64).astype(np.float32) for r in rows])
    embs = embs_raw / (np.linalg.norm(embs_raw, axis=1, keepdims=True) + 1e-8)

    sigs = face_signature(qs)
    poses = pose_and_mouth_vec(qs)

    used = np.zeros(len(rows), dtype=bool)
    pairs = []
    for i in range(len(rows)):
        if used[i]:
            continue
        sig_d = np.linalg.norm(sigs - sigs[i], axis=1)
        valid = (~used) & (sig_d > 0.14)
        valid[i] = False
        cand = np.where(valid)[0]
        if len(cand) == 0:
            continue
        voice_sim = embs[cand] @ embs[i]
        pose_d = np.linalg.norm(poses[cand] - poses[i], axis=1)
        score = voice_sim * 2.0 - pose_d * 0.45
        best_j = int(cand[int(np.argmax(score))])
        used[i] = True
        used[best_j] = True
        pairs.append((i, best_j))
        if len(pairs) >= 120:
            break

    out_con = sqlite3.connect(str(dst_db))
    out_con.execute("CREATE TABLE groups (key BLOB PRIMARY KEY, q BLOB, count INTEGER, img_jpg BLOB, sum_emb BLOB)")

    preview_rows = []
    for i, j in pairs:
        img_a = cv2.imdecode(np.frombuffer(rows[i][3], np.uint8), cv2.IMREAD_COLOR)
        img_b = cv2.imdecode(np.frombuffer(rows[j][3], np.uint8), cv2.IMREAD_COLOR)
        if img_a is None or img_b is None:
            continue
        merged_img, merged_q = morph_pair(img_a, qs[i], img_b, qs[j])
        _, jpg_buf = cv2.imencode(".jpg", merged_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        new_count = int(rows[i][2]) + int(rows[j][2])
        new_emb = (np.frombuffer(rows[i][4], dtype=np.float64) + np.frombuffer(rows[j][4], dtype=np.float64)).tobytes()
        q_bytes = merged_q.tobytes()
        out_con.execute("INSERT OR IGNORE INTO groups (key, q, count, img_jpg, sum_emb) VALUES (?, ?, ?, ?, ?)",
                        (q_bytes, q_bytes, new_count, jpg_buf.tobytes(), new_emb))
        if len(preview_rows) < 6:
            preview_rows.append(np.hstack([img_a, img_b, merged_img]))

    out_con.commit()
    out_con.close()

    if preview_rows:
        grid = np.vstack(preview_rows)
        prev_path = base_dir / "test_anon_preview.png"
        cv2.imwrite(str(prev_path), grid)
        print(f"OK: merged {len(pairs)} pairs (from {len(pairs)*2} rows) -> {dst_db.name}, preview: {prev_path}")


if __name__ == "__main__":
    main()