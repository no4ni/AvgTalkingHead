import sqlite3
import sys
from pathlib import Path
import numpy as np
import cv2

def main():
    db_path = Path(__file__).parent / "data/groups.db"
    out_path = Path(__file__).parent / "data/index.npz"
    if not db_path.exists(): print("Нет базы groups.db", file=sys.stderr); return

    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("SELECT q, img_jpg, sum_emb FROM groups")

    qs, imgs, embs = [], [], []
    for q_blob, img_jpg_blob, sum_emb_blob in cur:
        qs.append(np.frombuffer(q_blob, dtype=np.uint8).reshape(478, 2))
        imgs.append(cv2.imdecode(np.frombuffer(img_jpg_blob, np.uint8), cv2.IMREAD_COLOR))
        embs.append(np.frombuffer(sum_emb_blob, dtype=np.float64).astype(np.float32))
    
    con.close()
    if not qs: print("Пусто", file=sys.stderr); return

    qs = np.stack(qs)
    imgs = np.stack(imgs)
    embs = np.stack(embs)
    
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embs = embs / norms

    np.savez_compressed(out_path, q=qs, img=imgs, audio_emb=embs)
    print(f"[done] {out_path} (записей: {len(qs)})", flush=True)

if __name__ == "__main__":
    main()