import sqlite3
import sys
from pathlib import Path
import numpy as np
import cv2

def main():
    raw_db = Path(__file__).parent / "data/raw.db"
    groups_db = Path(__file__).parent / "data/groups.db"
    if groups_db.exists(): groups_db.unlink()

    con_raw = sqlite3.connect(raw_db)
    cur_raw = con_raw.cursor()
    
    con_grp = sqlite3.connect(groups_db)
    cur_grp = con_grp.cursor()
    cur_grp.execute("CREATE TABLE groups (key BLOB PRIMARY KEY, q BLOB, count INTEGER, img_jpg BLOB, sum_emb BLOB)")
    
    cur_raw.execute("SELECT q, img_jpg, audio_emb FROM raw")
    total_in, total_out = 0, 0
    
    # Индексы губ (61, 291, 13, 14, 0, 17) и глаз (33, 263, 159, 145, 386, 374)
    idx = [0, 13, 14, 17, 33, 61, 145, 159, 263, 291, 374, 386]
    
    while True:
        rows = cur_raw.fetchmany(1000)
        if not rows: break
        for q_blob, img_jpg_blob, emb_blob in rows:
            total_in += 1
            q = np.frombuffer(q_blob, dtype=np.uint8).reshape(478, 2)
            
            # Ключ: только координаты губ и глаз (с квантованием на 4)
            key = (q[idx] // 4).tobytes()
            
            emb = np.frombuffer(emb_blob, dtype=np.float32)

            cur_grp.execute("SELECT count, img_jpg, sum_emb FROM groups WHERE key=?", (key,))
            row = cur_grp.fetchone()

            if row is None:
                cur_grp.execute("INSERT INTO groups VALUES (?, ?, 1, ?, ?)", 
                            (key, q_blob, img_jpg_blob, emb.astype(np.float64).tobytes()))
                total_out += 1
            else:
                count, old_jpg_blob, old_emb_blob = row
                old_img = cv2.imdecode(np.frombuffer(old_jpg_blob, np.uint8), cv2.IMREAD_COLOR)
                new_img = cv2.imdecode(np.frombuffer(img_jpg_blob, np.uint8), cv2.IMREAD_COLOR)
                
                new_count = count + 1
                blended = ((old_img.astype(np.float32) * count + new_img) / new_count).astype(np.uint8)
                _, new_jpg = cv2.imencode('.jpg', blended, [cv2.IMWRITE_JPEG_QUALITY, 90])
                
                old_emb = np.frombuffer(old_emb_blob, dtype=np.float64)
                new_emb = (old_emb * count + emb) / new_count
                
                cur_grp.execute("UPDATE groups SET count=?, img_jpg=?, sum_emb=? WHERE key=?", 
                            (new_count, new_jpg.tobytes(), new_emb.tobytes(), key))
        
        if total_in % 10000 == 0:
            print(f"Обработано входа: {total_in}, групп: {total_out}", flush=True)

    con_raw.close()
    con_grp.commit()
    con_grp.close()
    print(f"[done] {groups_db} (всего входа: {total_in}, групп: {total_out})", flush=True)

if __name__ == "__main__":
    main()