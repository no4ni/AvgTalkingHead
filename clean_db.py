from pathlib import Path
import sqlite3
import cv2
import numpy as np

db_path = str(Path(__file__).resolve().parent / "data" / "groups_anon.db")
con = sqlite3.connect(db_path)
cur_read = con.cursor()
cur_write = con.cursor()

cur_read.execute("SELECT COUNT(*) FROM groups")
total = cur_read.fetchone()[0]
print(f"Записей до чистки: {total}", flush=True)

cur_read.execute("SELECT rowid, img_jpg FROM groups")
deleted = 0
i = 0

while True:
    rows = cur_read.fetchmany(2000)
    if not rows: break
    
    to_delete = []
    for rowid, jpg_blob in rows:
        img = cv2.imdecode(np.frombuffer(jpg_blob, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            to_delete.append(rowid)
            continue
            
        mean_val = np.mean(img)
        std_dev = np.std(img)
        white_ratio = np.mean(np.all(img > 250, axis=-1))
        
        if mean_val < 40 or std_dev < 30 or white_ratio > 0.2:
            to_delete.append(rowid)
            
    if to_delete:
        cur_write.executemany("DELETE FROM groups WHERE rowid=?", [(r,) for r in to_delete])
        con.commit()
        deleted += len(to_delete)
        
    i += len(rows)
    print(f"Проверено {i}/{total}, удалено мусора: {deleted}", flush=True)

print(f"Чистка завершена. Удалено {deleted} кадров.", flush=True)
print("Сжимаем базу (VACUUM)...", flush=True)
cur_write.execute("VACUUM")
con.close()
print("База сжата!", flush=True)