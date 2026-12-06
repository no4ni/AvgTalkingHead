from pathlib import Path
import sqlite3
import cv2
import numpy as np

db_path = str(Path(__file__).resolve().parent / "data" / "groups_anon.db")
target_bgr = np.array([120.0, 130.0, 160.0])

con = sqlite3.connect(db_path)
cur_read = con.cursor()
cur_write = con.cursor()

cur_read.execute("SELECT COUNT(*) FROM groups")
total = cur_read.fetchone()[0]
print(f"Записей до WB: {total}", flush=True)

cur_read.execute("SELECT rowid, img_jpg FROM groups")
i = 0
while True:
    rows = cur_read.fetchmany(1000)
    if not rows: break
    
    updates = []
    for rowid, jpg_blob in rows:
        img = cv2.imdecode(np.frombuffer(jpg_blob, np.uint8), cv2.IMREAD_COLOR)
        if img is None: continue
        
        curr_mean = img.mean(axis=(0, 1))
        curr_mean = np.maximum(curr_mean, 1.0)
        gain = target_bgr / curr_mean
        
        # Ограничиваем усиление (толерантность к пересветам)
        gain = np.clip(gain, 0.5, 2.5)
        
        img_bal = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        _, new_jpg = cv2.imencode('.jpg', img_bal, [cv2.IMWRITE_JPEG_QUALITY, 90])
        updates.append((new_jpg.tobytes(), rowid))
    
    cur_write.executemany("UPDATE groups SET img_jpg=? WHERE rowid=?", updates)
    con.commit()
    
    i += len(rows)
    print(f"WB обработано {i}/{total}...", flush=True)

print("Считаем перцентили...", flush=True)
cur_read.execute("SELECT img_jpg FROM groups")
means, stds, whites = [], [], []
i = 0
while True:
    rows = cur_read.fetchmany(1000)
    if not rows: break
    for (jpg_blob,) in rows:
        img = cv2.imdecode(np.frombuffer(jpg_blob, np.uint8), cv2.IMREAD_COLOR)
        means.append(np.mean(img))
        stds.append(np.std(img))
        whites.append(np.mean(np.all(img > 250, axis=-1)))
    i += len(rows)

means, stds, whites = np.array(means), np.array(stds), np.array(whites)
print("Средняя яркость (mean):", np.percentile(means, [0, 1, 5, 50, 95, 99, 100]))
print("Контраст (std):", np.percentile(stds, [0, 1, 5, 50, 95, 99, 100]))
print("Доля белых пикселей (>250):", np.percentile(whites, [0, 1, 5, 50, 95, 99, 100]))

con.close()