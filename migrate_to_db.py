import sqlite3
from pathlib import Path
import numpy as np
import cv2
import collect # Импортируем, чтобы взять функцию audio_embed с n_mels=80

def main():
    raw_dir = Path(__file__).parent / "data/raw"
    db_path = Path(__file__).parent / "data/raw_80.db"
    
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS raw (q BLOB, img_jpg BLOB, audio_emb BLOB)")
    cur.execute("CREATE TABLE IF NOT EXISTS processed_videos (name TEXT PRIMARY KEY)")
    
    # Берем только Катю для теста
    files = [f for f in raw_dir.glob("*.npz") if "Катя" in f.name]
    print(f"Файлов для миграции: {len(files)}")
    
    total_frames = 0
    for f in files:
        print(f"Читаем {f.name}...", flush=True)
        try:
            z = np.load(f, allow_pickle=True)
            q_arr, img_arr = z["q"], z["img"]
            audio = collect.extract_audio(f.with_suffix(".mp4")) # хак, но у нас нет аудио в npz
            
            for i in range(len(q_arr)):
                q_bytes = q_arr[i].tobytes()
                _, jpg = cv2.imencode('.jpg', img_arr[i], [cv2.IMWRITE_JPEG_QUALITY, 90])
                
                # Пересчитываем эмбеддинг с 80 полосами
                # Нам нужен кусок аудио для этого кадра, но мы его не сохранили в npz!
                # Придется просто взять заглушку или перегенерировать коллект.
                pass
            
            print(f"  -> {f.name}: пропущено (нужен пересбор)")
        except Exception as e:
            print(f"  Ошибка: {e}")
            
    con.close()

if __name__ == "__main__":
    main()