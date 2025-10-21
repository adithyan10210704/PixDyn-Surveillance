# bulk_register.py  (auto-adds image_uri if missing)
import os, re, pickle, mysql.connector, numpy as np, cv2, face_recognition
from pathlib import Path

DB = dict(host="localhost", user="root", password="unni1234", database="pixdyn")

def get_db():
    return mysql.connector.connect(**DB)

def ensure_schema(cur):
    cur.execute("""
        SELECT COUNT(*) FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA=%s AND TABLE_NAME='face_embeddings' AND COLUMN_NAME='image_uri'
    """, (DB["database"],))
    exists = cur.fetchone()[0] > 0
    if not exists:
        cur.execute("ALTER TABLE face_embeddings ADD COLUMN image_uri VARCHAR(255) NULL AFTER embedding")

def get_or_create_employee(cur, name):
    cur.execute("SELECT employee_id FROM employees WHERE name=%s LIMIT 1", (name,))
    row = cur.fetchone()
    if row: return row[0]
    cur.execute("INSERT INTO employees (name, department) VALUES (%s,%s)", (name, None))
    return cur.lastrowid

def image_already_imported(cur, img_path):
    try:
        cur.execute("SELECT id FROM face_embeddings WHERE image_uri=%s LIMIT 1", (img_path,))
        return cur.fetchone() is not None
    except mysql.connector.Error:
        # if column still missing for any reason, just don't dedup
        return False

def insert_embedding(cur, emp_id, vec, img_path=None):
    blob = pickle.dumps(vec, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        cur.execute(
            "INSERT INTO face_embeddings (employee_id, embedding, image_uri) VALUES (%s,%s,%s)",
            (emp_id, blob, img_path),
        )
    except mysql.connector.Error:
        # fallback if image_uri not present
        cur.execute(
            "INSERT INTO face_embeddings (employee_id, embedding) VALUES (%s,%s)",
            (emp_id, blob),
        )

def encode_image(path: Path):
    img = cv2.imread(str(path))
    if img is None: return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb)
    if not boxes: return None
    encs = face_recognition.face_encodings(rgb, boxes)
    return encs[0] if encs else None

def guess_person_name_from_filename(stem: str) -> str:
    token = re.split(r"[_\-\(\)\[\]\s]+", stem)[0]
    return token.strip().title()

def iter_people(root: Path):
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    exts = (".jpg",".jpeg",".png",".bmp",".JPG",".PNG",".JPEG",".BMP")
    if subdirs:
        for d in sorted(subdirs):
            imgs = [p for p in d.iterdir() if p.suffix in exts]
            if imgs: yield d.name, imgs
    else:
        files = [p for p in root.iterdir() if p.suffix in exts and p.is_file()]
        groups = {}
        for f in files:
            groups.setdefault(guess_person_name_from_filename(f.stem), []).append(f)
        for name, imgs in groups.items():
            if imgs: yield name, imgs

def main(root="dataset/known"):
    root = Path(root)
    if not root.exists():
        raise SystemExit(f"❌ Folder not found: {root}")

    db = get_db(); cur = db.cursor()
    ensure_schema(cur)

    total_added = 0; any_found = False
    for person_name, images in iter_people(root):
        any_found = True
        emp_id = get_or_create_employee(cur, person_name)
        print(f"\n➡️  {person_name} (employee_id={emp_id})")
        added = 0
        for imgp in images:
            imgp_str = str(imgp.resolve())
            if image_already_imported(cur, imgp_str):
                continue
            vec = encode_image(imgp)
            if vec is None:
                print(f"   · no face in {imgp.name}, skipped.")
                continue
            insert_embedding(cur, emp_id, vec, imgp_str)
            added += 1
        total_added += added
        print(f"   · added {added} new embedding(s)")

    if not any_found:
        print("⚠️ No images found under dataset/known. Add .jpg/.png files first.")
    else:
        db.commit()
        print(f"\n✅ Done. Total new embeddings added: {total_added}")

    cur.close(); db.close()

if __name__ == "__main__":
    main()
