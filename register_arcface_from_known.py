# register_arcface_from_lfw.py
import os
import time
import cv2
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
from insightface.app import FaceAnalysis

from db_v2 import get_db, insert_embedding_float32

load_dotenv()

# ---------- Config ----------
LFW_ROOT        = os.getenv("LFW_ROOT", "lfw-deepfunneled")  # path to Kaggle-extracted folder
DET_SIZE        = int(os.getenv("INSIGHT_DET_SIZE", "640"))  # 640 or 960
DET_THRESH      = float(os.getenv("INSIGHT_DET_THRESH", "0.5"))  # lower (e.g., 0.3) if many misses
BATCH_COMMIT    = int(os.getenv("LFW_BATCH_COMMIT", "500"))  # commit every N inserts
SAMPLE_LIMIT    = int(os.getenv("LFW_SAMPLE_LIMIT", "0"))    # 0 = all, else limit for quick tests
# -----------------------------

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def ensure_employee(cur, name: str, department: str = "LFW") -> int:
    """Get or create an employee_id for the given person name."""
    cur.execute("SELECT employee_id FROM employees WHERE name=%s LIMIT 1", (name,))
    row = cur.fetchone()
    if row:
        return row[0]
    cur.execute("INSERT INTO employees (name, department) VALUES (%s,%s)", (name, department))
    return cur.lastrowid


def image_already_imported(cur, abs_path: str) -> bool:
    """Avoid duplicate inserts for the same image file."""
    cur.execute("SELECT 1 FROM face_embeddings WHERE image_uri=%s LIMIT 1", (abs_path,))
    return cur.fetchone() is not None


def best_face(faces):
    """Select the best detection by (score, area)."""
    if not faces:
        return None
    def key(f):
        score = getattr(f, "det_score", 0.0)
        x1, y1, x2, y2 = f.bbox
        area = (x2 - x1) * (y2 - y1)
        return (score, area)
    return max(faces, key=key)


def list_people_images(root: str):
    """Yield (person_name, image_path) for all images under root."""
    people = []
    if not os.path.isdir(root):
        raise SystemExit(
            f"❌ LFW folder not found: {root}\n"
            f"   Make sure you extracted the Kaggle dataset so it looks like:\n"
            f"   {root}/George_W_Bush/George_W_Bush_0001.jpg"
        )
    for person in sorted(os.listdir(root)):
        pdir = os.path.join(root, person)
        if not os.path.isdir(pdir):
            continue
        for fname in sorted(os.listdir(pdir)):
            if fname.lower().endswith(IMG_EXTS):
                people.append((person, os.path.join(pdir, fname)))
    return people


def main():
    print(f"📦 Scanning LFW at: {os.path.abspath(LFW_ROOT)}")
    pairs = list_people_images(LFW_ROOT)
    if SAMPLE_LIMIT > 0:
        pairs = pairs[:SAMPLE_LIMIT]
        print(f"🔎 Using SAMPLE_LIMIT={SAMPLE_LIMIT} images for a quick run.")
    print(f"✅ Found {len(pairs)} image files.")

    print("🔄 Initializing InsightFace (RetinaFace + ArcFace)…")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(DET_SIZE, DET_SIZE))
    # Lowering detection threshold (optional) to catch small/low-contrast faces
    try:
        app.det_thresh = DET_THRESH
    except Exception:
        pass

    db = get_db()
    cur = db.cursor()

    inserted, skipped = 0, 0
    t0 = time.time()

    for i, (person_name, img_path) in enumerate(tqdm(pairs, desc="Encoding LFW")):
        img = cv2.imread(img_path)
        if img is None:
            skipped += 1
            continue

        abs_path = os.path.abspath(img_path)
        if image_already_imported(cur, abs_path):
            # Already stored — skip quietly to allow re-runs
            continue

        faces = app.get(img)  # accepts BGR
        f = best_face(faces)
        if f is None:
            skipped += 1
            continue

        # 512-D ArcFace embedding (normalized)
        emb = getattr(f, "normed_embedding", None)
        if emb is None:
            emb = getattr(f, "embedding", None)
            if emb is None:
                skipped += 1
                continue
            emb = np.asarray(emb, dtype=np.float32)
            emb /= (np.linalg.norm(emb) + 1e-10)
        else:
            emb = np.asarray(emb, dtype=np.float32)

        if emb.shape[0] != 512:
            skipped += 1
            continue

        emp_id = ensure_employee(cur, person_name, department="LFW")
        insert_embedding_float32(emp_id, emb, image_uri=abs_path)
        inserted += 1

        if inserted % BATCH_COMMIT == 0:
            db.commit()

    db.commit()
    cur.close(); db.close()

    dt = time.time() - t0
    print(f"\n✅ Done. Inserted: {inserted:,}  |  Skipped: {skipped:,}  |  Time: {dt:.1f}s")
    print("   Tip: tune INSIGHT_DET_SIZE=960 and/or INSIGHT_DET_THRESH=0.3 for harder images.")


if __name__ == "__main__":
    main()
