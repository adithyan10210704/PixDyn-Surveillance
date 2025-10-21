# db_v2.py
import os, pickle, mysql.connector, numpy as np
from dotenv import load_dotenv
load_dotenv()
def load_all_embeddings_normalized():
    """
    Loads all 512-D ArcFace embeddings from the database as float32 numpy arrays.
    Filters out any legacy 128-D vectors automatically.
    Returns:
      vecs: np.ndarray of shape (N, 512)
      meta: list[(employee_id, name)]
    """
    import pickle, numpy as np
    db = get_db()
    cur = db.cursor()
    cur.execute("""
        SELECT e.employee_id, em.name, e.embedding
        FROM face_embeddings e
        JOIN employees em ON e.employee_id = em.employee_id
    """)

    vecs, meta = [], []
    for emp_id, name, blob in cur.fetchall():
        # Convert from bytes → float32 vector
        arr = np.frombuffer(blob, dtype=np.float32).copy()
        if arr.shape[0] != 512:
            continue  # skip old 128-D ones
        # Normalize to unit length for cosine similarity
        arr /= (np.linalg.norm(arr) + 1e-10)
        vecs.append(arr)
        meta.append((emp_id, name))

    cur.close()
    db.close()

    if len(vecs) == 0:
        return np.zeros((0,512), dtype=np.float32), []
    return np.vstack(vecs).astype(np.float32), meta

def get_db():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST","localhost"),
        user=os.getenv("MYSQL_USER","root"),
        password=os.getenv("MYSQL_PASSWORD",""),
        database=os.getenv("MYSQL_DB","pixdyn"),
        autocommit=True,
    )

def insert_event(camera_id, snapshot_uri, employee_id, score):
    db = get_db(); cur = db.cursor()
    cur.execute("""INSERT INTO events (camera_id, employee_id, snapshot_uri, match_score)
                   VALUES (%s,%s,%s,%s)""",
                (camera_id, employee_id, snapshot_uri, score))
    cur.close(); db.close()

def insert_embedding_float32(employee_id: int, vec: np.ndarray, image_uri=None):
    vec = np.asarray(vec, dtype=np.float32)
    blob = vec.tobytes()  # 512 * 4 bytes = 2048
    db = get_db(); cur = db.cursor()
    cur.execute("""INSERT INTO face_embeddings (employee_id, embedding, image_uri)
                   VALUES (%s,%s,%s)""", (employee_id, blob, image_uri))
    cur.close(); db.close()
