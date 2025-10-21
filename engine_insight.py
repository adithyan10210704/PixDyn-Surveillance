# engine_insight.py
import os, numpy as np
from dotenv import load_dotenv
load_dotenv()

# Detection + Embedding (512-D)
from insightface.app import FaceAnalysis

# Optional FAISS (fast nearest-neighbor); fall back to NumPy if import fails
_USE_FAISS = True
try:
    import faiss
except Exception:
    _USE_FAISS = False

SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.65"))
TOPK = int(os.getenv("TOPK", "1"))

class InsightEngine:
    def __init__(self, providers=None, det_size=(640,640)):
        # Initialize RetinaFace + ArcFace
        self.app = FaceAnalysis(name="buffalo_l", providers=providers or ["CPUExecutionProvider"])
        self.app.prepare(ctx_id=0, det_size=det_size)
        self.dim = 512
        self.index = None
        self.db_vecs = None  # stacked np.float32 (N, D), normalized
        self.meta = []       # [(employee_id, name), ...]

    def encode_faces(self, frame_bgr):
        """Return list of dicts: {'bbox': (l,t,r,b), 'embedding': np.float32(512,) normalized}"""
        faces = self.app.get(frame_bgr)  # accepts BGR np array
        out = []
        for f in faces:
            emb = getattr(f, "normed_embedding", None)
            if emb is None: emb = getattr(f, "embedding", None)
            if emb is None: continue
            emb = np.asarray(emb, dtype=np.float32)
            # ensure normalized (ArcFace expects cosine)
            n = np.linalg.norm(emb) + 1e-10
            emb = emb / n
            # bbox from insightface is [x1,y1,x2,y2]
            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            out.append({"bbox": (x1, y1, x2, y2), "embedding": emb})
        return out

    def rebuild_index(self, vecs, meta):
        """Rebuilds the FAISS index from embeddings + metadata."""
        # Safety check
        if vecs is None or len(vecs) == 0:
            print("⚠️ No embeddings provided — FAISS index not built.")
            self.index = None
            self.meta = []
            return

        # Normalize vectors (for cosine similarity)
        vecs_normed = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10)
        d = vecs_normed.shape[1]  # 512 for ArcFace

        # Initialize FAISS index
        idx = faiss.IndexFlatIP(d)  # inner product = cosine similarity (after normalization)
        idx.add(vecs_normed.astype(np.float32))

        self.index = idx
        self.meta = meta
        print(f"✅ FAISS index rebuilt with {len(meta)} embeddings (dim={d})")
        
    def match(self, emb_normed: np.ndarray):
        """Return (emp_id, name, score) using cosine similarity. score in [−1..1]."""
        if self.db_vecs is None or len(self.meta) == 0:
            return None, None, None

        q = emb_normed.astype("float32")
        q /= (np.linalg.norm(q) + 1e-10)

        if self.index is not None:
            D, I = self.index.search(q.reshape(1, -1), TOPK)
            sim = float(D[0][0])
            idx = int(I[0][0])
        else:
            sims = (self.db_vecs @ q)  # cosine similarity since normalized
            idx = int(np.argmax(sims))
            sim = float(sims[idx])

        if idx < 0:
            return None, None, None

        if sim >= SIM_THRESHOLD:
            emp_id, name = self.meta[idx]
            return emp_id, name, sim
        else:
            return None, None, sim
