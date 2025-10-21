# surveillance_v2.py
import os, time, cv2
import numpy as np
from datetime import datetime
from dotenv import load_dotenv

from db_v2 import load_all_embeddings_normalized, insert_event
from engine_insight import InsightEngine, SIM_THRESHOLD

load_dotenv()
SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", "./snapshots")
CAMERA_ID    = os.getenv("CAMERA_ID", "cam-1")
REFRESH_SEC  = int(os.getenv("EMBEDDING_REFRESH_SEC", "30"))
COOLDOWN_SEC = 8

os.makedirs(os.path.join(SNAPSHOT_DIR, "recognized"), exist_ok=True)
os.makedirs(os.path.join(SNAPSHOT_DIR, "unknown"), exist_ok=True)

last_seen_emp = {}   # emp_id -> ts
last_seen_unknown = 0.0

def open_capture(src: str):
    # macOS webcam
    if src.isdigit():
        return cv2.VideoCapture(int(src), cv2.CAP_AVFOUNDATION)
    # RTSP/file
    cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    except Exception:
        pass
    return cap

def save_crop(frame, bbox, label):
    x1,y1,x2,y2 = bbox
    h,w = frame.shape[:2]
    pad=10
    l, t = max(0, x1-pad), max(0, y1-pad)
    r, b = min(w, x2+pad), min(h, y2+pad)
    crop = frame[t:b, l:r]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    subdir = "recognized" if label != "Unknown" else "unknown"
    fname  = f"{label}_{ts}.jpg" if label!="Unknown" else f"unknown_{ts}.jpg"
    out = os.path.join(SNAPSHOT_DIR, subdir, fname)
    cv2.imwrite(out, crop)
    return out

def main(source="0"):
    global last_seen_emp, last_seen_unknown

    print("🔄 Initializing InsightFace…")
    engine = InsightEngine(providers=["CPUExecutionProvider"])

    print("🔄 Loading embeddings from DB…")
    vecs, meta = load_all_embeddings_normalized()
    engine.rebuild_index(vecs, meta)
    last_reload = time.time()
    print(f"✅ Embeddings in index: {len(meta)} (threshold={SIM_THRESHOLD})")

    cap = open_capture(source)
    if not cap.isOpened():
        raise SystemExit(f"❌ Could not open video source: {source}")

    print("✅ Surveillance v2 running. Press 'q' to quit.")
    last, frames, fps = time.time(), 0, 0.0

    while True:
        # hot-reload embeddings/index
        if time.time() - last_reload > REFRESH_SEC:
            vecs, meta = load_all_embeddings_normalized()
            engine.rebuild_index(vecs, meta)
            last_reload = time.time()
            print(f"♻️ Refreshed index with {len(meta)} vectors.")

        ok, frame = cap.read()
        if not ok:
            print("⚠️ Frame grab failed. Reconnecting…")
            cap.release(); time.sleep(0.5); cap = open_capture(source); continue

        detections = engine.encode_faces(frame)  # [{'bbox':(l,t,r,b),'embedding':vec}, ...]

        now_ts = time.time()
        for det in detections:
            bbox = det["bbox"]
            emb  = det["embedding"]

            emp_id, name, score = engine.match(emb)
            label = name if emp_id is not None else "Unknown"
            color = (0,255,0) if label!="Unknown" else (0,0,255)

            x1,y1,x2,y2 = bbox
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            tag = f"{label} ({score:.2f})" if score is not None else label
            cv2.putText(frame, tag, (x1, max(30, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # cooldown
            allow = False
            if label != "Unknown":
                last_t = last_seen_emp.get(emp_id, 0.0)
                if now_ts - last_t > COOLDOWN_SEC:
                    allow = True
                    last_seen_emp[emp_id] = now_ts
            else:
                if now_ts - last_seen_unknown > COOLDOWN_SEC:
                    allow = True
                    last_seen_unknown = now_ts

            if allow:
                snap = save_crop(frame, bbox, label)
                insert_event(CAMERA_ID, os.path.abspath(snap),
                             emp_id, float(score) if label!="Unknown" else None)

        # FPS overlay
        frames += 1
        now = time.time()
        if now - last >= 1.0:
            fps, frames, last = frames/(now-last), 0, now
        cv2.putText(frame, f"FPS: {fps:.1f}  Faces: {len(detections)}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Surveillance v2 - ArcFace + FAISS", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 (webcam) | rtsp://... | /path/to/video")
    args = ap.parse_args()
    main(args.source)
