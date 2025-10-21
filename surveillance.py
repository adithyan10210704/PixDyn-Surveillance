# surveillance.py
import os, time, cv2, numpy as np, face_recognition
from datetime import datetime
from dotenv import load_dotenv
from db import load_all_embeddings, insert_event

load_dotenv()

SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", "./snapshots")
CAMERA_ID    = os.getenv("CAMERA_ID", "cam-1")
THRESHOLD    = float(os.getenv("THRESHOLD", "0.55"))          # face_recognition distance
REFRESH_SEC  = int(os.getenv("EMBEDDING_REFRESH_SEC", "30"))  # reload DB embeddings
COOLDOWN_SEC = 8                                              # don't re-log same face within N seconds

os.makedirs(os.path.join(SNAPSHOT_DIR, "recognized"), exist_ok=True)
os.makedirs(os.path.join(SNAPSHOT_DIR, "unknown"), exist_ok=True)

# cooldown trackers
last_seen_emp = {}     # emp_id -> last timestamp
last_seen_unknown = 0.0

def open_capture(src: str):
    """Use AVFoundation for webcams on macOS; FFMPEG for RTSP/files."""
    if src.isdigit():
        return cv2.VideoCapture(int(src), cv2.CAP_AVFOUNDATION)
    # RTSP/file
    cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    # Optional: tame buffering/timeouts (won't error if unavailable)
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    except Exception:
        pass
    return cap

def save_crop(frame, box, label):
    top, right, bottom, left = box
    h, w = frame.shape[:2]
    pad = 10
    t, b = max(0, top - pad), min(h, bottom + pad)
    l, r = max(0, left - pad), min(w, right + pad)
    crop = frame[t:b, l:r]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    subdir = "recognized" if label != "Unknown" else "unknown"
    fname = f"{label}_{ts}.jpg" if label != "Unknown" else f"unknown_{ts}.jpg"
    out_path = os.path.join(SNAPSHOT_DIR, subdir, fname)
    cv2.imwrite(out_path, crop)
    return out_path

def main(source="0"):
    global last_seen_emp, last_seen_unknown  

    print("🔄 Loading embeddings from DB…")
    known_vecs, meta = load_all_embeddings()   # meta: list[(employee_id, name)]
    last_reload = time.time()

    cap = open_capture(source)
    if not cap.isOpened():
        raise SystemExit(f"❌ Could not open video source: {source}")

    print("✅ Surveillance running. Press 'q' to quit.")
    last, frames, fps = time.time(), 0, 0.0


    while True:
        # hot-reload embeddings
        if time.time() - last_reload > REFRESH_SEC:
            known_vecs, meta = load_all_embeddings()
            last_reload = time.time()
            print(f"♻️ Refreshed embeddings: {len(known_vecs)} vectors")

        ok, frame = cap.read()
        if not ok:
            print("⚠️ Frame grab failed. Reconnecting…")
            cap.release(); time.sleep(0.5); cap = open_capture(source); continue

        # speedup: 1/4 size encode
        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        boxes_s = face_recognition.face_locations(rgb_small, model="hog")  # 'cnn' if dlib with CUDA
        encs_s  = face_recognition.face_encodings(rgb_small, boxes_s)

        now_ts = time.time()

        for box_s, enc in zip(boxes_s, encs_s):
            # match
            name, emp_id, best = "Unknown", None, None
            if known_vecs:
                dists = face_recognition.face_distance(known_vecs, enc)
                idx = int(np.argmin(dists))
                best = float(dists[idx])
                if best <= THRESHOLD:
                    emp_id, name = meta[idx][0], meta[idx][1]

            # scale box back to full-res
            top, right, bottom, left = [v * 4 for v in box_s]
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            tag = f"{name} ({best:.2f})" if best is not None and name != "Unknown" else name
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, tag, (left, max(30, top - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # cooldown logic
            allow_log = False
            if name != "Unknown":
                last_t = last_seen_emp.get(emp_id, 0.0)
                if now_ts - last_t > COOLDOWN_SEC:
                    allow_log = True
                    last_seen_emp[emp_id] = now_ts
            else:
                if now_ts - last_seen_unknown > COOLDOWN_SEC:
                    allow_log = True
                    last_seen_unknown = now_ts

            if allow_log:
                snap_path = save_crop(frame, (top, right, bottom, left), name)
                insert_event(
                    CAMERA_ID,
                    os.path.abspath(snap_path),
                    emp_id,
                    best if name != "Unknown" else None
                )

        # FPS overlay
        frames += 1
        now = time.time()
        if now - last >= 1.0:
            fps, frames, last = frames / (now - last), 0, now
        cv2.putText(frame, f"FPS: {fps:.1f}  Faces: {len(boxes_s)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Surveillance - Recognition & Logging", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 (webcam) | rtsp://... | /path/to/video")
    args = ap.parse_args()
    main(args.source)
