import cv2, argparse, time, os
cv2.startWindowThread()
def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0",
                    help="0 (default webcam) or RTSP/URL/path")
    ap.add_argument("--scale", type=float, default=1.1,
                    help="pyramid scale factor (1.05–1.3)")
    ap.add_argument("--neighbors", type=int, default=5,
                    help="minNeighbors (3–7)")
    ap.add_argument("--minsize", type=int, default=60,
                    help="min face size (pixels)")
    return ap.parse_args()

def open_capture(src):
    return cv2.VideoCapture(int(src)) if src.isdigit() else cv2.VideoCapture(src)

if __name__ == "__main__":
    args = parse()
    src = args.source

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        raise SystemExit("❌ Haar cascade not found with your OpenCV install.")
    face_cascade = cv2.CascadeClassifier(cascade_path)

    cap = open_capture(src)
    if not cap.isOpened():
        raise SystemExit(f"❌ Could not open video source: {src}")

    print("✅ Face detection running. Press 'q' to quit.")
    last = time.time(); frames = 0; fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("⚠️ Frame grab failed. Reconnecting…")
            cap.release(); cap = open_capture(src); continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=args.scale,
            minNeighbors=args.neighbors,
            minSize=(args.minsize, args.minsize)
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        frames += 1; now = time.time()
        if now - last >= 1.0:
            fps, frames, last = frames/(now-last), 0, now
        cv2.putText(frame, f"FPS: {fps:.1f}  Faces: {len(faces)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Step 2 - Face Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()