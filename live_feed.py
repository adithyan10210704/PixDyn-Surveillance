import cv2, argparse, time
cv2.startWindowThread()
def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0",
                    help="0 (default webcam) or RTSP/URL/path")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    return ap.parse_args()

def open_capture(src):
    # allow numeric webcam index or string (rtsp/file)
    cap = cv2.VideoCapture(int(src)) if src.isdigit() else cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap

if __name__ == "__main__":
    args = parse()
    src = args.source
    cap = open_capture(src)

    if not cap.isOpened():
        raise SystemExit(f"❌ Could not open video source: {src}")

    print("✅ Streaming started. Press 'q' to quit.")
    last = time.time(); frames = 0; fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("⚠️ Frame grab failed. Reconnecting…")
            time.sleep(0.3)
            cap.release()
            cap = open_capture(src)
            continue

        frames += 1
        now = time.time()
        if now - last >= 1.0:
            fps, frames, last = frames/(now-last), 0, now

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Step 1 - Live Feed", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()