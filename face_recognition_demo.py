import cv2, face_recognition, os, time

# Load known faces
known_encodings, known_names = [], []
known_dir = "dataset/known"

for file in os.listdir(known_dir):
    path = os.path.join(known_dir, file)
    img = face_recognition.load_image_file(path)
    enc = face_recognition.face_encodings(img)
    if enc:
        known_encodings.append(enc[0])
        known_names.append(os.path.splitext(file)[0])  # name = filename

print(f"✅ Loaded {len(known_names)} known faces: {known_names}")

# Start camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("❌ Cannot access camera")

print("✅ Face recognition running. Press 'q' to quit.")
last = time.time(); frames, fps = 0, 0.0

while True:
    ok, frame = cap.read()
    if not ok: break

    # Resize frame for faster recognition
    small = cv2.resize(frame, (0,0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # Detect faces + encodings
    boxes = face_recognition.face_locations(rgb_small)
    encodings = face_recognition.face_encodings(rgb_small, boxes)

    names = []
    for enc in encodings:
        matches = face_recognition.compare_faces(known_encodings, enc, tolerance=0.5)
        name = "Unknown"
        if True in matches:
            idx = matches.index(True)
            name = known_names[idx]
        names.append(name)

    # Draw results
    for ((top, right, bottom, left), name) in zip(boxes, names):
        # scale back up since detection was on 1/4 size
        top, right, bottom, left = top*4, right*4, bottom*4, left*4
        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0,255,0), 2)

    frames += 1; now = time.time()
    if now - last >= 1:
        fps, frames, last = frames/(now-last), 0, now
    cv2.putText(frame, f"FPS: {fps:.1f}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Step 3 - Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()