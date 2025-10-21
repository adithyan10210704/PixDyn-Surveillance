import streamlit as st
import face_recognition, numpy as np, cv2, os, mysql.connector, pickle
from datetime import datetime

# DB connection
def get_db():
    return mysql.connector.connect(
        host="localhost", user="root", password="unni1234", database="pixdyn"
    )

st.title("Employee Registration")

name = st.text_input("Employee Name")
dept = st.text_input("Department")
photo = st.file_uploader("Upload Employee Photo", type=["jpg","png","jpeg"])

if st.button("Register"):
    if name and photo:
        # Convert uploaded file to an OpenCV image
        file_bytes = np.asarray(bytearray(photo.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)  # BGR image
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect faces
        faces = face_recognition.face_locations(rgb_img)
        st.write(f"Detected {len(faces)} face(s)")

        enc = face_recognition.face_encodings(rgb_img, faces)
        if enc:
            enc = enc[0]

            # Insert into DB
            db = get_db()
            cursor = db.cursor()

            cursor.execute("INSERT INTO employees (name, department) VALUES (%s, %s)", (name, dept))
            emp_id = cursor.lastrowid

            # Store embedding (serialize with pickle)
            blob = pickle.dumps(enc, protocol=pickle.HIGHEST_PROTOCOL)
            cursor.execute("INSERT INTO face_embeddings (employee_id, embedding) VALUES (%s, %s)", (emp_id, blob))

            db.commit()
            db.close()
            st.success(f"✅ {name} registered successfully!")
        else:
            st.error("No face detected in photo!")
    else:
        st.warning("Please fill all fields and upload a photo.")