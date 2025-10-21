# register_lfw_bulk.py
import face_recognition
from sklearn.datasets import fetch_lfw_people
import mysql.connector
import numpy as np
import pickle
from tqdm import tqdm

# --- Database connection ---
db = mysql.connector.connect(
    host="localhost", user="root", password="unni1234", database="pixdyn"
)
cur = db.cursor()

# --- Fetch dataset ---
lfw = fetch_lfw_people(min_faces_per_person=5, resize=0.5, color=True)
print(f"Loaded LFW dataset with {len(lfw.images)} images and {len(lfw.target_names)} unique people.")

# --- Iterate through all faces ---
for i, img in enumerate(tqdm(lfw.images, desc="Processing LFW")):
    name = lfw.target_names[lfw.target[i]]
    rgb_img = np.uint8(img)  # Ensure uint8 for face_recognition

    # Encode face embedding (skip if no face found)
    encs = face_recognition.face_encodings(rgb_img)
    if not encs:
        continue
    enc = encs[0]

    # Insert or fetch employee ID
    cur.execute("SELECT employee_id FROM employees WHERE name=%s", (name,))
    res = cur.fetchone()
    if res:
        emp_id = res[0]
    else:
        cur.execute("INSERT INTO employees (name, department) VALUES (%s, %s)", (name, "LFW"))
        emp_id = cur.lastrowid

    # Store embedding
    blob = pickle.dumps(enc, protocol=pickle.HIGHEST_PROTOCOL)
    cur.execute(
        "INSERT INTO face_embeddings (employee_id, embedding) VALUES (%s, %s)",
        (emp_id, blob),
    )

db.commit()
db.close()
print("✅ LFW faces registered successfully!")
