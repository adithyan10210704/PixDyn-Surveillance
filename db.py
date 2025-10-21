# db.py
import os, pickle, mysql.connector, numpy as np
from dotenv import load_dotenv
load_dotenv()

def get_db():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST","localhost"),
        user=os.getenv("MYSQL_USER","root"),
        password=os.getenv("MYSQL_PASSWORD","unni1234"),
        database=os.getenv("MYSQL_DB","pixdyn"),
        autocommit=True,
    )

def ensure_events_schema(cur, dbname):
    cur.execute("""
      SELECT COLUMN_NAME FROM information_schema.COLUMNS
      WHERE TABLE_SCHEMA=%s AND TABLE_NAME='events'. 
    """, (dbname,))
    cols = {r[0] for r in cur.fetchall()}
    alters = []
    if "camera_id"   not in cols: alters.append("ADD COLUMN camera_id VARCHAR(64) NOT NULL")
    if "employee_id" not in cols: alters.append("ADD COLUMN employee_id INT NULL")
    if "snapshot_uri" not in cols: alters.append("ADD COLUMN snapshot_uri VARCHAR(255) NOT NULL")
    if "match_score" not in cols: alters.append("ADD COLUMN match_score FLOAT NULL")
    if alters:
        cur.execute("ALTER TABLE events " + ", ".join(alters))

def insert_event(camera_id, snapshot_uri, employee_id, match_score):
    db = get_db(); cur = db.cursor()
    ensure_events_schema(cur, os.getenv("MYSQL_DB","pixdyn"))
    cur.execute("""INSERT INTO events (camera_id, employee_id, snapshot_uri, match_score)
                   VALUES (%s,%s,%s,%s)""",
                (camera_id, employee_id, snapshot_uri, match_score))
    cur.close(); db.close()

def load_all_embeddings():
    db = get_db(); cur = db.cursor()
    cur.execute("""SELECT fe.embedding, e.employee_id, e.name
                   FROM face_embeddings fe
                   JOIN employees e ON e.employee_id = fe.employee_id""")
    rows = cur.fetchall()
    cur.close(); db.close()
    vecs, meta = [], []
    for blob, emp_id, name in rows:
        try:
            vecs.append(pickle.loads(blob))
            meta.append((emp_id, name))
        except Exception:
            continue
    return vecs, meta
