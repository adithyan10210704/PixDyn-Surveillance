import os, streamlit as st
from db import get_db

st.set_page_config(page_title="Events", layout="wide")
st.title("📊 Events")

db = get_db(); cur = db.cursor()
cur.execute("""SELECT ev.event_id, ev.timestamp, ev.camera_id, ev.snapshot_uri,
                      ev.match_score, e.name
               FROM events ev
               LEFT JOIN employees e ON e.employee_id = ev.employee_id
               ORDER BY ev.event_id DESC LIMIT 200""")
rows = cur.fetchall(); cur.close(); db.close()

unk = [r for r in rows if r[5] is None]
rec = [r for r in rows if r[5] is not None]
t1, t2 = st.tabs([f"Unknown ({len(unk)})", f"Recognized ({len(rec)})"])

with t1:
    for (eid, ts, cam, snap, score, _) in unk:
        c1, c2 = st.columns([1,3])
        with c1:
            st.image(snap, caption=f"#{eid}", use_container_width=True) if os.path.exists(snap) else st.info("(missing)")
        with c2:
            st.write(f"**Event:** {eid} • **Time:** {ts} • **Camera:** {cam}")
            name = st.text_input(f"Name for event {eid}", key=f"name_{eid}")
            if st.button(f"Promote #{eid}", key=f"btn_{eid}") and name:
                import subprocess, sys
                out = subprocess.run([sys.executable, "promote_unknown.py", str(eid), name], capture_output=True, text=True)
                st.success(out.stdout or "Promoted.") if out.returncode==0 else st.error(out.stderr or "Failed.")

with t2:
    for (eid, ts, cam, snap, score, name) in rec:
        c1, c2 = st.columns([1,3])
        with c1:
            st.image(snap, caption=f"{name}", use_container_width=True) if os.path.exists(snap) else st.info("(missing)")
        with c2:
            st.write(f"**{name}** • **Event:** {eid} • **Time:** {ts} • **Score:** {score:.3f}" if score else f"**{name}** • **Event:** {eid}")
            st.code(snap)
