"""
Streamlit web UI for the facial attendance system.

Run locally with:
    pip install streamlit opencv-contrib-python pandas numpy plotly
    streamlit run app_streamlit.py

Notes:
- Streamlit apps re-run top-to-bottom on every interaction, so long-running
  camera loops don't fit its model directly. This app uses st.camera_input
  (a snapshot widget) for a clean, reliable "one photo -> recognize" flow,
  which works in-browser with zero extra setup (no ffmpeg/webrtc needed).
- For a true continuous live-video feed, see gui_tkinter.py instead -- it's
  built for exactly that.
"""

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import attendance_core as ac

st.set_page_config(page_title="Face Attendance", page_icon="🎯", layout="wide")

# ---------- light custom styling ----------
st.markdown("""
<style>
    .stApp { background-color: #0f1116; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; }
    .block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

st.title("🎯 Face Attendance System")

tab_dashboard, tab_add, tab_scan, tab_train = st.tabs(
    ["📊 Dashboard", "➕ Add Person", "📷 Take Attendance", "🧠 Train Model"]
)

# ---------------- DASHBOARD ----------------
with tab_dashboard:
    df = ac.load_all_attendance()

    if df.empty:
        st.info("No attendance records yet. Take attendance to see data here.")
    else:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total check-ins", len(df))
        col2.metric("People enrolled", len(ac.list_known_people()))
        col3.metric("Days recorded", df["Date"].nunique())

        st.subheader("Attendance over time")
        daily = df.groupby(df["Date"].dt.date).size().reset_index(name="Check-ins")
        fig = px.bar(daily, x="Date", y="Check-ins")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Per-person attendance count")
        per_person = df.groupby("Name").size().reset_index(name="Days present").sort_values(
            "Days present", ascending=False
        )
        fig2 = px.bar(per_person, x="Name", y="Days present")
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Raw log")
        st.dataframe(df.sort_values("Date", ascending=False), use_container_width=True)

# ---------------- ADD PERSON ----------------
with tab_add:
    st.write("Capture a few reference photos for a new person. Take **5-8 snapshots** "
             "from slightly different angles for a better-trained model.")
    name = st.text_input("Person's name")
    photo = st.camera_input("Take a photo", key="add_person_cam")

    if "captured_count" not in st.session_state:
        st.session_state.captured_count = 0

    if photo is not None and name.strip():
        file_bytes = np.frombuffer(photo.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        boxes = ac.detect_faces(frame)

        if not boxes:
            st.warning("No face detected in that photo — try again with better lighting.")
        else:
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            import os
            user_dir = os.path.join(ac.DATASET_DIR, name.strip())
            os.makedirs(user_dir, exist_ok=True)
            existing = len([f for f in os.listdir(user_dir) if f.lower().endswith((".jpg", ".png"))])

            for i, box in enumerate(boxes):
                face = ac.normalize_face(gray_full, box)
                if face is not None:
                    cv2.imwrite(os.path.join(user_dir, f"{name.strip()}_{existing + i + 1}.jpg"), face)

            st.session_state.captured_count += len(boxes)
            st.success(f"Saved. Total photos for {name}: {existing + len(boxes)}")

    if name.strip():
        import os
        user_dir = os.path.join(ac.DATASET_DIR, name.strip())
        n = len([f for f in os.listdir(user_dir) if f.lower().endswith((".jpg", ".png"))]) if os.path.isdir(user_dir) else 0
        st.progress(min(n / ac.IMAGES_PER_PERSON, 1.0), text=f"{n} / {ac.IMAGES_PER_PERSON} recommended photos")

# ---------------- TAKE ATTENDANCE ----------------
with tab_scan:
    st.write("Take a photo and the system will recognize the face(s) and mark attendance.")
    scan_photo = st.camera_input("Scan face", key="scan_cam")

    if scan_photo is not None:
        try:
            recognizer = ac.Recognizer()
        except FileNotFoundError as e:
            st.error(str(e))
        else:
            file_bytes = np.frombuffer(scan_photo.getvalue(), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            annotated, results = recognizer.predict_frame(frame, mark=True)

            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

            if not results:
                st.warning("No face detected.")
            for name, conf, box, just_marked in results:
                if name == "Unknown":
                    st.error(f"Unrecognized face (confidence {conf:.0f}).")
                elif just_marked:
                    st.success(f"✅ Attendance marked for **{name}**.")
                else:
                    st.info(f"{name} already marked present today.")

# ---------------- TRAIN MODEL ----------------
with tab_train:
    st.write("Retrain the recognition model on everyone currently in the dataset.")
    people = ac.list_known_people()
    st.write(f"Currently enrolled ({len(people)}): " + ", ".join(people) if people else "No one enrolled yet.")

    if st.button("Train model", type="primary", disabled=(len(people) == 0)):
        with st.spinner("Training..."):
            try:
                n_people, n_faces = ac.train_model()
                st.success(f"Trained on {n_people} people, {n_faces} images. Model saved.")
            except ValueError as e:
                st.error(str(e))
