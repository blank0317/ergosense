import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import sqlite3
from PIL import Image
from io import BytesIO
import base64
from datetime import datetime
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    MEDIAPIPE_ERROR = str(e)

if MEDIAPIPE_AVAILABLE:
    st.success(f"MediaPipe loaded: {mp.__version__}")
else:
    st.error(f"MediaPipe import failed: {MEDIAPIPE_ERROR}")
ROOT = Path(__file__).parent
DB = ROOT / "ergosense_history.db"

st.set_page_config(page_title="ErgoSense", page_icon="🧍", layout="wide")

def init_db():
    with sqlite3.connect(DB) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, filename TEXT,
            rula INTEGER, reba INTEGER, notes TEXT)""")

def save_report(filename, rula, reba, notes):
    with sqlite3.connect(DB) as con:
        con.execute("INSERT INTO assessments(created_at,filename,rula,reba,notes) VALUES(?,?,?,?,?)",
                    (datetime.now().strftime("%Y-%m-%d %H:%M"), filename, rula, reba, notes))
def clear_history():
    with sqlite3.connect(DB) as con:
        con.execute("DELETE FROM assessments")
def history():
    with sqlite3.connect(DB) as con:
        return pd.read_sql_query("SELECT created_at AS Date, filename AS Image, rula AS RULA, reba AS REBA, notes AS Notes FROM assessments ORDER BY id DESC", con)

def angle(a, b, c):
    a, b, c = map(lambda p: np.array(p, dtype=float), (a,b,c))
    v1, v2 = a-b, c-b
    den = np.linalg.norm(v1)*np.linalg.norm(v2)
    if den == 0: return None
    return float(np.degrees(np.arccos(np.clip(np.dot(v1,v2)/den,-1,1))))



def screening_estimates(points):
    keys = ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]

    if not points:
        return None, "No body landmarks detected."

    for key in keys:
        if key not in points:
            return None, f"Missing landmark: {key}"

        if points[key][1] < 0.35:
            return None, f"{key.capitalize()} landmark is not visible enough."

    p = {k: points[k][0] for k in keys}

    elbow = angle(p["shoulder"], p["elbow"], p["wrist"])
    trunk = angle(p["shoulder"], p["hip"], p["knee"])
    knee = angle(p["hip"], p["knee"], p["ankle"])

    if None in (elbow, trunk, knee):
        return None, "Could not calculate posture angles."

    trunk_bend = abs(180 - trunk)
    elbow_dev = abs(180 - elbow)
    knee_bend = abs(180 - knee)

    # Preliminary screening estimates
    rula_estimate = (
        2 if elbow_dev > 45 else 1
    ) + (
        2 if trunk_bend > 20 else 1
    )

    reba_estimate = (
        2 if trunk_bend > 20 else 1
    ) + (
        2 if knee_bend > 30 else 1
    )

    return {
        "elbow_angle": round(elbow, 2),
        "trunk_angle": round(trunk, 2),
        "knee_angle": round(knee, 2),
        "RULA_screening_estimate": rula_estimate,
        "REBA_screening_estimate": reba_estimate
    }, None


def detect_pose(rgb):
    try:
        import mediapipe as mp
    except Exception as e:
        return rgb, None, f"MediaPipe import failed: {e}"

    try:
        pose = mp.solutions.pose

        with pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=0.4,
            enable_segmentation=False
        ) as detector:
            result = detector.process(rgb)

        if not result.pose_landmarks:
            return rgb, None, (
                "No pose detected. Try a clear, well-lit, "
                "full-body side-view image."
            )

        annotated = rgb.copy()

        mp.solutions.drawing_utils.draw_landmarks(
            annotated,
            result.pose_landmarks,
            pose.POSE_CONNECTIONS
        )

        lm = result.pose_landmarks.landmark
        names = pose.PoseLandmark

        h, w = rgb.shape[:2]

        # Check both sides of the body
        body_parts = [
            "shoulder",
            "elbow",
            "wrist",
            "hip",
            "knee",
            "ankle"
        ]

        left_ids = [
            names.LEFT_SHOULDER,
            names.LEFT_ELBOW,
            names.LEFT_WRIST,
            names.LEFT_HIP,
            names.LEFT_KNEE,
            names.LEFT_ANKLE
        ]

        right_ids = [
            names.RIGHT_SHOULDER,
            names.RIGHT_ELBOW,
            names.RIGHT_WRIST,
            names.RIGHT_HIP,
            names.RIGHT_KNEE,
            names.RIGHT_ANKLE
        ]

        # Calculate average visibility for each side
        left_visibility = [
            lm[i.value].visibility for i in left_ids
        ]

        right_visibility = [
            lm[i.value].visibility for i in right_ids
        ]

        left_score = sum(left_visibility) / len(left_visibility)
        right_score = sum(right_visibility) / len(right_visibility)

        # Select the side with better visibility
        if left_score >= right_score:
            selected_ids = left_ids
            selected_side = "left"
            selected_visibility = left_visibility
        else:
            selected_ids = right_ids
            selected_side = "right"
            selected_visibility = right_visibility

        points = {}
        missing = []

        # Extract coordinates and check visibility
        for key, landmark_id, visibility in zip(
            body_parts,
            selected_ids,
            selected_visibility
        ):

            p = lm[landmark_id.value]

            points[key] = (
                (p.x * w, p.y * h),
                visibility
            )

            if visibility < 0.35:
                missing.append(key)

        # Do not calculate scores from unreliable landmarks
        if missing:
            return annotated, None, (
                f"Some landmarks on the {selected_side} side "
                f"were not visible enough: {', '.join(missing)}. "
                "Try a clearer side-view image."
            )

        return annotated, points, None

    except Exception as e:
        return rgb, None, f"Pose detection failed: {e}"

        return None
    p = {k: points[k][0] for k in keys}
    elbow = angle(p["shoulder"],p["elbow"],p["wrist"])
    trunk = angle(p["shoulder"],p["hip"],p["knee"])
    knee = angle(p["hip"],p["knee"],p["ankle"])
    if None in (elbow,trunk,knee): return None
    trunk_bend = abs(180-trunk)
    elbow_dev = abs(180-elbow)
    knee_bend = abs(180-knee)
    # Illustrative screening heuristics only; not official RULA/REBA scoring tables.
    rula = int(np.clip(2 + (trunk_bend>20) + (trunk_bend>45) + (elbow_dev>35) + (elbow_dev>70), 1, 7))
    reba = int(np.clip(2 + (trunk_bend>20) + (trunk_bend>45) + (knee_bend>30) + (knee_bend>60), 1, 12))
    return rula, reba, {"Approx. trunk bend": round(trunk_bend,1),
                        "Elbow angle deviation": round(elbow_dev,1),
                        "Approx. knee bend": round(knee_bend,1)}

def rula_label(s):
    return "Low" if s<=2 else "Moderate — investigate" if s<=4 else "High — changes soon" if s<=6 else "Very high — change immediately"

def reba_label(s):
    return "Negligible" if s==1 else "Low" if s<=3 else "Medium" if s<=7 else "High" if s<=10 else "Very high"

init_db()
st.markdown("""
<style>
.stApp{background:#F2F7F8}
.hero{background:linear-gradient(120deg,#142B3A,#20556A);color:white;padding:28px;border-radius:20px}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧍 ErgoSense")
    st.caption("Posture • Ergonomics • Wellbeing")
    page = st.radio("Navigation", ["Dashboard","Assess posture","History","Ergonomic tips","About"])

if page == "Dashboard":
    st.markdown('<div class="hero"><h1>Work better. Move healthier.</h1><p>Your ergonomic posture companion.</p></div>', unsafe_allow_html=True)
    a,b,c = st.columns(3)
    a.metric("Assessment methods","RULA")
    b.metric("Whole-body method","REBA")
    c.metric("Saved reports",len(history()))
    st.subheader("Start an assessment")
    st.write("Upload a clear photo showing the person's posture. A full-body side or front view is helpful.")
    st.info("This prototype offers pose visualization and simplified screening estimates, not a certified workplace assessment.")
    st.write("Choose **Assess posture** from the sidebar to begin.")

elif page == "Assess posture":
    st.header("Assess your posture")

    upload = st.file_uploader(
        "Upload a full-body posture image",
        type=["jpg", "jpeg", "png"]
    )

    notes = st.text_area("Additional notes (optional)")

    if upload:
        image = np.array(Image.open(upload).convert("RGB"))

        # Convert image to PNG bytes
        image_buffer = BytesIO()
        Image.fromarray(image).save(image_buffer, format="PNG")
        image_bytes = image_buffer.getvalue()

        # Encode image for display
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        # Detect posture
        annotated, points, error = detect_pose(image)

        left, right = st.columns([1.15, 1])

        with left:
            st.markdown("**Original uploaded posture image**")

            st.markdown(
                f"""
                <div style="width:100%; text-align:center;">
                    <img
                        src="data:image/png;base64,{image_base64}"
                        style="max-width:100%; height:auto; border-radius:10px;"
                    >
                </div>
                """,
                unsafe_allow_html=True
            )

        with right:
            st.subheader("Screening results")

            if error:
                st.warning(error)

            else:
                scores, score_error = screening_estimates(points)

                if score_error:
                    st.warning(score_error)

                else:
                    rula = scores["RULA_screening_estimate"]
                    reba = scores["REBA_screening_estimate"]

                    angles = {
                        "Elbow": scores["elbow_angle"],
                        "Trunk": scores["trunk_angle"],
                        "Knee": scores["knee_angle"]
                    }

                    st.metric(
                        "RULA screening estimate",
                        f"{rula}/7",
                        rula_label(rula)
                    )

                    st.metric(
                        "REBA screening estimate",
                        f"{reba}/12",
                        reba_label(reba)
                    )

                    st.markdown("**Estimated angle indicators**")

                    st.dataframe(
                        pd.DataFrame([angles]),
                        hide_index=True,
                        use_container_width=True
                    )

                    st.markdown("**Suggestions**")
                    st.write("- Keep shoulders relaxed and elbows near your body.")
                    st.write("- Adjust work height to avoid sustained bending or reaching.")
                    st.write("- Review load, repetition, duration and comfort as part of the assessment.")

                    st.warning(
                        "These scores use simplified heuristics, not official "
                        "RULA/REBA scoring tables. They are not a medical or "
                        "regulatory determination."
                    )

                    if st.button("Save screening report", type="primary"):
                        save_report(upload.name, rula, reba, notes)
                        st.success("Report saved in this app's local database.")
elif page == "History":
    st.header("Assessment History")

    confirm_delete = st.checkbox(
        "I want to delete all saved screenings"
    )

    if st.button("Clear Saved Screenings", type="secondary"):
        if confirm_delete:
            clear_history()
            st.success("All saved screenings have been deleted.")
            st.rerun()
        else:
            st.warning("Please confirm before deleting.")

    records = history()

    if records.empty:
        st.info("No saved screenings found.")
    else:
        st.dataframe(
            records,
            hide_index=True,
            use_container_width=True
            st.download_button("Download CSV",df.to_csv(index=False),"ergosense_history.csv","text/csv")
        )
           
    elif page == "Ergonomic tips":
        st.title("Ergonomic tips")
        tips = [
            ("Screen at eye level","Place the top of the display near eye height."),
            ("Support your feet","Keep feet supported on the floor or a footrest."),
            ("Relax your shoulders","Keep elbows near your sides and avoid long reaches."),
            ("Move regularly","Change position and take short movement breaks."),
            ("Fit the workstation to you","Adjust chair, desk, tools and monitor to suit the task.")
        ]
        for title,body in tips:
            with st.container(border=True):
                st.subheader(title)
                st.write(body)
    else:
        st.title("About ErgoSense")
        st.write("A Python prototype for visualizing body pose and supporting ergonomic posture screening.")
        st.write("Technology: Streamlit, OpenCV, MediaPipe, NumPy, pandas and SQLite.")
        st.warning("Image-derived angles cannot capture every factor needed for official RULA/REBA scoring. A trained assessor must verify ergonomic decisions.")
