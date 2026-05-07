import streamlit as st
from audio_recorder_streamlit import audio_recorder
import whisper
import tempfile
import os
from groq import Groq
from dotenv import load_dotenv
import re
import PyPDF2
import cv2
import mediapipe as mp
import numpy as np
import threading
import time

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ─── MediaPipe setup ─────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# ─── Eye contact detection ───────────────────────────────────────
# Left eye: 33, 133 (corners), 159, 145 (top/bottom)
# Right eye: 362, 263 (corners), 386, 374 (top/bottom)
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]

def get_eye_contact_score(landmarks, w, h):
    """Returns True if person is looking at screen"""
    try:
        # Get iris positions
        left_iris_x = np.mean([landmarks[i].x for i in LEFT_IRIS])
        right_iris_x = np.mean([landmarks[i].x for i in RIGHT_IRIS])
        left_iris_y = np.mean([landmarks[i].y for i in LEFT_IRIS])
        right_iris_y = np.mean([landmarks[i].y for i in RIGHT_IRIS])

        # Get eye corner positions
        left_eye_left = landmarks[LEFT_EYE[0]].x
        left_eye_right = landmarks[LEFT_EYE[1]].x
        right_eye_left = landmarks[RIGHT_EYE[0]].x
        right_eye_right = landmarks[RIGHT_EYE[1]].x

        # Calculate iris position ratio within eye (0=left, 1=right)
        left_ratio = (left_iris_x - left_eye_left) / (left_eye_right - left_eye_left + 1e-6)
        right_ratio = (right_iris_x - right_eye_left) / (right_eye_right - right_eye_left + 1e-6)

        avg_ratio = (left_ratio + right_ratio) / 2
        avg_y = (left_iris_y + right_iris_y) / 2

        # Looking at screen if iris is roughly centered
        looking = 0.35 < avg_ratio < 0.65 and 0.3 < avg_y < 0.7
        return looking
    except:
        return False

def analyze_webcam(duration=10):
    """Captures webcam for given duration, returns face + eye contact stats"""
    cap = cv2.VideoCapture(0)
    face_detected_frames = 0
    eye_contact_frames = 0
    total_frames = 0
    start_time = time.time()

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                break

            total_frames += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face_detected_frames += 1
                landmarks = results.multi_face_landmarks[0].landmark
                h, w = frame.shape[:2]
                if get_eye_contact_score(landmarks, w, h):
                    eye_contact_frames += 1

    cap.release()

    face_score = (face_detected_frames / total_frames * 100) if total_frames > 0 else 0
    eye_score = (eye_contact_frames / face_detected_frames * 100) if face_detected_frames > 0 else 0

    return round(face_score), round(eye_score)

# ─── Helper functions ────────────────────────────────────────────
def detect_filler_words(text):
    fillers = ["um", "uh", "like", "you know", "basically", "literally", "actually", "so", "right"]
    text_lower = text.lower()
    found = {}
    for filler in fillers:
        count = len(re.findall(r'\b' + filler + r'\b', text_lower))
        if count > 0:
            found[filler] = count
    return found

def extract_resume_text(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def generate_question(category, resume_text=None, question_history=[]):
    if resume_text:
        prompt = f"""You are an expert interviewer. Based on this resume:
{resume_text}
Generate ONE {category} interview question specific to this person's experience.
Only return the question, nothing else."""
    else:
        prompt = f"""You are an expert interviewer.
Generate ONE {category} interview question.
Only return the question, nothing else."""

    messages = [{"role": "system", "content": prompt}]
    if question_history:
        messages.append({"role": "user", "content": f"Previous questions: {question_history}. Ask something different."})
    else:
        messages.append({"role": "user", "content": "Ask me a question."})

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )
    return response.choices[0].message.content.strip()

def generate_followup(question, answer):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": f"""You are an expert interviewer.
Ask ONE smart follow up question based on this answer.
Only return the question, nothing else.
Original question: {question}
Candidate's answer: {answer}"""}]
    )
    return response.choices[0].message.content.strip()

def get_feedback(question, answer, face_score=None, eye_score=None):
    eye_context = ""
    if face_score is not None:
        eye_context = f"\nNote: Candidate's face was visible {face_score}% of the time. Eye contact score: {eye_score}%."

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"""You are an expert interview coach.
Analyze the answer and respond in this EXACT format:

SCORE: [number out of 10]

GOOD:
- [point 1]
- [point 2]

IMPROVE:
- [point 1]
- [point 2]

BETTER ANSWER:
[sample better answer]{eye_context}"""},
            {"role": "user", "content": f"Question: {question}\nAnswer: {answer}"}
        ]
    )
    return response.choices[0].message.content

# ─── Session state ───────────────────────────────────────────────
for key, val in {
    "questions": [],
    "answers": {},
    "feedbacks": {},
    "current_index": 0,
    "resume_text": None,
    "eye_scores": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ─── Page config ─────────────────────────────────────────────────
st.set_page_config(page_title="AI Interview Coach", page_icon="🎤", layout="wide")

# ─── Sidebar ─────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎤 AI Interview Coach")
    st.markdown("---")

    uploaded_file = st.file_uploader("📄 Upload Resume (optional)", type="pdf")
    if uploaded_file:
        st.session_state.resume_text = extract_resume_text(uploaded_file)
        st.success("✅ Resume uploaded!")

    category = st.selectbox("🎯 Category", ["HR", "Behavioural", "Technical"])

    # Webcam toggle
    st.markdown("---")
    enable_webcam = st.toggle("👁️ Enable Eye Contact Detection", value=True)
    if enable_webcam:
        st.info("📷 Webcam will analyze your eye contact while you record your answer.")

    st.markdown("---")

    if st.button("➕ New Question", use_container_width=True):
        with st.spinner("Generating question..."):
            q = generate_question(
                category,
                st.session_state.resume_text,
                st.session_state.questions
            )
        st.session_state.questions.append(q)
        st.session_state.current_index = len(st.session_state.questions) - 1
        st.rerun()

    st.markdown("---")

    if st.session_state.questions:
        st.markdown("### 📚 Questions")
        for i, q in enumerate(st.session_state.questions):
            answered = i in st.session_state.answers
            label = f"{'✅' if answered else '⬜'} Q{i+1}"
            if st.button(label, key=f"q_{i}", use_container_width=True):
                st.session_state.current_index = i
                st.rerun()

# ─── Generate first question ─────────────────────────────────────
if not st.session_state.questions:
    with st.spinner("Generating your first question..."):
        q = generate_question(category, st.session_state.resume_text)
    st.session_state.questions.append(q)
    st.session_state.current_index = 0

idx = st.session_state.current_index
current_question = st.session_state.questions[idx]

# ─── Navigation arrows ───────────────────────────────────────────
col_prev, col_info, col_next = st.columns([1, 6, 1])

with col_prev:
    if st.button("◀", disabled=idx == 0):
        st.session_state.current_index -= 1
        st.rerun()

with col_info:
    st.markdown(f"<h4 style='text-align:center'>Question {idx+1} of {len(st.session_state.questions)}</h4>", unsafe_allow_html=True)

with col_next:
    if st.button("▶", disabled=idx == len(st.session_state.questions) - 1):
        st.session_state.current_index += 1
        st.rerun()

# ─── Question display ─────────────────────────────────────────────
st.info(f"📝 {current_question}")

# ─── Already answered ─────────────────────────────────────────────
if idx in st.session_state.answers:
    st.markdown("### 🗣️ Your Answer:")
    st.write(st.session_state.answers[idx])

    feedback = st.session_state.feedbacks[idx]

    # Show eye contact scores if available
    if idx in st.session_state.eye_scores:
        face_score, eye_score = st.session_state.eye_scores[idx]
        st.markdown("### 👁️ Eye Contact Analysis:")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Face Visible", f"{face_score}%")
            st.progress(face_score / 100)
        with col2:
            st.metric("Eye Contact", f"{eye_score}%")
            st.progress(eye_score / 100)

        if eye_score >= 70:
            st.success("✅ Great eye contact!")
        elif eye_score >= 40:
            st.warning("⚠️ Try to maintain more eye contact.")
        else:
            st.error("❌ Poor eye contact. Look at the screen more!")

    score_match = re.search(r'SCORE:\s*(\d+)', feedback)
    if score_match:
        score = int(score_match.group(1))
        col1, col2 = st.columns([1, 4])
        with col1:
            st.markdown(f"## {score}/10")
        with col2:
            st.progress(score / 10)

    st.markdown("### 📋 Feedback:")
    st.write(feedback)

    # Auto generate follow up
    followup_key = f"followup_{idx}"
    if followup_key not in st.session_state:
        with st.spinner("Generating follow up question..."):
            followup = generate_followup(current_question, st.session_state.answers[idx])
        st.session_state[followup_key] = followup
        st.rerun()
    else:
        st.markdown("### 🔄 Follow Up Question:")
        st.warning(st.session_state[followup_key])

        if st.session_state[followup_key] not in st.session_state.questions:
            if st.button("➡️ Answer Follow Up"):
                st.session_state.questions.append(st.session_state[followup_key])
                st.session_state.current_index = len(st.session_state.questions) - 1
                st.rerun()
        else:
            followup_idx = st.session_state.questions.index(st.session_state[followup_key])
            if st.button(f"➡️ Go to Follow Up (Q{followup_idx + 1})"):
                st.session_state.current_index = followup_idx
                st.rerun()

# ─── Record new answer ────────────────────────────────────────────
else:
    st.markdown("🎙️ Record your answer:")

    if enable_webcam:
        st.info("👁️ Click record — your webcam will automatically analyze eye contact in the background!")

    audio_bytes = audio_recorder(pause_threshold=3.0)

    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")

        # Run webcam analysis in background while transcribing
        face_score, eye_score = None, None
        if enable_webcam:
            with st.spinner("Analyzing eye contact..."):
                face_score, eye_score = analyze_webcam(duration=5)
            st.session_state.eye_scores[idx] = (face_score, eye_score)

            st.markdown("### 👁️ Eye Contact Analysis:")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Face Visible", f"{face_score}%")
                st.progress(face_score / 100)
            with col2:
                st.metric("Eye Contact", f"{eye_score}%")
                st.progress(eye_score / 100)

            if eye_score >= 70:
                st.success("✅ Great eye contact!")
            elif eye_score >= 40:
                st.warning("⚠️ Try to maintain more eye contact.")
            else:
                st.error("❌ Poor eye contact. Look at the screen more!")

        with st.spinner("Transcribing..."):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                temp_path = f.name
            whisper_model = whisper.load_model("base")
            result = whisper_model.transcribe(temp_path)
            user_answer = result["text"]
            os.unlink(temp_path)

        st.markdown("### 🗣️ Your Answer:")
        st.write(user_answer)

        # Filler words
        fillers = detect_filler_words(user_answer)
        if fillers:
            st.markdown("### ⚠️ Filler Words:")
            cols = st.columns(len(fillers))
            for i, (word, count) in enumerate(fillers.items()):
                cols[i].metric(label=f'"{word}"', value=f"{count}x")
        else:
            st.success("✅ No filler words!")

        with st.spinner("Analyzing your answer..."):
            feedback = get_feedback(current_question, user_answer, face_score, eye_score)

        st.session_state.answers[idx] = user_answer
        st.session_state.feedbacks[idx] = feedback

        score_match = re.search(r'SCORE:\s*(\d+)', feedback)
        if score_match:
            score = int(score_match.group(1))
            col1, col2 = st.columns([1, 4])
            with col1:
                st.markdown(f"## {score}/10")
            with col2:
                st.progress(score / 10)

        st.markdown("### 📋 Feedback:")
        st.write(feedback)

        st.rerun()