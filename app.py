import streamlit as st
from audio_recorder_streamlit import audio_recorder
import whisper
import tempfile
import os
from groq import Groq
from dotenv import load_dotenv
import re
import PyPDF2

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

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

def get_feedback(question, answer):
    # Check for empty or very short answer
    clean_answer = answer.strip()

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": """You are an expert interview coach.

STRICT SCORING RULES — follow these exactly:
- If the answer is blank, empty, or just silence/noise: SCORE: 0
- If the answer is less than 2 sentences or totally irrelevant: SCORE: 2 maximum
- If the answer is decent but missing depth: SCORE: 4 to 6
- If the answer is good with specific examples: SCORE: 7 to 8
- If the answer is excellent, structured and detailed: SCORE: 9 to 10
- NEVER give a high score just because there are no filler words
- Score ONLY based on quality, depth, relevance and structure of the answer

Respond in this EXACT format:

SCORE: [number out of 10]

GOOD:
- [point 1]
- [point 2]

IMPROVE:
- [point 1]
- [point 2]

BETTER ANSWER:
[sample better answer]"""},
            {"role": "user", "content": f"Question: {question}\nAnswer: '{clean_answer}'"}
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
    "category": "HR"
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

    st.markdown("### 📋 Feedback:")
    feedback = st.session_state.feedbacks[idx]

    score_match = re.search(r'SCORE:\s*(\d+)', feedback)
    if score_match:
        score = int(score_match.group(1))
        col1, col2 = st.columns([1, 4])
        with col1:
            st.markdown(f"## {score}/10")
        with col2:
            st.progress(score / 10)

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
    audio_bytes = audio_recorder(pause_threshold=3.0)

    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")

        with st.spinner("Transcribing..."):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(audio_bytes)
                temp_path = f.name
            whisper_model = whisper.load_model("base")
            result = whisper_model.transcribe(temp_path)
            user_answer = result["text"]
            os.unlink(temp_path)

        # Block empty answers
        if not user_answer.strip():
            st.error("❌ No answer detected! Please record yourself speaking.")
            st.stop()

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

        with st.spinner("Analyzing..."):
            feedback = get_feedback(current_question, user_answer)

        # Save
        st.session_state.answers[idx] = user_answer
        st.session_state.feedbacks[idx] = feedback

        # Score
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