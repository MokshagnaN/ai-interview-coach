# 🎤 AI Interview Coach

An AI-powered interview simulator that listens to your spoken answers, analyzes your performance, and gives you instant feedback — just like a real interview coach.

---

## 🚀 What It Does

- 🎯 Asks you HR, Behavioural, and Technical interview questions
- 📄 Personalizes questions based on your uploaded resume
- 🎙️ Records your spoken answers directly in the browser
- 📝 Transcribes your answer using OpenAI Whisper
- ⚠️ Detects filler words (um, uh, like, basically...)
- 📊 Scores your answer out of 10 with detailed feedback
- 🔄 Automatically generates follow-up questions based on your answer
- 📚 Tracks your session history with navigation arrows

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| Speech to Text | OpenAI Whisper |
| LLM (AI Brain) | LLaMA 3.3 70B via Groq API |
| PDF Parsing | PyPDF2 |
| Audio Recording | audio-recorder-streamlit |
| Audio Processing | ffmpeg |
| Backend | Python 3.13 |

---

## 📁 Project Structure

```
ai-interview-coach/
├── app.py               # Main Streamlit app
├── main.py              # Testing scratchpad
├── requirements.txt     # All dependencies
├── .env                 # API keys (never share this!)
├── .gitignore           # Ignores .env and venv
└── README.md            # You are here
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/ai-interview-coach.git
cd ai-interview-coach
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Install ffmpeg (required for Whisper)
```bash
brew install ffmpeg             # Mac
sudo apt install ffmpeg         # Linux
```

### 5. Set up your API key
Create a `.env` file in the root folder:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get your free API key at [console.groq.com](https://console.groq.com)

### 6. Run the app
```bash
streamlit run app.py
```

---

## 🎮 How to Use

1. **Upload your resume** (optional) — questions will be personalized to your experience
2. **Choose a category** — HR, Behavioural, or Technical
3. **Click record** and answer the question out loud
4. **Get instant feedback** — score, filler words, what to improve, and a sample better answer
5. **Answer the follow-up** — the AI asks a follow-up based on your specific answer
6. **Navigate** using ◀ ▶ arrows or the sidebar to review past questions

---

## ✨ Features

- ✅ Resume-based personalized questions
- ✅ Real speech-to-text transcription (not just typed answers)
- ✅ Filler word detection with counts
- ✅ Strict AI scoring based on answer quality
- ✅ Automatic follow-up questions
- ✅ Session history with answered/unanswered tracking
- ✅ Arrow navigation between questions
- ✅ New question generation on demand

---

## 🔮 Future Improvements

- [ ] Eye contact detection using MediaPipe + OpenCV
- [ ] Emotion/confidence detection from voice tone
- [ ] Mock coding interview mode
- [ ] Progress tracker across sessions
- [ ] Deploy online (Hugging Face Spaces / Render)

---

## 🙋 Author

**Mokshagna Pasupuleti**  
[GitHub](https://github.com/yourusername) • [LinkedIn](https://linkedin.com/in/yourprofile)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
