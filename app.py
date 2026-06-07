import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import re
import time

# Download NLTK data silently
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── FAQ Data ─────────────────────────────────────────────────────────────────
FAQ_DATA = [
    {
        "question": "How do I register for courses?",
        "answer": "Log in to your student portal, navigate to 'Course Registration', and select your desired subjects before the registration deadline. Contact your department coordinator if seats are full."
    },
    {
        "question": "What should I do if I miss an exam?",
        "answer": "Contact your professor as soon as possible with a valid reason (medical certificate, emergency). Most colleges allow a supplementary exam or re-evaluation request within a specified window."
    },
    {
        "question": "How can I apply for a scholarship?",
        "answer": "Visit your college's scholarship portal or financial aid office. Common scholarships include merit-based, need-based, and government schemes like NSP (National Scholarship Portal) for Indian students."
    },
    {
        "question": "What is the attendance requirement to appear for exams?",
        "answer": "Most universities, including VTU, require a minimum of 75% attendance in each subject. Students with attendance below this threshold may be detained from appearing in exams."
    },
    {
        "question": "How do I get my hall ticket or admit card?",
        "answer": "Hall tickets are typically available on your university's exam portal (e.g., VTU's online portal) a few weeks before exams. Log in with your USN and download/print it."
    },
    {
        "question": "How do I apply for a bonafide certificate?",
        "answer": "Submit a written application to your college's administrative office. It's usually issued within 2–3 working days and certifies your enrollment status."
    },
    {
        "question": "What are the hostel rules?",
        "answer": "Hostel rules typically include curfew timings (usually 9–10 PM), no-guest policies after hours, cleanliness responsibilities, and prohibition of alcohol/smoking. Check your college's hostel handbook for specifics."
    },
    {
        "question": "How do I handle a backlog or failed subject?",
        "answer": "Register for the supplementary/backlog exam offered by your university. For VTU, you can appear in upcoming semester exams for the failed subject. Talk to your academic counselor to plan your schedule."
    },
    {
        "question": "How do I join a club or student organization?",
        "answer": "Check the student activities board or college website for active clubs. Most clubs recruit at the start of the academic year. You can also approach the club coordinator or faculty in-charge directly."
    },
    {
        "question": "How do I get a copy of my transcripts or marksheets?",
        "answer": "Apply through your college exam section with the required fee and application form. Universities like VTU also provide online transcript requests on their portal."
    },
    {
        "question": "What should I do if I'm struggling mentally or feeling stressed?",
        "answer": "Reach out to your college's student counseling cell or wellness center. Talking to a counselor, trusted friend, or faculty mentor can help. Many colleges offer free confidential counseling services."
    },
    {
        "question": "How do I prepare for placements and campus interviews?",
        "answer": "Start with your college's Training & Placement cell — they organize mock interviews, aptitude training, and company visits. Build your resume, practice DSA problems, and work on communication skills early."
    },
    {
        "question": "Can I change my branch or department?",
        "answer": "Branch transfers are allowed in some colleges at the end of the first year, based on academic performance and seat availability. Check your college's specific policy and apply during the transfer window."
    },
    {
        "question": "What is the process for submitting an assignment late?",
        "answer": "Talk to your professor before the deadline if possible. Many will accept late submissions with a valid reason, sometimes with a grade penalty. Don't wait — communicate early."
    },
    {
        "question": "How do I access the college library and e-resources?",
        "answer": "Get your library card from the library office using your ID. Most colleges also provide access to e-resources like IEEE Xplore, Springer, or NPTEL through the campus network or VPN."
    },
    {
        "question": "How do I apply for an internship?",
        "answer": "Check your college placement portal, LinkedIn, Internshala, or company career pages. Your T&P cell may also share internship opportunities. Build a strong resume and apply early."
    },
    {
        "question": "What is the grading system used?",
        "answer": "Most Indian universities use a CGPA system on a 10-point scale. VTU uses a credit-based grading system where each subject is evaluated via internal assessment and semester-end exams."
    },
    {
        "question": "How do I get a student ID card?",
        "answer": "ID cards are usually issued at the start of the academic year by the college office. If lost, you can apply for a duplicate card by paying a nominal fee at the administration office."
    },
]

# ── NLP Preprocessing ────────────────────────────────────────────────────────
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

questions = [faq["question"] for faq in FAQ_DATA]
processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_questions)

def get_best_answer(user_query, threshold=0.15):
    processed_query = preprocess(user_query)
    query_vec = vectorizer.transform([processed_query])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]
    if best_score < threshold:
        return None, best_score
    return FAQ_DATA[best_idx]["answer"], best_score

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="CampusBot", page_icon="🎓", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp { background: #f5f3ee; }

.header-wrap {
    background: #1a1a2e;
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
}

.header-wrap h1 {
    font-family: 'DM Serif Display', serif;
    color: #f5f3ee;
    font-size: 2rem !important;
    margin: 0 !important;
}

.header-wrap p {
    color: #8b8fa8;
    margin: 0.3rem 0 0 0;
    font-size: 0.9rem;
}

.chat-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    margin-bottom: 1.5rem;
    max-height: 480px;
    overflow-y: auto;
    padding: 0.5rem 0;
}

.msg-user {
    display: flex;
    justify-content: flex-end;
}

.msg-bot {
    display: flex;
    justify-content: flex-start;
    align-items: flex-start;
    gap: 0.6rem;
}

.bubble-user {
    background: #1a1a2e;
    color: #f5f3ee;
    padding: 0.75rem 1.1rem;
    border-radius: 18px 18px 4px 18px;
    max-width: 78%;
    font-size: 0.95rem;
    line-height: 1.5;
}

.bubble-bot {
    background: #ffffff;
    color: #1a1a2e;
    padding: 0.75rem 1.1rem;
    border-radius: 4px 18px 18px 18px;
    max-width: 78%;
    font-size: 0.95rem;
    line-height: 1.6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    border-left: 3px solid #f0a500;
}

.avatar {
    width: 32px;
    height: 32px;
    background: #f0a500;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
    line-height: 32px;
    text-align: center;
}

.suggestion-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 1rem;
}

.chip {
    background: #fff;
    border: 1px solid #ddd8cc;
    border-radius: 20px;
    padding: 0.35rem 0.9rem;
    font-size: 0.8rem;
    color: #1a1a2e;
    cursor: pointer;
    transition: all 0.2s;
}

.chip:hover { background: #1a1a2e; color: white; }

.stTextInput input {
    background: #fff !important;
    border: 2px solid #ddd8cc !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #1a1a2e !important;
    font-size: 0.95rem !important;
}

.stTextInput input:focus {
    border-color: #f0a500 !important;
    box-shadow: 0 0 0 2px rgba(240, 165, 0, 0.15) !important;
}

.stButton > button {
    background: #f0a500 !important;
    color: #1a1a2e !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.5rem !important;
}

.score-tag {
    font-size: 0.7rem;
    color: #aaa;
    margin-top: 0.4rem;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-wrap">
  <h1>🎓 CampusBot</h1>
  <p>Your college FAQ assistant — ask me anything about student life</p>
</div>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "bot", "text": "Hi! I'm CampusBot 👋 I can answer your questions about college life — attendance, exams, scholarships, placements, and more. What's on your mind?"}
    ]

# ── Suggestion chips ──────────────────────────────────────────────────────────
suggestions = ["Attendance requirement?", "How to apply for scholarship?", "Missed an exam", "How to prepare for placements?"]
st.markdown('<div class="suggestion-chips">' + ''.join([f'<span class="chip">{s}</span>' for s in suggestions]) + '</div>', unsafe_allow_html=True)

# ── Chat display ──────────────────────────────────────────────────────────────
chat_html = '<div class="chat-container">'
for msg in st.session_state.messages:
    if msg["role"] == "user":
        chat_html += f'<div class="msg-user"><div class="bubble-user">{msg["text"]}</div></div>'
    else:
        score_html = f'<div class="score-tag">Confidence: {msg.get("score","")}</div>' if msg.get("score") else ""
        chat_html += f'<div class="msg-bot"><div class="avatar">🎓</div><div><div class="bubble-bot">{msg["text"]}</div>{score_html}</div></div>'
chat_html += '</div>'
st.markdown(chat_html, unsafe_allow_html=True)

# ── Input ─────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_input("", placeholder="Ask a question about college life...", key="user_input", label_visibility="collapsed")
with col2:
    send = st.button("Send")

if send and user_input.strip():
    st.session_state.messages.append({"role": "user", "text": user_input.strip()})
    answer, score = get_best_answer(user_input.strip())
    if answer:
        st.session_state.messages.append({"role": "bot", "text": answer, "score": f"{score:.0%}"})
    else:
        st.session_state.messages.append({
            "role": "bot",
            "text": "Sorry, I couldn't find a match for that question. Try rephrasing, or contact your college's student services office for help!"
        })
    st.rerun()

# ── Clear button ──────────────────────────────────────────────────────────────
if st.button("🗑 Clear chat"):
    st.session_state.messages = [
        {"role": "bot", "text": "Chat cleared! Ask me anything about college life 🎓"}
    ]
    st.rerun()

st.markdown('<p style="color:#aaa;font-size:0.78rem;text-align:center;margin-top:1rem;">CodeAlpha AI Internship · Task 2 · Powered by TF-IDF + Cosine Similarity</p>', unsafe_allow_html=True)
