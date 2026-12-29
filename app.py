"""
AI Notes Summarizer — Clean & Simple Streamlit App
==================================================
Run with:
  streamlit run app.py
  (or click Run directly in VS Code)

Sections inside this file:
  1. Database & Auth       (Part 3: SQLite + salted PBKDF2 password hashing)
  2. File Reading & Clean  (Part 4: PDF, DOCX, TXT extraction + edge-case checks)
  3. AI Summarizer         (Part 5: Chunking + TF-IDF + Cosine Similarity + Key Terms)
  4. Export Helpers        (Part 6: TXT, DOCX, PDF downloads)
  5. Clean UI Styling      (Part 2: Warm Ivory & Deep Emerald theme)
  6. App Screens           (Login, Sidebar, 3-Step Summarizer, Private History, Guide)
"""

import hashlib
import hmac
import html
import io
import json
import re
import secrets
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st
from streamlit import runtime

# Auto-launch Streamlit if run directly via "python3 app.py"
if __name__ == "__main__" and not runtime.exists():
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

import numpy as np
from docx import Document as DocxDocument
from fpdf import FPDF
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Basic Settings
# ---------------------------------------------------------------------------
DB_PATH = "ai_notes.db"
SAMPLES_DIR = Path("data/samples")
SUPPORTED_EXTS = {".txt", ".pdf", ".docx"}
MAX_UPLOAD_MB = 15

LIMITATIONS_NOTICE = (
    "Factuality & Limitations Notice: This summary uses extractive NLP "
    "(TF-IDF + Cosine Similarity with chunking) to stay faithful to your source "
    "text without inventing facts. Scanned/image-only PDFs need OCR, and diagrams "
    "or formulas may not extract cleanly. Always verify key exam details."
)


# ===========================================================================
# 1. DATABASE & AUTHENTICATION (PART 3)
# ===========================================================================
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_text TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                key_terms_json TEXT NOT NULL,
                key_points_json TEXT NOT NULL,
                length_mode TEXT NOT NULL,
                style_mode TEXT NOT NULL,
                word_count INTEGER NOT NULL,
                summary_word_count INTEGER NOT NULL,
                chunks_used INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    hashed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
    return f"{salt}${hashed}"


def verify_password(password, stored_hash):
    if "$" not in stored_hash:
        return False
    salt = stored_hash.split("$", 1)[0]
    return hmac.compare_digest(hash_password(password, salt), stored_hash)


def signup_user(username, email, password):
    username, email = username.strip(), email.strip().lower()
    if len(username) < 3:
        return False, "Username must be at least 3 characters.", None
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return False, "Please enter a valid email address.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters.", None

    try:
        now = datetime.now().isoformat(timespec="seconds")
        with get_db() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email, hash_password(password), now),
            )
            return True, "Account created!", {"id": cur.lastrowid, "username": username, "email": email}
    except sqlite3.IntegrityError:
        return False, "Username or email is already registered.", None


def login_user(identifier, password):
    identifier = identifier.strip()
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash FROM users WHERE username = ? OR email = ?",
            (identifier, identifier.lower()),
        ).fetchone()

    if row and verify_password(password, row["password_hash"]):
        return True, "Logged in!", {"id": row["id"], "username": row["username"], "email": row["email"]}
    return False, "Invalid username/email or password.", None


def save_note(user_id, title, source_type, source_text, res):
    now = datetime.now().isoformat(timespec="seconds")
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO summaries (
                user_id, title, source_type, source_text, summary_text,
                key_terms_json, key_points_json, length_mode, style_mode,
                word_count, summary_word_count, chunks_used, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id, title.strip() or f"Study Notes ({now})", source_type, source_text,
                res["summary"], json.dumps(res["key_terms"]), json.dumps(res["key_points"]),
                res["length"], res["style"], res["orig_words"], res["sum_words"],
                res["chunks_used"], now,
            ),
        )


def get_user_notes(user_id):
    # Strict privacy: fetch ONLY rows matching this user_id
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM summaries WHERE user_id = ? ORDER BY id DESC", (user_id,)).fetchall()
    return [
        {
            "id": r["id"], "title": r["title"], "source_type": r["source_type"],
            "summary": r["summary_text"], "key_terms": json.loads(r["key_terms_json"]),
            "key_points": json.loads(r["key_points_json"]), "length": r["length_mode"],
            "style": r["style_mode"], "orig_words": r["word_count"],
            "sum_words": r["summary_word_count"], "chunks_used": r["chunks_used"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def delete_user_note(note_id, user_id):
    # Strict privacy: delete ONLY if both note_id and user_id match
    with get_db() as conn:
        conn.execute("DELETE FROM summaries WHERE id = ? AND user_id = ?", (note_id, user_id))


# ===========================================================================
# 2. DOCUMENT UPLOAD & TEXT PREPROCESSING (PART 4)
# ===========================================================================
def clean_text(raw_text):
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\f", "\n\n")                                         # Replace page breaks
    text = re.sub(r"(?im)^\s*(page\s+\d+(\s+of\s+\d+)?|-\s*\d+\s*-)\s*$", "", text)  # Remove page numbers
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)                  # Join hyphenated line wraps
    text = re.sub(r"[ \t]+", " ", text)                                       # Collapse repeated spaces
    text = re.sub(r"\n{3,}", "\n\n", text)                                    # Collapse extra blank lines
    return text.strip()


def package_text_info(raw_text, blocks, chunk_size):
    cleaned = clean_text(raw_text)
    if not cleaned:
        return {"ok": False, "error": "No readable text found. Please check your document or input."}

    words = len(cleaned.split())
    chunks = max(1, (words + chunk_size - 1) // chunk_size)
    warnings = []
    if words < 25:
        warnings.append("Very short text (<25 words); summary will be close to the original.")
    if words > chunk_size:
        warnings.append(f"Long document ({words:,} words) detected. Automatic chunking (~{chunks} chunks) will be used.")

    preview = cleaned if len(cleaned) <= 600 else cleaned[:600].rsplit(" ", 1)[0] + " ..."
    return {
        "ok": True, "text": cleaned, "preview": preview, "words": words,
        "chars": len(cleaned), "blocks": blocks, "chunks": chunks, "warnings": warnings,
    }


def read_file_bytes(file_bytes, filename, chunk_size=350):
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        return {"ok": False, "error": f"Unsupported file '{ext or 'unknown'}'. Please upload PDF, DOCX, or TXT."}
    if not file_bytes:
        return {"ok": False, "error": "The uploaded file is empty (0 bytes)."}

    try:
        if ext == ".txt":
            raw = file_bytes.decode("utf-8", errors="replace")
            blocks = max(1, len([p for p in raw.split("\n\n") if p.strip()]))

        elif ext == ".pdf":
            reader = PdfReader(io.BytesIO(file_bytes))
            blocks = len(reader.pages)
            raw = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages)
            if blocks > 0 and not raw.strip():
                return {"ok": False, "error": "No selectable text found in PDF (it may be a scanned image)."}

        elif ext == ".docx":
            doc = DocxDocument(io.BytesIO(file_bytes))
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for tbl in doc.tables:
                for row in tbl.rows:
                    line = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                    if line:
                        parts.append(line)
            blocks = len(parts)
            raw = "\n\n".join(parts)
    except Exception as err:
        return {"ok": False, "error": f"Could not read '{filename}'. File may be corrupted ({type(err).__name__})."}

    return package_text_info(raw, blocks, chunk_size)


# ===========================================================================
# 3. SIMPLE AI SUMMARIZER, CHUNKING & KEY TERMS (PART 5)
# ===========================================================================
def split_sentences(text):
    sentences = []
    for line in text.split("\n"):
        line = line.strip()
        # Skip short standalone headings that have no ending punctuation
        if not line or (len(line.split()) <= 12 and line[-1] not in ".!?" and "|" not in line):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if len(sent.split()) >= 4:
                sentences.append(sent)
    return sentences or ([text.strip()] if text.strip() else [])


def chunk_text(text, max_words=350):
    sentences = split_sentences(text)
    chunks, current, count = [], [], 0
    for sent in sentences:
        w = len(sent.split())
        if current and count + w > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sent)
        count += w
    if current:
        chunks.append(" ".join(current))
    return chunks


def pick_top_sentences(sentences, k):
    if len(sentences) <= 1:
        return sentences
    try:
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(sentences)
        sim = cosine_similarity(tfidf)
        np.fill_diagonal(sim, 0.0)
        scores = sim.sum(axis=1)
        scores[0] *= 1.15  # Slight boost for opening topic sentence
    except ValueError:
        scores = np.ones(len(sentences))

    k = max(1, min(k, len(sentences)))
    best_idx = sorted(np.argsort(scores)[::-1][:k])  # Restore original reading order
    return [sentences[i] for i in best_idx]


def extract_key_terms(text, top_k=8):
    sentences = split_sentences(text)
    stops = list(ENGLISH_STOP_WORDS.union({"using", "used", "also", "however", "results", "paper", "study"}))
    vec = TfidfVectorizer(stop_words=stops, ngram_range=(1, 2), token_pattern=r"(?u)\b[A-Za-z]{3,}\b")
    try:
        matrix = vec.fit_transform(sentences)
    except ValueError:
        return []

    words = vec.get_feature_names_out()
    weights = np.asarray(matrix.sum(axis=0)).ravel()
    terms = []
    for idx in np.argsort(weights)[::-1]:
        term = words[idx]
        if not any(term in t or t in term for t in terms):
            terms.append(term)
        if len(terms) == top_k:
            break
    return terms


def format_summary(selected, style):
    if not selected:
        return ""
    if style == "paragraph":
        return " ".join(selected)
    if style == "bullets":
        return "\n".join(f"- {s}" for s in selected)

    # Structured Headings + Bullet Points
    lines = ["### Overview", selected[0]]
    if len(selected) > 1:
        lines.append("\n### Key Concepts & Study Points")
        lines.extend(f"- {s}" for s in selected[1:])
    return "\n".join(lines)


def summarize_text(text, length="medium", style="structured", chunk_size=350):
    cleaned = clean_text(text)
    chunks = chunk_text(cleaned, max_words=chunk_size)

    # Map step: for long documents (>1 chunk), pick top sentences from each chunk
    if len(chunks) > 1:
        candidates = []
        for ch in chunks:
            for s in pick_top_sentences(split_sentences(ch), k=3):
                if s not in candidates:
                    candidates.append(s)
    else:
        candidates = split_sentences(cleaned)

    # Reduce step: pick final sentence count based on chosen length
    target_k = {"short": 2, "medium": 5, "long": 8}.get(length, 5)
    selected = pick_top_sentences(candidates, k=target_k)

    plain = " ".join(selected)
    orig_words = len(cleaned.split())
    sum_words = len(plain.split())
    return {
        "summary": format_summary(selected, style),
        "key_terms": extract_key_terms(cleaned, top_k=8),
        "key_points": pick_top_sentences(candidates, k=min(4, len(candidates))),
        "length": length,
        "style": style,
        "orig_words": orig_words,
        "sum_words": sum_words,
        "reduction_pct": max(0, int((1 - sum_words / max(1, orig_words)) * 100)),
        "chunks_used": len(chunks),
    }


# ===========================================================================
# 4. EXPORT HELPERS — TXT, DOCX & PDF (PART 6)
# ===========================================================================
def pdf_safe(text):
    for old, new in [("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "--")]:
        text = text.replace(old, new)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_txt(title, res):
    body = (
        f"AI NOTES SUMMARIZER — STUDY NOTES\n{'=' * 52}\n"
        f"Title: {title}\nLength: {res['length'].title()} | Style: {res['style'].title()}\n"
        f"Words: {res['orig_words']} -> {res['sum_words']} | Chunks: {res['chunks_used']}\n\n"
        f"SUMMARY\n{'-' * 52}\n{res['summary']}\n\n"
        f"KEY TERMS\n{'-' * 52}\n{', '.join(res['key_terms']) or 'None'}\n\n"
        f"KEY POINTS\n{'-' * 52}\n" + "\n".join(f"* {p}" for p in res["key_points"]) +
        f"\n\nLIMITATIONS\n{'-' * 52}\n{LIMITATIONS_NOTICE}"
    )
    return body.encode("utf-8")


def export_docx(title, res):
    doc = DocxDocument()
    doc.add_heading(title or "Study Notes Summary", level=1)
    doc.add_paragraph(f"Length: {res['length'].title()} | Style: {res['style'].title()} | Words: {res['orig_words']} -> {res['sum_words']}")
    doc.add_heading("Summary", level=2)
    for line in res["summary"].splitlines():
        s = line.strip()
        if s.startswith("### "):
            doc.add_heading(s[4:], level=3)
        elif s.startswith("- "):
            doc.add_paragraph(s[2:], style="List Bullet")
        elif s:
            doc.add_paragraph(s)

    doc.add_heading("Key Terms", level=2)
    doc.add_paragraph(", ".join(res["key_terms"]) or "None")
    doc.add_heading("Key Points", level=2)
    for pt in res["key_points"]:
        doc.add_paragraph(pt, style="List Bullet")
    doc.add_heading("Limitations Notice", level=2)
    doc.add_paragraph(LIMITATIONS_NOTICE)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_pdf(title, res):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def write_line(text, h=6, style="", size=10):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(pdf.epw, h, pdf_safe(text), new_x="LMARGIN", new_y="NEXT")

    write_line(title or "Study Notes Summary", h=9, style="B", size=15)
    write_line(f"Length: {res['length'].title()} | Style: {res['style'].title()} | Words: {res['orig_words']} -> {res['sum_words']}", h=6, style="I", size=9)
    pdf.ln(3)
    write_line("Summary", h=8, style="B", size=12)
    for line in res["summary"].splitlines():
        s = line.strip()
        if s.startswith("### "):
            write_line(s[4:], h=7, style="B", size=11)
        elif s.startswith("- "):
            write_line(f"  - {s[2:]}", h=6, size=10)
        elif s:
            write_line(s, h=6, size=10)

    pdf.ln(3)
    write_line("Key Terms", h=7, style="B", size=12)
    write_line(", ".join(res["key_terms"]) or "None")
    pdf.ln(3)
    write_line("Key Points", h=7, style="B", size=12)
    for pt in res["key_points"]:
        write_line(f"  - {pt}")
    pdf.ln(4)
    write_line(LIMITATIONS_NOTICE, h=5, style="I", size=9)
    return bytes(pdf.output())


# ===========================================================================
# 5. CLEAN EDITORIAL THEME & SMALL UI HELPERS (PART 2)
# ===========================================================================
init_db()
st.set_page_config(page_title="AI Notes Summarizer", page_icon="📚", layout="wide")


def apply_theme():
    st.markdown("""
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1140px; }
        .hero-box {
            background: linear-gradient(135deg, #1B4D3E 0%, #245E4C 60%, #163D31 100%);
            border-radius: 16px; padding: 1.45rem 1.8rem; margin-bottom: 1.35rem;
            box-shadow: 0 10px 24px rgba(27, 77, 62, 0.14);
            display: flex; justify-content: space-between; align-items: center; gap: 1rem;
        }
        .hero-box h1 { margin: 0; font-family: Georgia, serif; font-size: 1.9rem; color: #FBF9F4; }
        .hero-box p  { margin: 0.3rem 0 0 0; color: #D7E8E1; font-size: 0.95rem; }
        .hero-tag {
            background: rgba(251, 249, 244, 0.14); border: 1px solid rgba(251, 249, 244, 0.3);
            color: #FBF9F4; padding: 0.35rem 0.9rem; border-radius: 999px;
            font-size: 0.76rem; font-weight: 600; letter-spacing: 0.05em; white-space: nowrap;
        }
        .feature-card {
            background: #FFFFFF; border: 1px solid #E6E0D5; border-top: 3px solid #1B4D3E;
            border-radius: 12px; padding: 1rem 1.15rem; margin-bottom: 1rem;
        }
        .feature-card h4 { margin: 0 0 0.3rem 0; font-family: Georgia, serif; color: #1B4D3E; }
        .feature-card p  { margin: 0; font-size: 0.88rem; color: #57534E; }
        .step-badge {
            display: inline-block; background: #FDF0E8; color: #B44D1E; border: 1px solid #F2C7AE;
            font-weight: 700; font-size: 0.72rem; padding: 0.18rem 0.7rem;
            border-radius: 999px; margin-bottom: 0.3rem; letter-spacing: 0.08em;
        }
        .term-pill {
            display: inline-block; background: #EEF5F1; color: #1B4D3E; border: 1px solid #C6DDD3;
            border-radius: 999px; padding: 0.25rem 0.75rem; margin: 0.2rem 0.3rem 0.2rem 0;
            font-size: 0.84rem; font-weight: 600;
        }
        .avatar-row { display: flex; align-items: center; gap: 0.7rem; padding: 0.2rem 0; }
        .avatar-circle {
            width: 40px; height: 40px; border-radius: 12px; background: #1B4D3E; color: #FBF9F4;
            font-family: Georgia, serif; font-weight: 700; font-size: 1.1rem;
            display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
        }
        .notice-box {
            background: #FDF7EC; border: 1px solid #ECD8B1; border-left: 4px solid #C25E2E;
            border-radius: 10px; padding: 0.85rem 1.05rem; color: #6B3F14; font-size: 0.86rem; margin-top: 1rem;
        }
        [data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid #E6E0D5; border-radius: 12px; padding: 0.75rem 0.95rem;
        }
        [data-testid="stMetricValue"] { color: #1B4D3E; font-weight: 700; }
        [data-testid="stFileUploaderDropzone"] { background: #FAF8F3; border: 1.5px dashed #8BB0A2; border-radius: 12px; }
        [data-testid="stSidebar"] { background: #F4F0E6; border-right: 1px solid #E4DDD0; }
        .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 600; }
        </style>
    """, unsafe_allow_html=True)


def safe_filename(title):
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (title or "study_notes").strip()).strip("_")
    return (cleaned[:50] or "study_notes").lower()


def show_key_terms(terms):
    if not terms:
        st.caption("No distinct key terms found.")
        return
    pills = "".join(f'<span class="term-pill">{html.escape(t)}</span>' for t in terms)
    st.markdown(pills, unsafe_allow_html=True)


def show_limitations():
    st.markdown(f'<div class="notice-box"><strong>Note:</strong> {html.escape(LIMITATIONS_NOTICE)}</div>', unsafe_allow_html=True)


def show_export_buttons(cols, title, res, key_prefix):
    stem = safe_filename(title)
    cols[0].download_button("⬇️ TXT", export_txt(title, res), f"{stem}.txt", "text/plain", key=f"{key_prefix}_txt", use_container_width=True)
    cols[1].download_button("⬇️ DOCX", export_docx(title, res), f"{stem}.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"{key_prefix}_docx", use_container_width=True)
    cols[2].download_button("⬇️ PDF", export_pdf(title, res), f"{stem}.pdf", "application/pdf", key=f"{key_prefix}_pdf", use_container_width=True)


# ===========================================================================
# 6. APP SCREENS (LOGIN, SIDEBAR, 3-STEP SUMMARIZER, PRIVATE HISTORY, GUIDE)
# ===========================================================================
def show_auth_screen():
    st.markdown("""
        <div class="hero-box">
            <div>
                <h1>📚 AI Notes Summarizer</h1>
                <p>Upload lecture notes (PDF, DOCX, TXT) or paste text to generate clean, structured study notes.</p>
            </div>
            <div class="hero-tag">PDF · DOCX · TXT</div>
        </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="feature-card"><h4>1. Upload or Paste</h4><p>Supports PDF, DOCX &amp; TXT with automatic page-break and whitespace cleaning.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="feature-card"><h4>2. Smart Study Notes</h4><p>Short, Medium &amp; Long summaries, highlighted key terms &amp; long-doc chunking.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="feature-card"><h4>3. Private &amp; Exportable</h4><p>Saved notes stay private to your account and export to TXT, DOCX &amp; PDF.</p></div>', unsafe_allow_html=True)

    _, center, _ = st.columns([1, 2, 1])
    with center:
        with st.container(border=True):
            tab_in, tab_up = st.tabs(["Sign In", "Create Account"])

            with tab_in:
                with st.form("login_form"):
                    ident = st.text_input("Username or Email", placeholder="e.g., asim123")
                    pw = st.text_input("Password", type="password")
                    if st.form_submit_button("Log In", type="primary", use_container_width=True):
                        ok, msg, user = login_user(ident, pw)
                        if ok:
                            st.session_state["user"] = user
                            st.rerun()
                        st.error(msg)

            with tab_up:
                with st.form("signup_form"):
                    uname = st.text_input("Username (min 3 chars)")
                    mail = st.text_input("Email Address")
                    pw1 = st.text_input("Password (min 6 chars)", type="password")
                    pw2 = st.text_input("Confirm Password", type="password")
                    if st.form_submit_button("Create Free Account", type="primary", use_container_width=True):
                        if pw1 != pw2:
                            st.error("Passwords do not match.")
                        else:
                            ok, msg, user = signup_user(uname, mail, pw1)
                            if ok:
                                st.session_state["user"] = user
                                st.rerun()
                            st.error(msg)

        st.caption("Want to preview quickly without typing?")
        if st.button("Continue with Demo Student Account", use_container_width=True):
            signup_user("demo_student", "demo@student.edu", "demo1234")
            ok, _, user = login_user("demo_student", "demo1234")
            if ok:
                st.session_state["user"] = user
                st.rerun()

    show_limitations()


def show_sidebar(user):
    initial = html.escape((user["username"][:1] or "U").upper())
    saved_count = len(get_user_notes(user["id"]))

    with st.sidebar:
        st.markdown("### 👤 Account")
        with st.container(border=True):
            st.markdown(
                f'<div class="avatar-row"><div class="avatar-circle">{initial}</div>'
                f'<div><strong>{html.escape(user["username"])}</strong><br/>'
                f'<span style="font-size:0.8rem; color:#78716C;">{html.escape(user["email"])}</span></div></div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Saved Notes: **{saved_count}**")

        if st.button("Log Out", use_container_width=True):
            st.session_state.clear()
            st.rerun()

        st.divider()
        st.markdown("### ⚙️ Long-Doc Setting")
        chunk_size = st.slider("Chunk Size (words)", 200, 600, 350, 50)

        st.divider()
        st.markdown("### 📄 Supported Files")
        st.markdown(f"- **PDF** (`.pdf`)\n- **Word** (`.docx`)\n- **Text** (`.txt`)\n- Max size: **{MAX_UPLOAD_MB} MB**")
    return chunk_size


def show_summarizer_tab(user, chunk_size):
    # ---- STEP 1: INPUT & PREVIEW ----
    st.markdown('<span class="step-badge">STEP 1</span>', unsafe_allow_html=True)
    st.subheader("Add Your Lecture Notes or Document")

    mode = st.radio("Input Mode", ["Upload File (PDF, DOCX, TXT)", "Paste Text", "Try a Built-in Sample"], horizontal=True, label_visibility="collapsed")
    extracted, auto_title, source_type = None, "", "pasted_text"

    with st.container(border=True):
        if mode == "Upload File (PDF, DOCX, TXT)":
            st.caption("Upload a **PDF, DOCX, or TXT** file. Extra spaces and page breaks are cleaned automatically.")
            uploaded = st.file_uploader("Drop your file here or click Browse", type=None)
            if uploaded:
                size_mb = len(uploaded.getvalue()) / (1024 * 1024)
                if size_mb > MAX_UPLOAD_MB:
                    st.error(f"File too large ({size_mb:.1f} MB). Max allowed is {MAX_UPLOAD_MB} MB.")
                else:
                    source_type = f"file:{uploaded.name}"
                    auto_title = Path(uploaded.name).stem.replace("_", " ").title()
                    with st.spinner(f"Reading '{uploaded.name}'..."):
                        extracted = read_file_bytes(uploaded.getvalue(), uploaded.name, chunk_size)
                    if not extracted["ok"]:
                        st.error(f"**File Error:** {extracted['error']}")
                        extracted = None

        elif mode == "Paste Text":
            pasted = st.text_area("Paste lecture notes or study material:", height=180, placeholder="Paste your text here...")
            if pasted.strip():
                auto_title = "Pasted Study Notes"
                blocks = max(1, len([p for p in pasted.split("\n\n") if p.strip()]))
                extracted = package_text_info(pasted, blocks, chunk_size)
                if not extracted["ok"]:
                    st.error(extracted["error"])
                    extracted = None

        else:
            samples = {
                "Short Lecture Notes (TXT)": "short_notes.txt",
                "Database Study Guide (2-Page PDF)": "study_guide.pdf",
                "Operating Systems Lecture (DOCX + Table)": "os_lecture.docx",
                "Deep Learning & Transformers (Long Chunked TXT)": "long_lecture.txt",
                "Test Edge Case: Empty File (empty.txt)": "empty.txt",
                "Test Edge Case: Corrupted PDF (corrupted.pdf)": "corrupted.pdf",
                "Test Edge Case: Unsupported Format (unsupported.csv)": "unsupported.csv",
            }
            choice = st.selectbox("Choose a sample document:", list(samples.keys()))
            sample_path = SAMPLES_DIR / samples[choice]
            if sample_path.exists():
                source_type = f"sample:{sample_path.name}"
                auto_title = choice.split("(")[0].strip()
                with st.spinner(f"Loading '{sample_path.name}'..."):
                    extracted = read_file_bytes(sample_path.read_bytes(), sample_path.name, chunk_size)
                if not extracted["ok"]:
                    st.error(f"**Handled File Error:** {extracted['error']}")
                    extracted = None

    if extracted and extracted["ok"]:
        for w in extracted["warnings"]:
            st.warning(w)

        with st.expander("📄 Source Text Preview (Cleaned & Ready)", expanded=True):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Word Count", f"{extracted['words']:,}")
            m2.metric("Characters", f"{extracted['chars']:,}")
            m3.metric("Pages / Blocks", extracted["blocks"])
            m4.metric("Chunks Needed", extracted["chunks"])

            show_full = st.checkbox("Show full cleaned text")
            st.text_area("Preview", extracted["text"] if show_full else extracted["preview"], height=240 if show_full else 150, disabled=True, label_visibility="collapsed")

        # ---- STEP 2: SUMMARY OPTIONS ----
        st.markdown('<span class="step-badge">STEP 2</span>', unsafe_allow_html=True)
        st.subheader("Choose Summary Length & Style")

        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 1.3, 1.3])
            doc_title = c1.text_input("Note Title", value=auto_title, placeholder="e.g., Lecture 5 - ML")
            length = c2.selectbox("Summary Length", ["short", "medium", "long"], index=1, format_func=lambda x: {"short": "Short (Quick TLDR)", "medium": "Medium (Study Notes)", "long": "Long (Detailed)"}[x])
            style = c3.selectbox("Summary Style", ["structured", "bullets", "paragraph"], index=0, format_func=lambda x: {"structured": "Headings + Bullets", "bullets": "Bullet Points", "paragraph": "Study Paragraph"}[x])

            if st.button("✨ Generate Study Summary", type="primary", use_container_width=True):
                with st.spinner("Generating structured study summary & extracting key terms..."):
                    st.session_state["result"] = summarize_text(extracted["text"], length, style, chunk_size)
                    st.session_state["source_text"] = extracted["text"]
                    st.session_state["doc_title"] = doc_title.strip() or auto_title or "Untitled Notes"
                    st.session_state["source_type"] = source_type
                    st.session_state["saved_current"] = False

    # ---- STEP 3: SUMMARY, KEY POINTS, SAVE & EXPORT ----
    if st.session_state.get("result"):
        res = st.session_state["result"]
        title = st.session_state["doc_title"]

        st.divider()
        st.markdown('<span class="step-badge">STEP 3</span>', unsafe_allow_html=True)
        st.subheader(f"Study Summary: {title}")

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Original Words", f"{res['orig_words']:,}")
        s2.metric("Summary Words", f"{res['sum_words']:,}")
        s3.metric("Shorter By", f"{res['reduction_pct']}%")
        s4.metric("Chunks Used", res["chunks_used"])

        left, right = st.columns([3, 2], gap="medium")
        with left:
            with st.container(border=True):
                st.markdown("#### 📋 Generated Summary")
                st.markdown(res["summary"])
        with right:
            with st.container(border=True):
                st.markdown("#### 🔑 Highlighted Key Terms")
                show_key_terms(res["key_terms"])
                st.divider()
                st.markdown("#### ⭐ Important Key Points")
                for i, pt in enumerate(res["key_points"], 1):
                    st.markdown(f"**{i}.** {pt}")

        with st.container(border=True):
            st.markdown("#### 💾 Save & Export Your Study Notes")
            b_save, b_txt, b_docx, b_pdf = st.columns(4)
            with b_save:
                if st.session_state.get("saved_current"):
                    st.button("✅ Saved to History", disabled=True, use_container_width=True)
                elif st.button("💾 Save to My History", type="primary", use_container_width=True):
                    save_note(user["id"], title, st.session_state["source_type"], st.session_state["source_text"], res)
                    st.session_state["saved_current"] = True
                    st.toast("Saved to your private history!", icon="✅")
                    st.rerun()
            show_export_buttons([b_txt, b_docx, b_pdf], title, res, key_prefix="curr")

        show_limitations()


def show_history_tab(user):
    st.subheader(f"🗂️ {user['username']}'s Private Saved Notes")
    st.caption("Only notes linked to your account appear here.")

    notes = get_user_notes(user["id"])
    if not notes:
        st.info("No saved summaries yet. Generate one in **New Summary** and click **Save to My History**.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Saved Notes", len(notes))
    k2.metric("Total Source Words", f"{sum(n['orig_words'] for n in notes):,}")
    k3.metric("Total Summary Words", f"{sum(n['sum_words'] for n in notes):,}")

    q = st.text_input("🔍 Search your saved notes:", placeholder="Type a title or keyword...").strip().lower()
    filtered = [n for n in notes if not q or q in n["title"].lower() or q in n["summary"].lower() or any(q in t.lower() for t in n["key_terms"])]

    if not filtered:
        st.warning(f"No notes matched '{q}'.")
        return

    for item in filtered:
        header = f"📄 {item['title']} — {item['length'].title()} ({item['style'].title()}) | {item['created_at']}"
        with st.expander(header):
            st.caption(f"Source: `{item['source_type']}` • Words: **{item['orig_words']:,} → {item['sum_words']:,}** • Chunks: **{item['chunks_used']}**")
            col_s, col_k = st.columns([3, 2])
            col_s.markdown("##### Summary\n" + item["summary"])
            with col_k:
                st.markdown("##### Key Terms")
                show_key_terms(item["key_terms"])

            st.divider()
            c_txt, c_docx, c_pdf, c_del = st.columns(4)
            show_export_buttons([c_txt, c_docx, c_pdf], item["title"], item, key_prefix=f"h_{item['id']}")
            if c_del.button("🗑️ Delete", key=f"del_{item['id']}", use_container_width=True):
                delete_user_note(item["id"], user["id"])
                st.toast("Note deleted.", icon="🗑️")
                st.rerun()


def show_help_tab():
    st.subheader("ℹ️ How This App Works")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### 1. Clean Text Extraction\n- Supports **PDF**, **DOCX** (including tables), and **TXT**.\n- Strips extra spaces, page breaks (`\\f`), and page headers.\n- Blocks empty, corrupted, and unsupported files cleanly.")
    with c2:
        with st.container(border=True):
            st.markdown("#### 2. Grounded AI Summarization\n- Uses **TF-IDF + Cosine Similarity** to pick the most central sentences.\n- Splits long documents into chunks, summarizes each chunk, and combines them.\n- Preserves original facts without inventing information.")
    show_limitations()


def main():
    apply_theme()

    if "user" not in st.session_state:
        show_auth_screen()
        return

    user = st.session_state["user"]
    chunk_size = show_sidebar(user)

    st.markdown("""
        <div class="hero-box">
            <div>
                <h1>📚 AI Notes Summarizer</h1>
                <p>Upload a PDF, DOCX, or TXT document (or paste notes) to generate clean study summaries, key terms, and exportable notes.</p>
            </div>
            <div class="hero-tag">STUDY WORKSPACE</div>
        </div>
    """, unsafe_allow_html=True)

    tab_new, tab_history, tab_help = st.tabs(["📝 New Summary", "🗂️ My Private History", "ℹ️ Guide & Limitations"])
    with tab_new:
        show_summarizer_tab(user, chunk_size)
    with tab_history:
        show_history_tab(user)
    with tab_help:
        show_help_tab()


main()
