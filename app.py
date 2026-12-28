"""
AI Notes Summarizer - Complete, Standalone Streamlit App
========================================================
Single clean Python file covering:
  - Part 2: Clean 3-Step Document Workspace (Upload / Paste / Sample, Preview, Summary, Key Terms)
  - Part 3: Secure Login / Signup / Logout & Private User History (SQLite + PBKDF2)
  - Part 4: PDF, DOCX, and TXT Upload with Preprocessing, Validation & Error States
  - Part 5 & 6: Configurable Length/Style, Long-Doc Chunking, Export (TXT/DOCX/PDF), Limitations

Run with:
  streamlit run app.py
  (or directly: python3 app.py)
"""

from __future__ import annotations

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
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from streamlit import runtime

# Auto-launch Streamlit if the user clicks "Run Python File" directly in VS Code
if __name__ == "__main__" and not runtime.exists():
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

import numpy as np
from docx import Document as DocxDocument
from fpdf import FPDF
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------
DB_PATH = "ai_notes.db"
SAMPLES_DIR = Path("data/samples")
MAX_UPLOAD_MB = 15
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

LIMITATIONS_NOTICE = (
    "Factuality & Limitations Notice: This study summary is generated using "
    "extractive NLP (TF-IDF + TextRank + MMR chunking) to stay grounded in your "
    "source text and avoid fabricated facts. However, extractive summaries may "
    "omit nuanced context, equations, diagrams, or tables, and image-only/scanned "
    "PDFs cannot be read without OCR. Always verify critical exam or research "
    "details against the original document."
)

LENGTH_CONFIG = {
    "short": {"ratio": 0.18, "min_sents": 2, "max_sents": 3},
    "medium": {"ratio": 0.30, "min_sents": 4, "max_sents": 6},
    "long": {"ratio": 0.45, "min_sents": 7, "max_sents": 10},
}

_ABBREV_PATTERN = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|Fig|Eq|Sec|Vol|No|vs|etc|al|e\.g|i\.e)\.",
    re.IGNORECASE,
)


# ===========================================================================
# 1. SECURE AUTHENTICATION & PRIVATE USER STORAGE (SQLite + PBKDF2)
# ===========================================================================
def _get_conn(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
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
            );
            """
        )
        conn.commit()


def hash_password(password: str, salt: Optional[str] = None) -> str:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt = stored_hash.split("$", 1)[0]
    return hmac.compare_digest(hash_password(password, salt=salt), stored_hash)


def signup_user(username: str, email: str, password: str, db_path: str = DB_PATH) -> Dict[str, Any]:
    init_db(db_path)
    username = username.strip()
    email = email.strip().lower()

    if len(username) < 3:
        return {"ok": False, "message": "Username must be at least 3 characters long."}
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return {"ok": False, "message": "Please enter a valid email address."}
    if len(password) < 6:
        return {"ok": False, "message": "Password must be at least 6 characters long."}

    now = datetime.now().isoformat(timespec="seconds")
    try:
        with _get_conn(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email, hash_password(password), now),
            )
            conn.commit()
            user_id = cur.lastrowid
        return {
            "ok": True,
            "message": "Account created successfully.",
            "user": {"id": user_id, "username": username, "email": email},
        }
    except sqlite3.IntegrityError:
        return {"ok": False, "message": "Username or email is already registered."}


def login_user(username_or_email: str, password: str, db_path: str = DB_PATH) -> Dict[str, Any]:
    init_db(db_path)
    identifier = username_or_email.strip()
    if not identifier or not password:
        return {"ok": False, "message": "Please enter both username/email and password."}

    with _get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash FROM users WHERE username = ? OR email = ?",
            (identifier, identifier.lower()),
        ).fetchone()

    if row is None or not verify_password(password, row["password_hash"]):
        return {"ok": False, "message": "Invalid username/email or password."}

    return {
        "ok": True,
        "message": f"Welcome back, {row['username']}!",
        "user": {"id": row["id"], "username": row["username"], "email": row["email"]},
    }


def save_user_summary(
    user_id: int,
    title: str,
    source_type: str,
    source_text: str,
    summary_result: Dict[str, Any],
    db_path: str = DB_PATH,
) -> int:
    init_db(db_path)
    now = datetime.now().isoformat(timespec="seconds")
    clean_title = title.strip() or f"Study Notes ({now})"

    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO summaries (
                user_id, title, source_type, source_text, summary_text,
                key_terms_json, key_points_json, length_mode, style_mode,
                word_count, summary_word_count, chunks_used, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                clean_title,
                source_type,
                source_text,
                summary_result["summary"],
                json.dumps(summary_result["key_terms"]),
                json.dumps(summary_result["key_points"]),
                summary_result["length"],
                summary_result["style"],
                summary_result["original_word_count"],
                summary_result["summary_word_count"],
                summary_result["chunks_used"],
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_user_summaries(user_id: int, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM summaries WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "user_id": r["user_id"],
            "title": r["title"],
            "source_type": r["source_type"],
            "source_text": r["source_text"],
            "summary": r["summary_text"],
            "key_terms": json.loads(r["key_terms_json"]),
            "key_points": json.loads(r["key_points_json"]),
            "length": r["length_mode"],
            "style": r["style_mode"],
            "original_word_count": r["word_count"],
            "summary_word_count": r["summary_word_count"],
            "chunks_used": r["chunks_used"],
            "created_at": r["created_at"],
            "limitations_notice": LIMITATIONS_NOTICE,
        }
        for r in rows
    ]


def delete_user_summary(summary_id: int, user_id: int, db_path: str = DB_PATH) -> bool:
    init_db(db_path)
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM summaries WHERE id = ? AND user_id = ?",
            (summary_id, user_id),
        )
        conn.commit()
        return cur.rowcount > 0


# ===========================================================================
# 2. DOCUMENT UPLOAD & TEXT PREPROCESSING (PDF, DOCX, TXT)
# ===========================================================================
def clean_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\f", "\n\n")
    text = re.sub(r"[\x00-\x08\x0b\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"(?im)^\s*(page\s+\d+(\s+of\s+\d+)?|-\s*\d+\s*-)\s*$", "", text)
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_text_preview(text: str, max_chars: int = 600) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."


def extract_text_from_bytes(file_bytes: bytes, filename: str, chunk_size: int = 350) -> Dict[str, Any]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {"ok": False, "error": f"Unsupported file format '{ext or 'unknown'}'. Please upload PDF, DOCX, or TXT."}
    if not file_bytes:
        return {"ok": False, "error": "The uploaded file is empty (0 bytes)."}

    warnings: List[str] = []
    pages_or_blocks = 0

    try:
        if ext == ".txt":
            try:
                raw_text = file_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raw_text = file_bytes.decode("latin-1", errors="replace")
                warnings.append("File was not UTF-8 encoded; decoded using Latin-1 fallback.")
            pages_or_blocks = max(1, len([p for p in raw_text.split("\n\n") if p.strip()]))

        elif ext == ".pdf":
            reader = PdfReader(io.BytesIO(file_bytes))
            pages_or_blocks = len(reader.pages)
            page_texts = [(p.extract_text() or "").strip() for p in reader.pages]
            raw_text = "\n\n".join(t for t in page_texts if t)
            if pages_or_blocks > 0 and not raw_text.strip():
                return {"ok": False, "error": "No selectable text found in PDF (it may be scanned/image-only)."}

        elif ext == ".docx":
            doc = DocxDocument(io.BytesIO(file_bytes))
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        parts.append(row_text)
            pages_or_blocks = len(parts)
            raw_text = "\n\n".join(parts)

    except Exception as exc:
        return {"ok": False, "error": f"Could not read '{filename}'. The file may be corrupted or malformed ({type(exc).__name__})."}

    cleaned = clean_text(raw_text)
    if not cleaned:
        return {"ok": False, "error": "Document contains no readable text after preprocessing."}

    word_count = len(cleaned.split())
    estimated_chunks = max(1, (word_count + chunk_size - 1) // chunk_size)
    if word_count < 25:
        warnings.append("Very short input (<25 words); summary may closely resemble the original text.")
    if word_count > chunk_size:
        warnings.append(
            f"Long document detected ({word_count:,} words). Automatic chunking "
            f"(~{estimated_chunks} chunks) will be used during summarization."
        )

    return {
        "ok": True,
        "error": None,
        "text": cleaned,
        "preview": get_text_preview(cleaned),
        "word_count": word_count,
        "char_count": len(cleaned),
        "pages_or_blocks": pages_or_blocks,
        "estimated_chunks": estimated_chunks,
        "warnings": warnings,
    }


def extract_text_from_file(file_path: str | Path, chunk_size: int = 350) -> Dict[str, Any]:
    path = Path(file_path)
    if not path.exists():
        return {"ok": False, "error": f"File not found: {path}"}
    return extract_text_from_bytes(path.read_bytes(), path.name, chunk_size=chunk_size)


def preprocess_pasted_text(raw_text: str, chunk_size: int = 350) -> Dict[str, Any]:
    cleaned = clean_text(raw_text)
    if not cleaned:
        return {"ok": False, "error": "Input text is empty. Please paste lecture notes or upload a document."}

    word_count = len(cleaned.split())
    estimated_chunks = max(1, (word_count + chunk_size - 1) // chunk_size)
    warnings = []
    if word_count < 25:
        warnings.append("Very short input (<25 words); summary will be nearly identical to the source.")
    if word_count > chunk_size:
        warnings.append(
            f"Long text detected ({word_count:,} words). Automatic chunking "
            f"(~{estimated_chunks} chunks) will be applied."
        )

    return {
        "ok": True,
        "error": None,
        "text": cleaned,
        "preview": get_text_preview(cleaned),
        "word_count": word_count,
        "char_count": len(cleaned),
        "pages_or_blocks": max(1, len([p for p in cleaned.split("\n\n") if p.strip()])),
        "estimated_chunks": estimated_chunks,
        "warnings": warnings,
    }


# ===========================================================================
# 3. AI SUMMARIZATION, CHUNKING & KEY INFORMATION EXTRACTION
# ===========================================================================
def split_sentences(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    sentences: List[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        if len(block.split()) <= 12 and not re.search(r"[.!?]$", block) and "|" not in block:
            continue
        protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), block)
        for s in re.split(r"(?<=[.!?])\s+", protected):
            restored = s.replace("<DOT>", ".").strip()
            if len(restored.split()) >= 4:
                sentences.append(restored)
    if not sentences and text.strip():
        sentences = [re.sub(r"\s+", " ", text).strip()]
    return sentences


def chunk_text(text: str, max_words: int = 350, overlap_words: int = 40) -> List[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    if sum(len(s.split()) for s in sentences) <= max_words:
        return [" ".join(sentences)]

    chunks: List[str] = []
    current_chunk: List[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current_chunk and current_words + sent_words > max_words:
            chunks.append(" ".join(current_chunk))
            overlap: List[str] = []
            ov_count = 0
            for prev_sent in reversed(current_chunk):
                ov_count += len(prev_sent.split())
                overlap.insert(0, prev_sent)
                if ov_count >= overlap_words:
                    break
            current_chunk = overlap
            current_words = sum(len(s.split()) for s in current_chunk)

        current_chunk.append(sent)
        current_words += sent_words

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def _score_sentences_textrank(sentences: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    n = len(sentences)
    if n == 0:
        return np.array([]), np.array([])
    if n == 1:
        return np.array([1.0]), np.array([[1.0]])

    try:
        tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(sentences)
    except ValueError:
        return np.ones(n) / n, np.eye(n)

    sim_matrix = cosine_similarity(tfidf)
    np.fill_diagonal(sim_matrix, 0.0)
    row_sums = sim_matrix.sum(axis=1, keepdims=True)
    transition = np.divide(sim_matrix, row_sums, out=np.full_like(sim_matrix, 1.0 / n), where=row_sums != 0)

    damping = 0.85
    scores = np.ones(n) / n
    for _ in range(30):
        scores = (1 - damping) / n + damping * transition.T.dot(scores)

    scores = scores * np.linspace(1.12, 0.96, n)
    scores = scores / (scores.max() + 1e-12)
    return scores, sim_matrix


def _select_sentences_mmr(
    sentences: List[str],
    scores: np.ndarray,
    sim_matrix: np.ndarray,
    k: int,
    diversity_lambda: float = 0.72,
) -> List[int]:
    n = len(sentences)
    k = max(1, min(k, n))
    selected: List[int] = []
    remaining = set(range(n))

    while len(selected) < k and remaining:
        best_idx, best_val = None, -1e9
        for idx in remaining:
            relevance = float(scores[idx])
            redundancy = 0.0 if not selected else max(float(sim_matrix[idx, s]) for s in selected)
            mmr = diversity_lambda * relevance - (1.0 - diversity_lambda) * redundancy
            if mmr > best_val:
                best_val, best_idx = mmr, idx
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)

    return sorted(selected)


def extract_key_terms(text: str, top_k: int = 8) -> List[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    custom_stops = list(ENGLISH_STOP_WORDS.union({
        "using", "used", "use", "also", "however", "therefore", "thus",
        "paper", "study", "results", "show", "shows", "shown", "based",
        "method", "methods", "approach", "different", "important", "example",
    }))
    vec = TfidfVectorizer(
        stop_words=custom_stops,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b",
        max_features=200,
    )
    try:
        matrix = vec.fit_transform(sentences)
    except ValueError:
        return []

    names = vec.get_feature_names_out()
    weights = np.asarray(matrix.sum(axis=0)).ravel()
    terms: List[str] = []
    for idx in np.argsort(weights)[::-1]:
        term = names[idx].strip()
        if any(term in t or t in term for t in terms):
            continue
        terms.append(term)
        if len(terms) >= top_k:
            break
    return terms


def _format_summary(selected_sentences: List[str], style: str) -> str:
    if not selected_sentences:
        return ""
    style = style.lower()
    if style == "paragraph":
        return " ".join(selected_sentences)
    if style == "bullets":
        return "\n".join(f"- {s}" for s in selected_sentences)

    if len(selected_sentences) <= 2:
        lines = ["### Overview", selected_sentences[0]]
        if len(selected_sentences) == 2:
            lines.extend(["", "### Key Takeaway", f"- {selected_sentences[1]}"])
        return "\n".join(lines)

    overview = selected_sentences[0]
    rest = selected_sentences[1:]
    split_at = max(1, (len(rest) + 1) // 2)
    sections = [
        "### Overview",
        overview,
        "",
        "### Core Concepts & Findings",
        *[f"- {s}" for s in rest[:split_at]],
    ]
    if rest[split_at:]:
        sections.extend([
            "",
            "### Additional Details & Takeaways",
            *[f"- {s}" for s in rest[split_at:]],
        ])
    return "\n".join(sections)


def summarize_text(
    text: str,
    length: str = "medium",
    style: str = "structured",
    chunk_size: int = 350,
    top_k_terms: int = 8,
    top_k_points: int = 5,
) -> Dict[str, Any]:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Cannot summarize empty text.")

    length = length.lower() if length.lower() in LENGTH_CONFIG else "medium"
    style = style.lower() if style.lower() in {"structured", "bullets", "paragraph"} else "structured"
    cfg = LENGTH_CONFIG[length]

    all_sentences = split_sentences(cleaned)
    orig_word_count = len(cleaned.split())
    chunks = chunk_text(cleaned, max_words=chunk_size, overlap_words=40)

    if len(chunks) > 1:
        working_sentences: List[str] = []
        seen = set()
        for ch in chunks:
            ch_sents = split_sentences(ch)
            ch_scores, ch_sim = _score_sentences_textrank(ch_sents)
            k_chunk = max(2, min(4, int(round(len(ch_sents) * 0.35))))
            for i in _select_sentences_mmr(ch_sents, ch_scores, ch_sim, k=k_chunk):
                if ch_sents[i] not in seen:
                    seen.add(ch_sents[i])
                    working_sentences.append(ch_sents[i])
    else:
        working_sentences = all_sentences

    scores, sim_matrix = _score_sentences_textrank(working_sentences)
    target_k = max(cfg["min_sents"], min(cfg["max_sents"], int(round(len(all_sentences) * cfg["ratio"]))))
    target_k = min(target_k, len(working_sentences))

    selected_sentences = [working_sentences[i] for i in _select_sentences_mmr(working_sentences, scores, sim_matrix, k=target_k)]
    key_points = [working_sentences[i] for i in _select_sentences_mmr(working_sentences, scores, sim_matrix, k=min(top_k_points, len(working_sentences)))]
    key_terms = extract_key_terms(cleaned, top_k=top_k_terms)

    plain_summary = " ".join(selected_sentences)
    summary_word_count = len(plain_summary.split())

    return {
        "summary": _format_summary(selected_sentences, style=style),
        "plain_summary": plain_summary,
        "selected_sentences": selected_sentences,
        "key_terms": key_terms,
        "key_points": key_points,
        "length": length,
        "style": style,
        "original_word_count": orig_word_count,
        "summary_word_count": summary_word_count,
        "compression_ratio": round(summary_word_count / max(1, orig_word_count), 3),
        "chunks_used": len(chunks),
        "limitations_notice": LIMITATIONS_NOTICE,
    }


# ===========================================================================
# 4. EXPORT HELPERS (TXT, DOCX, PDF)
# ===========================================================================
def _sanitize_for_pdf(text: str) -> str:
    for src, dst in {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "--", "\u2022": "-", "\u2026": "...", "\u00a0": " ",
    }.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_to_txt_bytes(title: str, res: Dict[str, Any]) -> bytes:
    lines = [
        "AI NOTES SUMMARIZER - STUDY NOTES",
        "=" * 55,
        f"Title: {title}",
        f"Length: {res['length'].title()} | Style: {res['style'].title()}",
        f"Original Words: {res['original_word_count']} | Summary Words: {res['summary_word_count']} | Chunks: {res['chunks_used']}",
        "",
        "SUMMARY",
        "-" * 55,
        res["summary"],
        "",
        "KEY TERMS",
        "-" * 55,
        ", ".join(res["key_terms"]) if res["key_terms"] else "None",
        "",
        "KEY POINTS",
        "-" * 55,
        *[f"* {pt}" for pt in res["key_points"]],
        "",
        "NOTICE & LIMITATIONS",
        "-" * 55,
        res.get("limitations_notice", LIMITATIONS_NOTICE),
    ]
    return "\n".join(lines).encode("utf-8")


def export_to_docx_bytes(title: str, res: Dict[str, Any]) -> bytes:
    doc = DocxDocument()
    doc.add_heading(title or "AI Study Notes Summary", level=1)
    doc.add_paragraph(
        f"Length: {res['length'].title()}  |  Style: {res['style'].title()}  |  "
        f"Words: {res['original_word_count']} -> {res['summary_word_count']}  |  Chunks: {res['chunks_used']}"
    )
    doc.add_heading("Generated Summary", level=2)
    for line in res["summary"].splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("### "):
            doc.add_heading(s[4:], level=3)
        elif s.startswith("- "):
            doc.add_paragraph(s[2:], style="List Bullet")
        else:
            doc.add_paragraph(s)

    doc.add_heading("Key Terms", level=2)
    doc.add_paragraph(", ".join(res["key_terms"]) or "None")
    doc.add_heading("Key Points", level=2)
    for pt in res["key_points"]:
        doc.add_paragraph(pt, style="List Bullet")
    doc.add_heading("Factuality & Limitations Notice", level=2)
    doc.add_paragraph(res.get("limitations_notice", LIMITATIONS_NOTICE))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_to_pdf_bytes(title: str, res: Dict[str, Any]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    epw = pdf.epw

    def write_block(text: str, height: float, style: str = "", size: int = 10) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(epw, height, _sanitize_for_pdf(text), new_x="LMARGIN", new_y="NEXT")

    write_block(title or "AI Study Notes Summary", height=9, style="B", size=16)
    pdf.ln(2)
    write_block(
        f"Length: {res['length'].title()} | Style: {res['style'].title()} | "
        f"Words: {res['original_word_count']} -> {res['summary_word_count']} | Chunks: {res['chunks_used']}",
        height=6, style="I", size=10,
    )
    pdf.ln(4)
    write_block("Generated Summary", height=8, style="B", size=13)
    pdf.ln(1)

    for line in res["summary"].splitlines():
        s = line.strip()
        if not s:
            pdf.ln(2)
        elif s.startswith("### "):
            write_block(s[4:], height=7, style="B", size=11)
        elif s.startswith("- "):
            write_block(f"  - {s[2:]}", height=6, style="", size=10)
        else:
            write_block(s, height=6, style="", size=10)

    pdf.ln(3)
    write_block("Key Terms", height=8, style="B", size=13)
    write_block(", ".join(res["key_terms"]) or "None", height=6, style="", size=10)
    pdf.ln(3)
    write_block("Key Points", height=8, style="B", size=13)
    for pt in res["key_points"]:
        write_block(f"  - {pt}", height=6, style="", size=10)
    pdf.ln(4)
    write_block("Factuality & Limitations Notice", height=7, style="B", size=11)
    write_block(res.get("limitations_notice", LIMITATIONS_NOTICE), height=5, style="I", size=9)
    return bytes(pdf.output())


# ===========================================================================
# 5. STREAMLIT UI & WORKSPACE
# ===========================================================================
init_db(DB_PATH)

st.set_page_config(
    page_title="AI Notes Summarizer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_clean_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.8rem;
            max-width: 1160px;
        }
        /* Distinct Deep-Emerald Editorial Header Banner */
        .hero-box {
            background: linear-gradient(135deg, #1B4D3E 0%, #245E4C 60%, #163D31 100%);
            border-radius: 16px;
            padding: 1.5rem 1.85rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 26px rgba(27, 77, 62, 0.14);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
        }
        .hero-box h1 {
            margin: 0;
            font-family: Georgia, "Iowan Old Style", serif;
            font-size: 1.95rem;
            font-weight: 700;
            color: #FBF9F4;
            letter-spacing: -0.01em;
        }
        .hero-box p {
            margin: 0.35rem 0 0 0;
            color: #D7E8E1;
            font-size: 0.96rem;
        }
        .hero-tag {
            background: rgba(251, 249, 244, 0.14);
            border: 1px solid rgba(251, 249, 244, 0.3);
            color: #FBF9F4;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            white-space: nowrap;
        }
        /* Auth Feature Cards */
        .feature-card {
            background: #FFFFFF;
            border: 1px solid #E6E0D5;
            border-top: 3px solid #1B4D3E;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
            box-shadow: 0 3px 10px rgba(28, 25, 23, 0.04);
        }
        .feature-card h4 {
            margin: 0 0 0.3rem 0;
            font-family: Georgia, serif;
            font-size: 1.02rem;
            color: #1B4D3E;
        }
        .feature-card p {
            margin: 0;
            font-size: 0.88rem;
            color: #57534E;
            line-height: 1.45;
        }
        /* Step Pill Badge */
        .step-badge {
            display: inline-block;
            background: #FDF0E8;
            color: #B44D1E;
            border: 1px solid #F2C7AE;
            font-weight: 700;
            font-size: 0.72rem;
            padding: 0.18rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.3rem;
            letter-spacing: 0.08em;
        }
        /* Styled Key-Term Pills */
        .term-pill {
            display: inline-block;
            background: #EEF5F1;
            color: #1B4D3E;
            border: 1px solid #C6DDD3;
            border-radius: 999px;
            padding: 0.26rem 0.78rem;
            margin: 0.22rem 0.32rem 0.22rem 0;
            font-size: 0.84rem;
            font-weight: 600;
        }
        /* Sidebar Avatar */
        .avatar-row {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.2rem 0;
        }
        .avatar-circle {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: #1B4D3E;
            color: #FBF9F4;
            font-family: Georgia, serif;
            font-weight: 700;
            font-size: 1.1rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        /* Warm Parchment Limitations Notice */
        .notice-box {
            background: #FDF7EC;
            border: 1px solid #ECD8B1;
            border-left: 4px solid #C25E2E;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            color: #6B3F14;
            font-size: 0.87rem;
            margin-top: 1rem;
            line-height: 1.5;
        }
        /* Refined Metric Cards */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E6E0D5;
            border-radius: 12px;
            padding: 0.75rem 0.95rem;
            box-shadow: 0 2px 8px rgba(28, 25, 23, 0.03);
        }
        [data-testid="stMetricValue"] {
            color: #1B4D3E;
            font-weight: 700;
        }
        /* Clean Dashed File Uploader */
        [data-testid="stFileUploaderDropzone"] {
            background: #FAF8F3;
            border: 1.5px dashed #8BB0A2;
            border-radius: 12px;
        }
        /* Refined Sidebar Surface */
        [data-testid="stSidebar"] {
            background: #F4F0E6;
            border-right: 1px solid #E4DDD0;
        }
        /* Rounded Buttons */
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults = {
        "user": None,
        "extracted": None,
        "result": None,
        "doc_title": "",
        "source_type": "pasted_text",
        "saved_current": False,
        "pasted_input": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def safe_filename(title: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (title or "study_notes").strip()).strip("_")
    return (cleaned[:50] or "study_notes").lower()


def render_key_term_pills(terms: list[str]) -> None:
    if not terms:
        st.caption("No distinct key terms extracted.")
        return
    pills_html = "".join(f'<span class="term-pill">{html.escape(t)}</span>' for t in terms)
    st.markdown(pills_html, unsafe_allow_html=True)


def render_limitations_notice(text: str = LIMITATIONS_NOTICE) -> None:
    st.markdown(
        f'<div class="notice-box"><strong>Note:</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_auth_page() -> None:
    st.markdown(
        """
        <div class="hero-box">
            <div>
                <h1>📚 AI Notes Summarizer</h1>
                <p>Upload lecture notes (PDF, DOCX, TXT) or paste text to generate clear, structured study notes.</p>
            </div>
            <div class="hero-tag">PDF · DOCX · TXT</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            '<div class="feature-card"><h4>1. Upload or Paste</h4>'
            '<p>Supports PDF, DOCX &amp; TXT with automatic page-break and whitespace cleaning.</p></div>',
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="feature-card"><h4>2. Smart Study Notes</h4>'
            '<p>Short, Medium &amp; Long summaries, highlighted key terms &amp; long-doc chunking.</p></div>',
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            '<div class="feature-card"><h4>3. Private &amp; Exportable</h4>'
            '<p>Saved notes stay strictly private to your account and export to TXT, DOCX &amp; PDF.</p></div>',
            unsafe_allow_html=True,
        )

    _, center, _ = st.columns([1, 2, 1])
    with center:
        with st.container(border=True):
            tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

            with tab_login:
                with st.form("login_form"):
                    identifier = st.text_input("Username or Email", placeholder="e.g., ali_student")
                    password = st.text_input("Password", type="password", placeholder="Enter your password")
                    if st.form_submit_button("Log In", type="primary", use_container_width=True):
                        res = login_user(identifier, password, db_path=DB_PATH)
                        if res["ok"]:
                            st.session_state["user"] = res["user"]
                            st.rerun()
                        else:
                            st.error(res["message"])

            with tab_signup:
                with st.form("signup_form"):
                    username = st.text_input("Username", placeholder="At least 3 characters")
                    email = st.text_input("Email Address", placeholder="student@university.edu")
                    password = st.text_input("Password", type="password", placeholder="At least 6 characters")
                    confirm = st.text_input("Confirm Password", type="password", placeholder="Re-enter password")
                    if st.form_submit_button("Create Free Account", type="primary", use_container_width=True):
                        if password != confirm:
                            st.error("Passwords do not match. Please try again.")
                        else:
                            res = signup_user(username, email, password, db_path=DB_PATH)
                            if res["ok"]:
                                st.session_state["user"] = res["user"]
                                st.success("Account created! Opening your workspace...")
                                st.rerun()
                            else:
                                st.error(res["message"])

        st.caption("Want to preview quickly without typing?")
        if st.button("Continue with Demo Student Account", use_container_width=True):
            signup_user("demo_student", "demo@student.edu", "demo1234", db_path=DB_PATH)
            res = login_user("demo_student", "demo1234", db_path=DB_PATH)
            if res["ok"]:
                st.session_state["user"] = res["user"]
                st.rerun()

    render_limitations_notice()


def render_sidebar(user: dict) -> int:
    initial = html.escape((user["username"][:1] or "U").upper())
    saved_count = len(get_user_summaries(user["id"], db_path=DB_PATH))
    with st.sidebar:
        st.markdown("### 👤 Account")
        with st.container(border=True):
            st.markdown(
                f'<div class="avatar-row">'
                f'<div class="avatar-circle">{initial}</div>'
                f'<div><strong>{html.escape(user["username"])}</strong><br/>'
                f'<span style="font-size:0.8rem; color:#78716C;">{html.escape(user["email"])}</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Saved Notes: **{saved_count}**")

        if st.button("Log Out", use_container_width=True):
            for key in ("user", "extracted", "result"):
                st.session_state[key] = None
            st.session_state["doc_title"] = ""
            st.session_state["saved_current"] = False
            st.rerun()

        st.divider()
        st.markdown("### ⚙️ Long-Doc Setting")
        chunk_size = st.slider(
            "Chunk Size (words)",
            min_value=200,
            max_value=600,
            value=350,
            step=50,
            help="Documents longer than this word count are split into chunks and combined.",
        )

        st.divider()
        st.markdown("### 📄 Supported Files")
        st.markdown(
            "- **PDF** (`.pdf`) — text-based PDFs\n"
            "- **Word** (`.docx`) — paragraphs & tables\n"
            "- **Plain Text** (`.txt`) — UTF-8 / Latin-1\n"
            f"- Max file size: **{MAX_UPLOAD_MB} MB**"
        )
    return chunk_size


def render_summarizer_tab(user: dict, chunk_size: int) -> None:
    st.markdown('<span class="step-badge">STEP 1</span>', unsafe_allow_html=True)
    st.subheader("Add Your Lecture Notes or Document")

    input_mode = st.radio(
        "Choose how to provide text:",
        options=["Upload File (PDF, DOCX, TXT)", "Paste Text", "Try a Built-in Sample"],
        horizontal=True,
        label_visibility="collapsed",
    )

    extracted = None
    auto_title = ""
    source_type = "pasted_text"

    with st.container(border=True):
        if input_mode == "Upload File (PDF, DOCX, TXT)":
            st.caption("Upload a **PDF, DOCX, or TXT** file. Page breaks and extra spaces are cleaned automatically.")
            uploaded = st.file_uploader("Drop your file here or click Browse", type=None)
            if uploaded is not None:
                size_mb = len(uploaded.getvalue()) / (1024 * 1024)
                if size_mb > MAX_UPLOAD_MB:
                    st.error(f"File is too large ({size_mb:.1f} MB). Please upload a file under {MAX_UPLOAD_MB} MB.")
                else:
                    source_type = f"file:{uploaded.name}"
                    auto_title = Path(uploaded.name).stem.replace("_", " ").title()
                    with st.spinner(f"Reading and cleaning '{uploaded.name}'..."):
                        extracted = extract_text_from_bytes(uploaded.getvalue(), uploaded.name, chunk_size=chunk_size)
                    if not extracted["ok"]:
                        st.error(f"**File Error:** {extracted['error']}")
                        extracted = None

        elif input_mode == "Paste Text":
            pasted = st.text_area(
                "Paste your lecture notes, article, or study material:",
                height=190,
                placeholder="Paste your text here (at least 2-3 sentences for a meaningful summary)...",
                key="pasted_input",
            )
            if pasted.strip():
                source_type = "pasted_text"
                auto_title = "Pasted Study Notes"
                extracted = preprocess_pasted_text(pasted, chunk_size=chunk_size)
                if not extracted["ok"]:
                    st.error(extracted["error"])
                    extracted = None

        else:
            sample_options = {
                "Short Lecture Notes (TXT)": "short_notes.txt",
                "Database Study Guide (2-Page PDF)": "study_guide.pdf",
                "Operating Systems Lecture (DOCX + Table)": "os_lecture.docx",
                "Deep Learning & Transformers (Long Chunked TXT)": "long_lecture.txt",
                "Test Edge Case: Empty File (empty.txt)": "empty.txt",
                "Test Edge Case: Corrupted PDF (corrupted.pdf)": "corrupted.pdf",
                "Test Edge Case: Unsupported Format (unsupported.csv)": "unsupported.csv",
            }
            chosen_label = st.selectbox("Select a sample document to test:", list(sample_options.keys()))
            sample_file = SAMPLES_DIR / sample_options[chosen_label]
            if sample_file.exists():
                source_type = f"sample:{sample_file.name}"
                auto_title = chosen_label.split("(")[0].strip()
                with st.spinner(f"Loading sample '{sample_file.name}'..."):
                    extracted = extract_text_from_file(sample_file, chunk_size=chunk_size)
                if not extracted["ok"]:
                    st.error(f"**Handled File Error:** {extracted['error']}")
                    extracted = None
            else:
                st.warning("Sample folder `data/samples/` not found.")

    if extracted and extracted["ok"]:
        for warn in extracted["warnings"]:
            st.warning(warn)

        with st.expander("📄 Source Text Preview (Cleaned & Ready)", expanded=True):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Word Count", f"{extracted['word_count']:,}")
            m2.metric("Characters", f"{extracted['char_count']:,}")
            m3.metric("Pages / Blocks", extracted["pages_or_blocks"])
            m4.metric("Chunks Needed", extracted["estimated_chunks"])

            show_full = st.checkbox("Show full cleaned text", value=False)
            st.text_area(
                "Extracted Text",
                value=extracted["text"] if show_full else extracted["preview"],
                height=160 if not show_full else 260,
                disabled=True,
                label_visibility="collapsed",
            )

        st.markdown('<span class="step-badge">STEP 2</span>', unsafe_allow_html=True)
        st.subheader("Choose Summary Length & Style")

        with st.container(border=True):
            c_title, c_len, c_style = st.columns([2, 1.3, 1.3])
            with c_title:
                doc_title = st.text_input("Note Title", value=auto_title, placeholder="e.g., Lecture 5 - ML")
            with c_len:
                length_mode = st.selectbox(
                    "Summary Length",
                    options=["short", "medium", "long"],
                    index=1,
                    format_func=lambda x: {"short": "Short (Quick TLDR)", "medium": "Medium (Study Notes)", "long": "Long (Detailed)"}[x],
                )
            with c_style:
                style_mode = st.selectbox(
                    "Summary Style",
                    options=["structured", "bullets", "paragraph"],
                    index=0,
                    format_func=lambda x: {"structured": "Headings + Bullets", "bullets": "Bullet Points", "paragraph": "Study Paragraph"}[x],
                )

            generate_clicked = st.button("✨ Generate Study Summary", type="primary", use_container_width=True)

        if generate_clicked:
            try:
                with st.spinner("Analyzing text, applying chunking if needed, and extracting key points..."):
                    result = summarize_text(extracted["text"], length=length_mode, style=style_mode, chunk_size=chunk_size)
                st.session_state["extracted"] = extracted
                st.session_state["result"] = result
                st.session_state["doc_title"] = doc_title.strip() or auto_title or "Untitled Study Notes"
                st.session_state["source_type"] = source_type
                st.session_state["saved_current"] = False
            except Exception as exc:
                st.error(f"Could not generate summary: {exc}")

    if st.session_state["result"]:
        res = st.session_state["result"]
        title = st.session_state["doc_title"]
        file_stem = safe_filename(title)

        st.divider()
        st.markdown('<span class="step-badge">STEP 3</span>', unsafe_allow_html=True)
        st.subheader(f"Study Summary: {title}")

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Original Words", f"{res['original_word_count']:,}")
        s2.metric("Summary Words", f"{res['summary_word_count']:,}")
        s3.metric("Shorter By", f"{max(0, int((1 - res['compression_ratio']) * 100))}%")
        s4.metric("Chunks Used", res["chunks_used"])

        col_left, col_right = st.columns([3, 2], gap="medium")
        with col_left:
            with st.container(border=True):
                st.markdown("#### 📋 Generated Summary")
                st.markdown(res["summary"])
        with col_right:
            with st.container(border=True):
                st.markdown("#### 🔑 Highlighted Key Terms")
                render_key_term_pills(res["key_terms"])
                st.divider()
                st.markdown("#### ⭐ Important Key Points")
                for idx, point in enumerate(res["key_points"], start=1):
                    st.markdown(f"**{idx}.** {point}")

        with st.container(border=True):
            st.markdown("#### 💾 Save & Export Your Study Notes")
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                if st.session_state["saved_current"]:
                    st.button("✅ Saved to History", disabled=True, use_container_width=True)
                elif st.button("💾 Save to My History", type="primary", use_container_width=True):
                    save_user_summary(
                        user_id=user["id"],
                        title=title,
                        source_type=st.session_state["source_type"],
                        source_text=st.session_state["extracted"]["text"],
                        summary_result=res,
                        db_path=DB_PATH,
                    )
                    st.session_state["saved_current"] = True
                    st.toast("Summary saved to your private history!", icon="✅")
                    st.rerun()
            with b2:
                st.download_button("⬇️ Export TXT", data=export_to_txt_bytes(title, res), file_name=f"{file_stem}_summary.txt", mime="text/plain", use_container_width=True)
            with b3:
                st.download_button("⬇️ Export DOCX", data=export_to_docx_bytes(title, res), file_name=f"{file_stem}_summary.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True)
            with b4:
                st.download_button("⬇️ Export PDF", data=export_to_pdf_bytes(title, res), file_name=f"{file_stem}_summary.pdf", mime="application/pdf", use_container_width=True)

        render_limitations_notice(res["limitations_notice"])


def render_history_tab(user: dict) -> None:
    st.subheader(f"🗂️ {user['username']}'s Private Saved Notes")
    st.caption("Only summaries saved under your account appear here. Other users cannot view or delete them.")

    saved_items = get_user_summaries(user["id"], db_path=DB_PATH)
    if not saved_items:
        st.info("You haven't saved any summaries yet. Create one in the **New Summary** tab and click **Save to My History**.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Saved Notes", len(saved_items))
    k2.metric("Total Source Words", f"{sum(i['original_word_count'] for i in saved_items):,}")
    k3.metric("Total Summary Words", f"{sum(i['summary_word_count'] for i in saved_items):,}")

    query = st.text_input("🔍 Search your saved notes by title or keyword:", placeholder="Type a topic or term...")
    q = query.strip().lower()
    filtered = [
        item for item in saved_items
        if not q or q in item["title"].lower() or q in item["summary"].lower() or any(q in t.lower() for t in item["key_terms"])
    ]
    if not filtered:
        st.warning(f"No saved notes matched '{query}'.")
        return

    for item in filtered:
        file_stem = safe_filename(item["title"])
        header = f"📄 {item['title']}  —  {item['length'].title()} ({item['style'].title()})  |  {item['created_at']}"
        with st.expander(header):
            st.caption(
                f"Source: `{item['source_type']}`  •  "
                f"Words: **{item['original_word_count']:,} → {item['summary_word_count']:,}**  •  "
                f"Chunks: **{item['chunks_used']}**"
            )
            col_s, col_k = st.columns([3, 2])
            with col_s:
                st.markdown("##### Summary")
                st.markdown(item["summary"])
            with col_k:
                st.markdown("##### Key Terms")
                render_key_term_pills(item["key_terms"])
                if item["key_points"]:
                    st.markdown("##### Key Points")
                    for pt in item["key_points"][:4]:
                        st.markdown(f"- {pt}")

            st.divider()
            ec1, ec2, ec3, ec4 = st.columns(4)
            with ec1:
                st.download_button("⬇️ TXT", data=export_to_txt_bytes(item["title"], item), file_name=f"{file_stem}_{item['id']}.txt", mime="text/plain", key=f"hist_txt_{item['id']}", use_container_width=True)
            with ec2:
                st.download_button("⬇️ DOCX", data=export_to_docx_bytes(item["title"], item), file_name=f"{file_stem}_{item['id']}.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"hist_docx_{item['id']}", use_container_width=True)
            with ec3:
                st.download_button("⬇️ PDF", data=export_to_pdf_bytes(item["title"], item), file_name=f"{file_stem}_{item['id']}.pdf", mime="application/pdf", key=f"hist_pdf_{item['id']}", use_container_width=True)
            with ec4:
                if st.button("🗑️ Delete", key=f"hist_del_{item['id']}", use_container_width=True):
                    delete_user_summary(item["id"], user["id"], db_path=DB_PATH)
                    st.toast("Note deleted.", icon="🗑️")
                    st.rerun()


def render_help_tab() -> None:
    st.subheader("ℹ️ How This App Works")
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Text Extraction & Preprocessing")
            st.markdown(
                "- Supports **PDF**, **DOCX** (including tables), and **TXT**.\n"
                "- Automatically removes repeated spaces, form-feed page breaks (`\\f`), and page headers (`Page 1 of 4`).\n"
                "- Detects empty files, corrupted documents, and unsupported formats with clear error messages."
            )
    with c2:
        with st.container(border=True):
            st.markdown("#### Grounded AI Summarization")
            st.markdown(
                "- Uses **TF-IDF + TextRank + MMR** to select the most informative, non-redundant sentences.\n"
                "- Long documents are split into overlapping **sentence-aligned chunks**, summarized per chunk, and merged.\n"
                "- Preserves original facts without inventing unsupported claims."
            )
    with st.container(border=True):
        st.markdown("#### Known Limitations")
        st.markdown(
            "1. **Scanned/Image PDFs:** PDFs without selectable text require OCR before extraction.\n"
            "2. **Diagrams & Formulas:** Complex equations or charts inside PDFs may not convert cleanly to plain text.\n"
            "3. **Extractive Transitions:** Sentences come verbatim from your document for factual accuracy, so transitions may feel slightly less smooth.\n"
            "4. **Study Verification:** Always double-check exam formulas, dates, and definitions against the original notes."
        )


def main() -> None:
    apply_clean_style()
    init_session_state()

    if st.session_state["user"] is None:
        render_auth_page()
        return

    user = st.session_state["user"]
    chunk_size = render_sidebar(user)

    st.markdown(
        """
        <div class="hero-box">
            <div>
                <h1>📚 AI Notes Summarizer</h1>
                <p>Upload a PDF, DOCX, or TXT document (or paste notes) to generate clean study summaries, key terms, and exportable notes.</p>
            </div>
            <div class="hero-tag">STUDY WORKSPACE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_new, tab_history, tab_help = st.tabs([
        "📝 New Summary",
        "🗂️ My Private History",
        "ℹ️ Guide & Limitations",
    ])
    with tab_new:
        render_summarizer_tab(user, chunk_size)
    with tab_history:
        render_history_tab(user)
    with tab_help:
        render_help_tab()


main()
