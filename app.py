"""
Folio Studio — Editorial AI Study Desk & Notes Synthesizer
==========================================================
A distinctive, standalone Streamlit workspace that turns long lecture PDFs,
DOCX packets, and study notes into Cornell-style study sheets, interactive
revision flashcards, highlighted source readers, and exportable handouts.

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
import math
import re
import secrets
import sqlite3
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from streamlit import runtime

# Auto-launch Streamlit when executed directly (e.g., VS Code Run button)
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
WORDS_PER_MINUTE = 200  # Average academic reading speed

LIMITATIONS_NOTICE = (
    "Factuality & Grounding Notice: Folio Studio uses extractive NLP "
    "(TF-IDF + TextRank + MMR Map-Reduce chunking) so every line stays strictly "
    "grounded in your uploaded document without fabricating facts. Scanned/image-only "
    "PDFs need OCR, and mathematical equations or diagrams may not transfer cleanly "
    "into plain text. Always cross-check critical exam details against the original source."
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
# 1. SECURE AUTHENTICATION & PRIVATE VAULT (SQLite + PBKDF2-SHA256)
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
            "message": "Scholar account created.",
            "user": {"id": user_id, "username": username, "email": email},
        }
    except sqlite3.IntegrityError:
        return {"ok": False, "message": "That username or email is already registered."}


def login_user(username_or_email: str, password: str, db_path: str = DB_PATH) -> Dict[str, Any]:
    init_db(db_path)
    identifier = username_or_email.strip()
    if not identifier or not password:
        return {"ok": False, "message": "Please enter both your username/email and password."}

    with _get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, email, password_hash FROM users WHERE username = ? OR email = ?",
            (identifier, identifier.lower()),
        ).fetchone()

    if row is None or not verify_password(password, row["password_hash"]):
        return {"ok": False, "message": "Incorrect username/email or password."}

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
    clean_title = title.strip() or f"Study Folio ({now})"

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
            "compression_ratio": round(r["summary_word_count"] / max(1, r["word_count"]), 3),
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


def get_text_preview(text: str, max_chars: int = 700) -> str:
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
        warnings.append("Very short document (<25 words); summary will closely mirror your original text.")
    if word_count > chunk_size:
        warnings.append(
            f"Long study document ({word_count:,} words) detected — automatic Map-Reduce chunking "
            f"(~{estimated_chunks} chunks) will preserve key concepts from start to finish."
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
        return {"ok": False, "error": "Input text is empty. Paste lecture notes or upload a PDF/DOCX/TXT document."}

    word_count = len(cleaned.split())
    estimated_chunks = max(1, (word_count + chunk_size - 1) // chunk_size)
    warnings = []
    if word_count < 25:
        warnings.append("Very short input (<25 words); summary will closely mirror the source.")
    if word_count > chunk_size:
        warnings.append(
            f"Long notes ({word_count:,} words) detected — automatic chunking (~{estimated_chunks} chunks) will be applied."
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
# 3. GROUNDED AI SUMMARIZATION, CHUNK MAP & FLASHCARD SYNTHESIS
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

    # Cornell Study Sheet (default structured style)
    if len(selected_sentences) <= 2:
        lines = ["### Core Thesis", selected_sentences[0]]
        if len(selected_sentences) == 2:
            lines.extend(["", "### Key Exam Takeaway", f"- {selected_sentences[1]}"])
        return "\n".join(lines)

    overview = selected_sentences[0]
    rest = selected_sentences[1:]
    split_at = max(1, (len(rest) + 1) // 2)
    sections = [
        "### Core Thesis",
        overview,
        "",
        "### Main Concepts & Mechanics",
        *[f"- {s}" for s in rest[:split_at]],
    ]
    if rest[split_at:]:
        sections.extend([
            "",
            "### Exam & Revision Takeaways",
            *[f"- {s}" for s in rest[split_at:]],
        ])
    return "\n".join(sections)


def build_flashcards(key_terms: List[str], sentences: List[str], max_cards: int = 5) -> List[Dict[str, str]]:
    """Build grounded revision Q&A cards pairing each key term with its best source explanation."""
    cards: List[Dict[str, str]] = []
    used_sents = set()

    for term in key_terms:
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        for sent in sentences:
            if sent not in used_sents and pattern.search(sent):
                cards.append({
                    "cue": f"What do your notes say about '{term.title()}'?",
                    "term": term,
                    "answer": sent,
                })
                used_sents.add(sent)
                break
        if len(cards) >= max_cards:
            break

    # Fill any remaining cards with top key points if fewer term matches existed
    idx = 1
    for sent in sentences:
        if len(cards) >= max_cards:
            break
        if sent not in used_sents:
            cards.append({
                "cue": f"Key Concept Check #{idx}",
                "term": "Core Idea",
                "answer": sent,
            })
            used_sents.add(sent)
            idx += 1

    return cards


def summarize_text(
    text: str,
    length: str = "medium",
    style: str = "cornell",
    chunk_size: int = 350,
    top_k_terms: int = 8,
    top_k_points: int = 5,
) -> Dict[str, Any]:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Cannot summarize empty text.")

    length = length.lower() if length.lower() in LENGTH_CONFIG else "medium"
    style = style.lower() if style.lower() in {"cornell", "bullets", "paragraph", "flashcards"} else "cornell"
    cfg = LENGTH_CONFIG[length]

    all_sentences = split_sentences(cleaned)
    orig_word_count = len(cleaned.split())
    chunks = chunk_text(cleaned, max_words=chunk_size, overlap_words=40)

    chunk_breakdown: List[Dict[str, Any]] = []
    if len(chunks) > 1:
        working_sentences: List[str] = []
        seen = set()
        for ch_idx, ch in enumerate(chunks, start=1):
            ch_sents = split_sentences(ch)
            ch_scores, ch_sim = _score_sentences_textrank(ch_sents)
            k_chunk = max(2, min(4, int(round(len(ch_sents) * 0.35))))
            picked = [ch_sents[i] for i in _select_sentences_mmr(ch_sents, ch_scores, ch_sim, k=k_chunk)]
            chunk_breakdown.append({
                "chunk_num": ch_idx,
                "words": len(ch.split()),
                "sentences": len(ch_sents),
                "picked": len(picked),
            })
            for sent in picked:
                if sent not in seen:
                    seen.add(sent)
                    working_sentences.append(sent)
    else:
        working_sentences = all_sentences
        chunk_breakdown.append({
            "chunk_num": 1,
            "words": orig_word_count,
            "sentences": len(all_sentences),
            "picked": min(cfg["max_sents"], len(all_sentences)),
        })

    scores, sim_matrix = _score_sentences_textrank(working_sentences)
    target_k = max(cfg["min_sents"], min(cfg["max_sents"], int(round(len(all_sentences) * cfg["ratio"]))))
    target_k = min(target_k, len(working_sentences))

    selected_sentences = [working_sentences[i] for i in _select_sentences_mmr(working_sentences, scores, sim_matrix, k=target_k)]
    key_points = [working_sentences[i] for i in _select_sentences_mmr(working_sentences, scores, sim_matrix, k=min(top_k_points, len(working_sentences)))]
    key_terms = extract_key_terms(cleaned, top_k=top_k_terms)
    flashcards = build_flashcards(key_terms, all_sentences, max_cards=5)

    # Track how well selected sentences cover Start / Middle / End of the original document
    selected_set = set(selected_sentences)
    chunk_hits = []
    for ch_idx, ch in enumerate(chunks, start=1):
        hits = sum(1 for s in selected_set if s in ch)
        chunk_hits.append({"chunk": ch_idx, "words": len(ch.split()), "selected_count": hits})

    plain_summary = " ".join(selected_sentences)
    summary_word_count = len(plain_summary.split())
    fmt_style = "cornell" if style == "flashcards" else style

    return {
        "summary": _format_summary(selected_sentences, style=fmt_style),
        "plain_summary": plain_summary,
        "selected_sentences": selected_sentences,
        "key_terms": key_terms,
        "key_points": key_points,
        "flashcards": flashcards,
        "chunk_map": chunk_hits,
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
        "FOLIO STUDIO — EDITORIAL STUDY NOTES",
        "=" * 58,
        f"Title  : {title}",
        f"Length : {res['length'].title()} | Blueprint: {res['style'].title()}",
        f"Words  : {res['original_word_count']} -> {res['summary_word_count']} | Chunks: {res['chunks_used']}",
        "",
        "SYNTHESIZED STUDY NOTES",
        "-" * 58,
        res["summary"],
        "",
        "KEY VOCABULARY & TERMS",
        "-" * 58,
        ", ".join(res["key_terms"]) if res["key_terms"] else "None",
        "",
        "KEY REVISION POINTS",
        "-" * 58,
        *[f"* {pt}" for pt in res["key_points"]],
        "",
        "FACTUALITY & LIMITATIONS NOTICE",
        "-" * 58,
        res.get("limitations_notice", LIMITATIONS_NOTICE),
    ]
    return "\n".join(lines).encode("utf-8")


def export_to_docx_bytes(title: str, res: Dict[str, Any]) -> bytes:
    doc = DocxDocument()
    doc.add_heading(title or "Folio Studio Study Notes", level=1)
    doc.add_paragraph(
        f"Length: {res['length'].title()}  |  Blueprint: {res['style'].title()}  |  "
        f"Words: {res['original_word_count']} -> {res['summary_word_count']}  |  Chunks: {res['chunks_used']}"
    )
    doc.add_heading("Synthesized Study Notes", level=2)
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
    doc.add_heading("Key Revision Points", level=2)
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

    write_block("FOLIO STUDIO — STUDY SHEET", height=6, style="B", size=9)
    write_block(title or "Folio Studio Study Notes", height=9, style="B", size=16)
    pdf.ln(2)
    write_block(
        f"Length: {res['length'].title()} | Blueprint: {res['style'].title()} | "
        f"Words: {res['original_word_count']} -> {res['summary_word_count']} | Chunks: {res['chunks_used']}",
        height=6, style="I", size=10,
    )
    pdf.ln(4)
    write_block("Synthesized Study Notes", height=8, style="B", size=13)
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
    write_block("Key Revision Points", height=8, style="B", size=13)
    for pt in res["key_points"]:
        write_block(f"  - {pt}", height=6, style="", size=10)
    pdf.ln(4)
    write_block("Factuality & Limitations Notice", height=7, style="B", size=11)
    write_block(res.get("limitations_notice", LIMITATIONS_NOTICE), height=5, style="I", size=9)
    return bytes(pdf.output())


# ===========================================================================
# 5. FOLIO STUDIO — EDITORIAL DESIGN & VISUAL HELPERS
# ===========================================================================
init_db(DB_PATH)

st.set_page_config(
    page_title="Folio Studio · Editorial AI Study Desk",
    page_icon="🪶",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_editorial_theme() -> None:
    """Custom Editorial Atelier theme: Warm Ivory Paper, Deep Pine Ink & Terracotta Highlights."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.8rem;
            max-width: 1240px;
        }
        /* Editorial Masthead */
        .folio-masthead {
            background: #1B4D3E;
            color: #FBF9F4;
            border-radius: 16px;
            padding: 1.35rem 1.75rem;
            margin-bottom: 1.25rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 8px 24px rgba(27, 77, 62, 0.12);
        }
        .folio-brand-title {
            font-family: Georgia, "Iowan Old Style", "Times New Roman", serif;
            font-size: 1.95rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0;
            color: #FBF9F4;
        }
        .folio-brand-sub {
            font-size: 0.92rem;
            color: #D7E7E0;
            margin: 0.25rem 0 0 0;
        }
        .folio-edition-pill {
            background: rgba(251, 249, 244, 0.14);
            border: 1px solid rgba(251, 249, 244, 0.28);
            color: #FBF9F4;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            white-space: nowrap;
        }
        /* Section Kickers */
        .kicker {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #C25E2E;
            margin-bottom: 0.2rem;
        }
        .serif-heading {
            font-family: Georgia, "Iowan Old Style", serif;
            font-size: 1.38rem;
            font-weight: 700;
            color: #1C1917;
            margin: 0 0 0.6rem 0;
        }
        /* Reading Time Saved Banner */
        .time-saved-banner {
            background: linear-gradient(90deg, #EEF5F1 0%, #FDF6EC 100%);
            border: 1px solid #D5E3DC;
            border-left: 5px solid #1B4D3E;
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            margin: 0.75rem 0 1rem 0;
            display: flex;
            flex-wrap: wrap;
            gap: 1.2rem;
            align-items: center;
            justify-content: space-between;
        }
        .time-saved-main {
            font-family: Georgia, serif;
            font-size: 1.05rem;
            color: #1B4D3E;
            font-weight: 700;
        }
        .time-saved-sub {
            font-size: 0.85rem;
            color: #57534E;
        }
        /* Highlighted Source Reader Box */
        .reader-paper {
            background: #FFFDF8;
            border: 1px solid #E5DFD3;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            max-height: 290px;
            overflow-y: auto;
            font-size: 0.92rem;
            line-height: 1.65;
            color: #292524;
            white-space: pre-wrap;
        }
        .reader-paper mark {
            background: #FDE68A;
            color: #7C2D12;
            padding: 0.05rem 0.28rem;
            border-radius: 4px;
            font-weight: 600;
        }
        /* Concept Term Chips */
        .folio-chip {
            display: inline-block;
            background: #F4EFE6;
            color: #1B4D3E;
            border: 1px solid #D6CFC1;
            border-radius: 8px;
            padding: 0.24rem 0.68rem;
            margin: 0.2rem 0.28rem 0.2rem 0;
            font-size: 0.83rem;
            font-weight: 600;
        }
        .folio-chip-accent {
            background: #FDF0E8;
            color: #9A3412;
            border-color: #F3C6AE;
        }
        /* Visual Chunk Coverage Strip */
        .chunk-strip {
            display: flex;
            gap: 0.45rem;
            flex-wrap: wrap;
            margin-top: 0.4rem;
        }
        .chunk-tile {
            flex: 1;
            min-width: 115px;
            background: #F8F5EE;
            border: 1px solid #E2DACB;
            border-radius: 10px;
            padding: 0.5rem 0.7rem;
        }
        .chunk-tile-active {
            background: #EDF5F1;
            border-color: #88B8A7;
        }
        .chunk-title {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #1B4D3E;
        }
        .chunk-meta {
            font-size: 0.8rem;
            color: #57534E;
            margin-top: 0.15rem;
        }
        /* Editorial Cornell Card */
        .cornell-sheet {
            background: #FFFFFF;
            border: 1px solid #E5DFD3;
            border-top: 4px solid #1B4D3E;
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
        }
        /* Auth Showcase Card */
        .auth-showcase {
            background: #1B4D3E;
            color: #FBF9F4;
            border-radius: 16px;
            padding: 2rem 1.8rem;
            height: 100%;
            box-shadow: 0 12px 28px rgba(27, 77, 62, 0.15);
        }
        .auth-sample-card {
            background: #FBF9F4;
            color: #1C1917;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-top: 1.15rem;
            border-left: 4px solid #C25E2E;
        }
        /* Limitations Callout */
        .folio-notice {
            background: #FDF7EC;
            border: 1px solid #ECD8B1;
            border-left: 4px solid #C25E2E;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            color: #5C3A14;
            font-size: 0.86rem;
            margin-top: 0.9rem;
        }
        /* Scholar Monogram Avatar */
        .avatar-badge {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: #1B4D3E;
            color: #FBF9F4;
            font-family: Georgia, serif;
            font-weight: 700;
            font-size: 1.15rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-right: 0.65rem;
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
        "active_nav": "Study Desk",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val
    # Apply programmatic navigation BEFORE sidebar radio widget is created
    if "pending_nav" in st.session_state:
        st.session_state["active_nav"] = st.session_state.pop("pending_nav")


def safe_filename(title: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (title or "folio_study_notes").strip()).strip("_")
    return (cleaned[:50] or "folio_study_notes").lower()


def reading_minutes(word_count: int) -> float:
    return max(0.5, round(word_count / WORDS_PER_MINUTE, 1))


def highlight_terms_html(text: str, terms: List[str]) -> str:
    """Safely escape text and wrap extracted key terms in warm highlighter <mark> tags."""
    safe = html.escape(text)
    if not terms:
        return safe
    # Sort longest terms first so bigrams match before unigrams
    ordered = sorted({t.strip() for t in terms if len(t.strip()) >= 3}, key=len, reverse=True)
    if not ordered:
        return safe
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in ordered) + r")\b", re.IGNORECASE)
    return pattern.sub(r"<mark>\1</mark>", safe)


def render_concept_chips(terms: List[str], accent_top: int = 3) -> None:
    if not terms:
        st.caption("No distinct key concepts extracted yet.")
        return
    parts = []
    for idx, t in enumerate(terms):
        cls = "folio-chip folio-chip-accent" if idx < accent_top else "folio-chip"
        parts.append(f'<span class="{cls}">{html.escape(t)}</span>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_chunk_map(chunk_map: List[Dict[str, Any]]) -> None:
    if not chunk_map:
        return
    tiles = []
    for item in chunk_map:
        active = "chunk-tile chunk-tile-active" if item["selected_count"] > 0 else "chunk-tile"
        tiles.append(
            f'<div class="{active}">'
            f'<div class="chunk-title">Chunk {item["chunk"]}</div>'
            f'<div class="chunk-meta">{item["words"]} words · {item["selected_count"]} key line(s)</div>'
            f'</div>'
        )
    st.markdown(f'<div class="chunk-strip">{"".join(tiles)}</div>', unsafe_allow_html=True)


def render_limitations_notice(text: str = LIMITATIONS_NOTICE) -> None:
    st.markdown(
        f'<div class="folio-notice"><strong>Editorial Grounding &amp; Limitations:</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


# ===========================================================================
# 6. AUTHENTICATION DOOR (SPLIT EDITORIAL DESIGN)
# ===========================================================================
def render_auth_page() -> None:
    col_showcase, col_form = st.columns([1.2, 1], gap="large")

    with col_showcase:
        st.markdown(
            """
            <div class="auth-showcase">
                <div style="font-size:0.76rem; letter-spacing:0.14em; text-transform:uppercase; color:#B9D8CC; font-weight:700;">
                    🪶 Academic Study Atelier
                </div>
                <h1 style="font-family:Georgia, serif; font-size:2.25rem; margin:0.4rem 0 0.6rem 0; color:#FBF9F4; line-height:1.15;">
                    Folio Studio
                </h1>
                <p style="color:#E3EFEA; font-size:0.98rem; line-height:1.6; margin-bottom:1.1rem;">
                    Transform dense PDF lectures, Word packets, and research readings into
                    <strong>Cornell-style study sheets</strong>, <strong>highlighted source readers</strong>,
                    and <strong>interactive revision flashcards</strong> — grounded 100% in your notes.
                </p>
                <div class="auth-sample-card">
                    <div style="font-size:0.72rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; color:#C25E2E;">
                        Live Study Preview · 80% Time Saved
                    </div>
                    <div style="font-family:Georgia, serif; font-size:1.05rem; font-weight:700; margin:0.25rem 0 0.4rem 0;">
                        CS-301 · Deep Learning &amp; Transformers
                    </div>
                    <div style="font-size:0.86rem; color:#44403C; line-height:1.5;">
                        • <strong>Core Thesis:</strong> Self-attention replaces sequential RNNs with parallel token context.<br/>
                        • <strong>Chunk Map:</strong> 3 chunks processed · Full start-to-end lecture coverage.<br/>
                        • <strong>Export Ready:</strong> Clean TXT, Word DOCX &amp; Printable PDF.
                    </div>
                </div>
                <div style="margin-top:1.15rem; font-size:0.82rem; color:#C9DFD6;">
                    🔒 Salted PBKDF2-SHA256 Auth · Private Per-Student Study Vault · Zero Hallucinations
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_form:
        st.markdown('<div class="kicker">Scholar Access</div>', unsafe_allow_html=True)
        st.markdown('<div class="serif-heading">Enter Your Private Study Desk</div>', unsafe_allow_html=True)

        with st.container(border=True):
            tab_login, tab_signup = st.tabs(["Sign In", "Create Scholar Account"])

            with tab_login:
                with st.form("login_form"):
                    identifier = st.text_input("Username or Email", placeholder="e.g., asim123")
                    password = st.text_input("Password", type="password", placeholder="Enter your password")
                    if st.form_submit_button("Open My Study Desk →", type="primary", use_container_width=True):
                        res = login_user(identifier, password, db_path=DB_PATH)
                        if res["ok"]:
                            st.session_state["user"] = res["user"]
                            st.rerun()
                        else:
                            st.error(res["message"])

            with tab_signup:
                with st.form("signup_form"):
                    username = st.text_input("Choose Username", placeholder="At least 3 characters")
                    email = st.text_input("University / Personal Email", placeholder="student@university.edu")
                    password = st.text_input("Create Password", type="password", placeholder="At least 6 characters")
                    confirm = st.text_input("Confirm Password", type="password", placeholder="Repeat password")
                    if st.form_submit_button("Create Private Vault", type="primary", use_container_width=True):
                        if password != confirm:
                            st.error("Passwords do not match.")
                        else:
                            res = signup_user(username, email, password, db_path=DB_PATH)
                            if res["ok"]:
                                st.session_state["user"] = res["user"]
                                st.rerun()
                            else:
                                st.error(res["message"])

        st.caption("Evaluating or presenting live? Open a ready-made guest desk in one click:")
        if st.button("✨ Try Demo Scholar Desk", use_container_width=True):
            signup_user("demo_student", "demo@student.edu", "demo1234", db_path=DB_PATH)
            res = login_user("demo_student", "demo1234", db_path=DB_PATH)
            if res["ok"]:
                st.session_state["user"] = res["user"]
                st.rerun()

        render_limitations_notice()


# ===========================================================================
# 7. SIDEBAR: SCHOLAR CARD, NAVIGATION & STUDIO CONTROLS
# ===========================================================================
def render_sidebar(user: dict) -> Tuple[str, int]:
    saved_items = get_user_summaries(user["id"], db_path=DB_PATH)
    mins_saved = sum(
        max(0.0, (i["original_word_count"] - i["summary_word_count"]) / WORDS_PER_MINUTE)
        for i in saved_items
    )
    initial = html.escape((user["username"][:1] or "S").upper())

    with st.sidebar:
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; padding:0.5rem 0 0.75rem 0;">
                <div class="avatar-badge">{initial}</div>
                <div>
                    <div style="font-weight:700; color:#1C1917; font-size:0.98rem;">{html.escape(user['username'])}</div>
                    <div style="font-size:0.78rem; color:#78716C;">{html.escape(user['email'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick Private Telemetry
        m1, m2 = st.columns(2)
        m1.metric("Saved Folios", len(saved_items))
        m2.metric("Mins Saved", f"{mins_saved:.1f}")

        st.divider()
        nav = st.radio(
            "Workspace",
            options=["Study Desk", "My Study Vault", "How It Works"],
            key="active_nav",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("##### 📐 Chunking Control")
        chunk_size = st.slider(
            "Long-Doc Chunk Size (words)",
            min_value=200,
            max_value=600,
            value=320,
            step=40,
            help="Documents longer than this size are automatically split into chunks (Map-Reduce).",
        )

        st.markdown("##### 📎 Accepted Uploads")
        st.caption(f"PDF · DOCX (with tables) · TXT\nMax size: {MAX_UPLOAD_MB} MB")

        st.divider()
        if st.button("Sign Out", use_container_width=True):
            for key in ("user", "extracted", "result"):
                st.session_state[key] = None
            st.session_state["doc_title"] = ""
            st.session_state["saved_current"] = False
            st.session_state["pending_nav"] = "Study Desk"
            st.rerun()

    return nav, chunk_size


# ===========================================================================
# 8. MAIN VIEW A: EDITORIAL SPLIT-DESK STUDY STUDIO
# ===========================================================================
def render_study_desk(user: dict, chunk_size: int) -> None:
    col_source, col_studio = st.columns([1.05, 1.25], gap="large")

    extracted = None
    auto_title = ""
    source_type = "pasted_text"

    # ---------------- LEFT DESK: SOURCE DOCUMENT & HIGHLIGHTED READER ----------------
    with col_source:
        st.markdown('<div class="kicker">01 · Source Material</div>', unsafe_allow_html=True)
        st.markdown('<div class="serif-heading">Load Lecture or Notes</div>', unsafe_allow_html=True)

        source_mode = st.segmented_control(
            "Input Method",
            options=["Upload File", "Paste Notes", "Sample Library"],
            default="Upload File",
            label_visibility="collapsed",
        ) or "Upload File"

        with st.container(border=True):
            if source_mode == "Upload File":
                st.caption("Supports **PDF, DOCX, and TXT**. Whitespace, page headers & form-feed breaks are cleaned automatically.")
                uploaded = st.file_uploader("Drop a study file or browse", type=None)
                if uploaded is not None:
                    size_mb = len(uploaded.getvalue()) / (1024 * 1024)
                    if size_mb > MAX_UPLOAD_MB:
                        st.error(f"File exceeds {MAX_UPLOAD_MB} MB ({size_mb:.1f} MB). Please choose a smaller document.")
                    else:
                        source_type = f"file:{uploaded.name}"
                        auto_title = Path(uploaded.name).stem.replace("_", " ").title()
                        with st.spinner(f"Extracting & cleaning '{uploaded.name}'..."):
                            extracted = extract_text_from_bytes(uploaded.getvalue(), uploaded.name, chunk_size=chunk_size)
                        if not extracted["ok"]:
                            st.error(f"**Upload Blocked:** {extracted['error']}")
                            extracted = None

            elif source_mode == "Paste Notes":
                pasted = st.text_area(
                    "Paste lecture text or article excerpt:",
                    height=180,
                    placeholder="Paste paragraphs from your slides, textbook, or research article...",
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
                sample_catalog = {
                    "Deep Learning & Transformers (Long 4-Page TXT)": "long_lecture.txt",
                    "Database Normalization Guide (2-Page PDF)": "study_guide.pdf",
                    "Operating Systems Lecture (DOCX + Table)": "os_lecture.docx",
                    "Supervised Learning Basics (Short TXT)": "short_notes.txt",
                    "Edge Case · Empty Document (empty.txt)": "empty.txt",
                    "Edge Case · Corrupted PDF (corrupted.pdf)": "corrupted.pdf",
                    "Edge Case · Unsupported Format (unsupported.csv)": "unsupported.csv",
                }
                picked_sample = st.selectbox("Choose a curated document or edge-case test:", list(sample_catalog.keys()))
                sample_path = SAMPLES_DIR / sample_catalog[picked_sample]
                if sample_path.exists():
                    source_type = f"sample:{sample_path.name}"
                    auto_title = picked_sample.split("(")[0].replace("Edge Case · ", "").strip()
                    with st.spinner(f"Reading '{sample_path.name}'..."):
                        extracted = extract_text_from_file(sample_path, chunk_size=chunk_size)
                    if not extracted["ok"]:
                        st.error(f"**Handled File Error:** {extracted['error']}")
                        extracted = None
                else:
                    st.warning("Sample folder `data/samples/` not found.")

        # Cleaned Source Preview + Unique Live Key-Term Highlighter
        active_extract = extracted if (extracted and extracted["ok"]) else st.session_state["extracted"]
        if extracted and extracted["ok"]:
            for warn in extracted["warnings"]:
                st.warning(warn)

        if active_extract and active_extract.get("ok"):
            st.markdown('<div class="kicker" style="margin-top:0.8rem;">02 · Cleaned Source Reader</div>', unsafe_allow_html=True)
            sm1, sm2, sm3 = st.columns(3)
            sm1.metric("Words", f"{active_extract['word_count']:,}")
            sm2.metric("Read Time", f"{reading_minutes(active_extract['word_count'])} min")
            sm3.metric("Chunks", active_extract["estimated_chunks"])

            t_col1, t_col2 = st.columns(2)
            with t_col1:
                highlight_on = st.toggle("🖍️ Highlight Key Terms", value=True)
            with t_col2:
                full_view = st.toggle("Show Full Text", value=False)

            terms_for_mark = (
                st.session_state["result"]["key_terms"]
                if st.session_state["result"]
                else extract_key_terms(active_extract["text"], top_k=6)
            )
            display_text = active_extract["text"] if full_view else active_extract["preview"]
            reader_html = highlight_terms_html(display_text, terms_for_mark) if highlight_on else html.escape(display_text)
            st.markdown(f'<div class="reader-paper">{reader_html}</div>', unsafe_allow_html=True)

    # ---------------- RIGHT DESK: SYNTHESIS CONTROLS & STUDY FOLIO OUTPUT ----------------
    with col_studio:
        st.markdown('<div class="kicker">03 · Synthesis Blueprint</div>', unsafe_allow_html=True)
        st.markdown('<div class="serif-heading">Configure &amp; Synthesize</div>', unsafe_allow_html=True)

        with st.container(border=True):
            doc_title = st.text_input(
                "Study Sheet Title",
                value=auto_title or st.session_state["doc_title"] or "",
                placeholder="e.g., Week 7 — Neural Networks & Self-Attention",
            )
            opt1, opt2 = st.columns(2)
            with opt1:
                length_mode = st.selectbox(
                    "Summary Depth",
                    options=["short", "medium", "long"],
                    index=1,
                    format_func=lambda x: {
                        "short": "Short · Rapid TLDR (2-3 lines)",
                        "medium": "Medium · Balanced Study Sheet",
                        "long": "Long · Deep Exam Revision",
                    }[x],
                )
            with opt2:
                style_mode = st.selectbox(
                    "Study Blueprint",
                    options=["cornell", "bullets", "paragraph", "flashcards"],
                    index=0,
                    format_func=lambda x: {
                        "cornell": "Cornell Study Sheet (Headings)",
                        "bullets": "Executive Bullet Brief",
                        "paragraph": "Cohesive Study Paragraph",
                        "flashcards": "Interactive Revision Flashcards",
                    }[x],
                )

            ready_source = extracted if (extracted and extracted["ok"]) else None
            gen_disabled = ready_source is None
            if st.button(
                "🪶 Synthesize Study Folio",
                type="primary",
                use_container_width=True,
                disabled=gen_disabled,
            ):
                try:
                    with st.spinner("Distilling key concepts, mapping chunks & assembling study folio..."):
                        result = summarize_text(
                            ready_source["text"],
                            length=length_mode,
                            style=style_mode,
                            chunk_size=chunk_size,
                        )
                    st.session_state["extracted"] = ready_source
                    st.session_state["result"] = result
                    st.session_state["doc_title"] = doc_title.strip() or auto_title or "Untitled Study Folio"
                    st.session_state["source_type"] = source_type
                    st.session_state["saved_current"] = False
                    st.rerun()
                except Exception as exc:
                    st.error(f"Summarization error: {exc}")

            if gen_disabled:
                st.caption("Upload a PDF/DOCX/TXT file, paste text, or pick a sample on the left to activate synthesis.")

        # ---------------- GENERATED OUTPUT STUDIO ----------------
        if st.session_state["result"]:
            res = st.session_state["result"]
            title = st.session_state["doc_title"]
            file_stem = safe_filename(title)

            orig_min = reading_minutes(res["original_word_count"])
            sum_min = reading_minutes(res["summary_word_count"])
            saved_pct = max(0, int((1 - res["compression_ratio"]) * 100))

            # Editorial Reading-Time Saved Banner
            st.markdown(
                f"""
                <div class="time-saved-banner">
                    <div>
                        <div class="time-saved-main">⏱️ {orig_min} min read → {sum_min} min study sheet ({saved_pct}% distilled)</div>
                        <div class="time-saved-sub">{res['original_word_count']:,} source words → {res['summary_word_count']:,} summary words · {res['chunks_used']} chunk(s) analyzed</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Interactive Multi-View Output Tabs
            out_notes, out_cards, out_map = st.tabs([
                "📖 Study Sheet",
                "🃏 Revision Flashcards",
                "🗺️ Chunk & Coverage Map",
            ])

            with out_notes:
                with st.container(border=True):
                    st.markdown(f"#### {title}")
                    st.markdown(res["summary"])
                    st.divider()
                    st.markdown("##### 🏷️ Key Terms (Top 3 highlighted in terracotta)")
                    render_concept_chips(res["key_terms"], accent_top=3)
                    st.markdown("##### ⭐ Core Takeaways")
                    for idx, pt in enumerate(res["key_points"], start=1):
                        st.markdown(f"**{idx}.** {pt}")

            with out_cards:
                cards = res.get("flashcards") or build_flashcards(
                    res["key_terms"],
                    split_sentences(st.session_state["extracted"]["text"]) if st.session_state["extracted"] else res["key_points"],
                )
                st.caption("Click any question card to reveal the grounded explanation from your source notes.")
                for i, card in enumerate(cards, start=1):
                    with st.expander(f"Card {i} · {card['cue']}"):
                        st.markdown(f"**Grounded Answer:** {card['answer']}")
                        st.caption(f"Focus Concept: `{card['term']}`")

            with out_map:
                st.caption("Shows how your document was divided into sentence-aligned chunks and how many summary lines came from each section.")
                chunk_map = res.get("chunk_map") or [{"chunk": 1, "words": res["original_word_count"], "selected_count": len(res["key_points"])}]
                render_chunk_map(chunk_map)

            # Save & Export Toolbar
            st.markdown('<div class="kicker" style="margin-top:0.85rem;">04 · Save &amp; Export Handout</div>', unsafe_allow_html=True)
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                if st.session_state["saved_current"]:
                    st.button("✓ In Study Vault", disabled=True, use_container_width=True)
                elif st.button("Save to Vault", type="primary", use_container_width=True):
                    save_user_summary(
                        user_id=user["id"],
                        title=title,
                        source_type=st.session_state["source_type"],
                        source_text=st.session_state["extracted"]["text"] if st.session_state["extracted"] else res["plain_summary"],
                        summary_result=res,
                        db_path=DB_PATH,
                    )
                    st.session_state["saved_current"] = True
                    st.toast("Saved to your private Study Vault!", icon="🪶")
                    st.rerun()
            with b2:
                st.download_button("TXT", data=export_to_txt_bytes(title, res), file_name=f"{file_stem}.txt", mime="text/plain", use_container_width=True)
            with b3:
                st.download_button("DOCX", data=export_to_docx_bytes(title, res), file_name=f"{file_stem}.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", use_container_width=True)
            with b4:
                st.download_button("PDF", data=export_to_pdf_bytes(title, res), file_name=f"{file_stem}.pdf", mime="application/pdf", use_container_width=True)

            render_limitations_notice(res["limitations_notice"])


# ===========================================================================
# 9. MAIN VIEW B: PRIVATE STUDY VAULT (PERSONAL CONCEPT CLOUD & RE-OPEN)
# ===========================================================================
def render_study_vault(user: dict) -> None:
    st.markdown('<div class="kicker">Private Per-Student Archive</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="serif-heading">{html.escape(user["username"])}\'s Study Vault</div>', unsafe_allow_html=True)

    saved_items = get_user_summaries(user["id"], db_path=DB_PATH)
    if not saved_items:
        st.info("Your private Study Vault is empty. Synthesize a document on the **Study Desk** and click **Save to Vault**.")
        return

    total_orig = sum(i["original_word_count"] for i in saved_items)
    total_sum = sum(i["summary_word_count"] for i in saved_items)
    total_saved_mins = max(0.0, (total_orig - total_sum) / WORDS_PER_MINUTE)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Saved Folios", len(saved_items))
    k2.metric("Words Distilled", f"{total_orig:,}")
    k3.metric("Study Note Words", f"{total_sum:,}")
    k4.metric("Reading Time Saved", f"{total_saved_mins:.1f} min")

    # Unique Feature: Personal Concept Cloud across all saved notes!
    all_terms = Counter(t for item in saved_items for t in item["key_terms"])
    if all_terms:
        with st.container(border=True):
            st.markdown("##### 🌿 Your Top Study Concepts Across All Saved Notes")
            render_concept_chips([t for t, _ in all_terms.most_common(12)], accent_top=4)

    # Search & Filter bar
    fc1, fc2 = st.columns([2.5, 1])
    with fc1:
        query = st.text_input("Search vault by title, summary text, or concept:", placeholder="e.g., transformer, database, scheduling...")
    with fc2:
        len_filter = st.selectbox("Filter Length", ["All", "short", "medium", "long"])

    q = query.strip().lower()
    filtered = [
        item for item in saved_items
        if (len_filter == "All" or item["length"] == len_filter)
        and (not q or q in item["title"].lower() or q in item["summary"].lower() or any(q in t.lower() for t in item["key_terms"]))
    ]

    if not filtered:
        st.warning("No saved folios match your current search or filter.")
        return

    for item in filtered:
        file_stem = safe_filename(item["title"])
        header = f"🪶 {item['title']}  ·  {item['length'].title()} ({item['style'].title()})  ·  {item['created_at']}"
        with st.expander(header):
            st.caption(
                f"Source: `{item['source_type']}` · "
                f"**{item['original_word_count']:,} → {item['summary_word_count']:,} words** · "
                f"Chunks: **{item['chunks_used']}**"
            )
            c_left, c_right = st.columns([3, 2])
            with c_left:
                st.markdown(item["summary"])
            with c_right:
                st.markdown("##### Key Concepts")
                render_concept_chips(item["key_terms"], accent_top=2)
                if item["key_points"]:
                    st.markdown("##### Key Points")
                    for pt in item["key_points"][:3]:
                        st.markdown(f"- {pt}")

            st.divider()
            a1, a2, a3, a4, a5 = st.columns(5)
            with a1:
                if st.button("Open in Desk", key=f"open_{item['id']}", use_container_width=True):
                    st.session_state["extracted"] = preprocess_pasted_text(item["source_text"])
                    st.session_state["result"] = item
                    st.session_state["doc_title"] = item["title"]
                    st.session_state["source_type"] = item["source_type"]
                    st.session_state["saved_current"] = True
                    st.session_state["pending_nav"] = "Study Desk"
                    st.rerun()
            with a2:
                st.download_button("TXT", data=export_to_txt_bytes(item["title"], item), file_name=f"{file_stem}_{item['id']}.txt", mime="text/plain", key=f"v_txt_{item['id']}", use_container_width=True)
            with a3:
                st.download_button("DOCX", data=export_to_docx_bytes(item["title"], item), file_name=f"{file_stem}_{item['id']}.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"v_docx_{item['id']}", use_container_width=True)
            with a4:
                st.download_button("PDF", data=export_to_pdf_bytes(item["title"], item), file_name=f"{file_stem}_{item['id']}.pdf", mime="application/pdf", key=f"v_pdf_{item['id']}", use_container_width=True)
            with a5:
                if st.button("Delete", key=f"v_del_{item['id']}", use_container_width=True):
                    delete_user_summary(item["id"], user["id"], db_path=DB_PATH)
                    st.toast("Removed from Study Vault.")
                    st.rerun()


# ===========================================================================
# 10. MAIN VIEW C: HOW IT WORKS & LIMITATIONS
# ===========================================================================
def render_guide_view() -> None:
    st.markdown('<div class="kicker">Architecture &amp; Responsible Use</div>', unsafe_allow_html=True)
    st.markdown('<div class="serif-heading">Inside Folio Studio</div>', unsafe_allow_html=True)

    g1, g2, g3 = st.columns(3)
    with g1:
        with st.container(border=True):
            st.markdown("#### 1. Clean Extraction")
            st.markdown(
                "Reads **PDF** (`pypdf`), **DOCX** (`python-docx`, including tables), and **TXT**. "
                "Strips page breaks (`\\f`), `Page X of Y` footers, broken hyphens, and extra spaces while "
                "blocking empty, corrupted, or unsupported files gracefully."
            )
    with g2:
        with st.container(border=True):
            st.markdown("#### 2. Map-Reduce Synthesis")
            st.markdown(
                "Long documents are split along sentence boundaries into overlapping chunks. "
                "**TF-IDF + TextRank + MMR** selects the most informative, non-redundant lines from "
                "every section, then formats Cornell sheets, key terms, and grounded flashcards."
            )
    with g3:
        with st.container(border=True):
            st.markdown("#### 3. Private Vault & Export")
            st.markdown(
                "Passwords are protected with salted **PBKDF2-HMAC-SHA256** (120,000 iterations). "
                "Every SQLite query filters strictly by `user_id`, and every folio exports cleanly to "
                "**TXT, Word DOCX, and PDF**."
            )

    render_limitations_notice()


# ===========================================================================
# MAIN ENTRYPOINT
# ===========================================================================
def main() -> None:
    apply_editorial_theme()
    init_session_state()

    if st.session_state["user"] is None:
        render_auth_page()
        return

    user = st.session_state["user"]
    active_nav, chunk_size = render_sidebar(user)

    st.markdown(
        f"""
        <div class="folio-masthead">
            <div>
                <div class="folio-brand-title">🪶 Folio Studio</div>
                <div class="folio-brand-sub">Editorial AI Study Desk · Highlighted Source Reader · Grounded Cornell Notes &amp; Flashcards</div>
            </div>
            <div class="folio-edition-pill">{html.escape(active_nav)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_nav == "Study Desk":
        render_study_desk(user, chunk_size)
    elif active_nav == "My Study Vault":
        render_study_vault(user)
    else:
        render_guide_view()


main()
