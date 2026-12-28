"""
AI Notes Summarizer - Core Module (Simple Pattern)
==================================================
Clean, modular backend covering:
- Part 3: Secure Authentication & Private Per-User Storage (SQLite + PBKDF2)
- Part 4: Document Upload & Text Preprocessing (PDF, DOCX, TXT)
- Part 5: AI Summarization (TF-IDF + TextRank + MMR + Long-Doc Chunking) & Key Term Extraction
- Part 6: Reference Evaluation (ROUGE-1/2/L) & Export (TXT, DOCX, PDF)
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from docx import Document as DocxDocument
from fpdf import FPDF
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Constants & Limitations Notice
# ---------------------------------------------------------------------------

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


# ===========================================================================
# PART 3: SECURE AUTHENTICATION & PRIVATE USER STORAGE (SQLite)
# ===========================================================================

def _get_conn(db_path: str = "ai_notes.db") -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = "ai_notes.db") -> None:
    """Create users and summaries tables if they do not already exist."""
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
    """Hash a password securely using PBKDF2-HMAC-SHA256 with a random salt."""
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against its stored salted PBKDF2 hash in constant time."""
    if "$" not in stored_hash:
        return False
    salt, _ = stored_hash.split("$", 1)
    candidate = hash_password(password, salt=salt)
    return hmac.compare_digest(candidate, stored_hash)


def signup_user(
    username: str,
    email: str,
    password: str,
    db_path: str = "ai_notes.db",
) -> Dict[str, Any]:
    """Register a new user with input validation and salted password hashing."""
    init_db(db_path)
    username = username.strip()
    email = email.strip().lower()

    if len(username) < 3:
        return {"ok": False, "message": "Username must be at least 3 characters long."}
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return {"ok": False, "message": "Please enter a valid email address."}
    if len(password) < 6:
        return {"ok": False, "message": "Password must be at least 6 characters long."}

    pw_hash = hash_password(password)
    now = datetime.now().isoformat(timespec="seconds")

    try:
        with _get_conn(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email, pw_hash, now),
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


def login_user(
    username_or_email: str,
    password: str,
    db_path: str = "ai_notes.db",
) -> Dict[str, Any]:
    """Authenticate an existing user by username or email."""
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
    db_path: str = "ai_notes.db",
) -> int:
    """Save a generated summary strictly tied to the authenticated user's ID."""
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


def _row_to_summary_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "title": row["title"],
        "source_type": row["source_type"],
        "source_text": row["source_text"],
        "summary": row["summary_text"],
        "key_terms": json.loads(row["key_terms_json"]),
        "key_points": json.loads(row["key_points_json"]),
        "length": row["length_mode"],
        "style": row["style_mode"],
        "original_word_count": row["word_count"],
        "summary_word_count": row["summary_word_count"],
        "chunks_used": row["chunks_used"],
        "created_at": row["created_at"],
        "limitations_notice": LIMITATIONS_NOTICE,
    }


def get_user_summaries(user_id: int, db_path: str = "ai_notes.db") -> List[Dict[str, Any]]:
    """Return ONLY summaries belonging to user_id, newest first."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM summaries WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [_row_to_summary_dict(r) for r in rows]


def get_summary_by_id(
    summary_id: int,
    user_id: int,
    db_path: str = "ai_notes.db",
) -> Optional[Dict[str, Any]]:
    """Fetch a single summary ONLY if owned by user_id."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM summaries WHERE id = ? AND user_id = ?",
            (summary_id, user_id),
        ).fetchone()
    return _row_to_summary_dict(row) if row else None


def delete_user_summary(
    summary_id: int,
    user_id: int,
    db_path: str = "ai_notes.db",
) -> bool:
    """Delete a summary ONLY if owned by user_id. Returns True if deleted."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM summaries WHERE id = ? AND user_id = ?",
            (summary_id, user_id),
        )
        conn.commit()
        return cur.rowcount > 0


# ===========================================================================
# PART 4: DOCUMENT UPLOAD & TEXT PREPROCESSING (PDF, DOCX, TXT)
# ===========================================================================

def clean_text(raw_text: str) -> str:
    """
    Normalize extracted document text:
    - Standardize line endings and form-feed page breaks
    - Remove standalone page-number headers/footers (e.g., 'Page 2 of 10')
    - Rejoin hyphenated line wraps
    - Collapse repeated spaces and excessive blank lines
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Handle form-feed page breaks
    text = text.replace("\f", "\n\n")
    # Remove invisible control characters except newlines and tabs
    text = re.sub(r"[\x00-\x08\x0b\x0e-\x1f\x7f]", "", text)
    # Remove standalone page break markers / page numbers
    text = re.sub(r"(?im)^\s*(page\s+\d+(\s+of\s+\d+)?|-\s*\d+\s*-)\s*$", "", text)
    # Rejoin hyphenated word breaks across lines (e.g., "trans-\nformer" -> "transformer")
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    # Collapse repeated horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Trim whitespace around newlines
    text = re.sub(r" *\n *", "\n", text)
    # Collapse 3+ newlines into paragraph break
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_text_preview(text: str, max_chars: int = 600) -> str:
    """Return a clean preview snippet of extracted source text."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."


def extract_text_from_bytes(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 350,
) -> Dict[str, Any]:
    """Extract and preprocess text from uploaded PDF, DOCX, or TXT bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return {
            "ok": False,
            "error": f"Unsupported file format '{ext or 'unknown'}'. Please upload PDF, DOCX, or TXT.",
            "text": "",
            "preview": "",
            "word_count": 0,
            "char_count": 0,
            "pages_or_blocks": 0,
            "estimated_chunks": 0,
            "warnings": [],
        }

    if not file_bytes:
        return {
            "ok": False,
            "error": "The uploaded file is empty (0 bytes).",
            "text": "",
            "preview": "",
            "word_count": 0,
            "char_count": 0,
            "pages_or_blocks": 0,
            "estimated_chunks": 0,
            "warnings": [],
        }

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
            page_texts = []
            for idx, page in enumerate(reader.pages):
                extracted = page.extract_text() or ""
                if extracted.strip():
                    page_texts.append(extracted)
            raw_text = "\n\n".join(page_texts)
            if pages_or_blocks > 0 and not raw_text.strip():
                return {
                    "ok": False,
                    "error": "No selectable text found in PDF (it may be scanned/image-only).",
                    "text": "",
                    "preview": "",
                    "word_count": 0,
                    "char_count": 0,
                    "pages_or_blocks": pages_or_blocks,
                    "estimated_chunks": 0,
                    "warnings": warnings,
                }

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
        return {
            "ok": False,
            "error": f"Could not read '{filename}'. The file may be corrupted or malformed ({type(exc).__name__}).",
            "text": "",
            "preview": "",
            "word_count": 0,
            "char_count": 0,
            "pages_or_blocks": 0,
            "estimated_chunks": 0,
            "warnings": warnings,
        }

    cleaned = clean_text(raw_text)
    if not cleaned:
        return {
            "ok": False,
            "error": "Document contains no readable text after preprocessing.",
            "text": "",
            "preview": "",
            "word_count": 0,
            "char_count": 0,
            "pages_or_blocks": pages_or_blocks,
            "estimated_chunks": 0,
            "warnings": warnings,
        }

    words = cleaned.split()
    word_count = len(words)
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
    """Convenience wrapper to read and preprocess a local file path."""
    path = Path(file_path)
    if not path.exists():
        return {
            "ok": False,
            "error": f"File not found: {path}",
            "text": "",
            "preview": "",
            "word_count": 0,
            "char_count": 0,
            "pages_or_blocks": 0,
            "estimated_chunks": 0,
            "warnings": [],
        }
    return extract_text_from_bytes(path.read_bytes(), path.name, chunk_size=chunk_size)


def preprocess_pasted_text(raw_text: str, chunk_size: int = 350) -> Dict[str, Any]:
    """Preprocess directly pasted text into the same standard structure as file uploads."""
    cleaned = clean_text(raw_text)
    if not cleaned:
        return {
            "ok": False,
            "error": "Input text is empty. Please paste lecture notes or upload a document.",
            "text": "",
            "preview": "",
            "word_count": 0,
            "char_count": 0,
            "pages_or_blocks": 0,
            "estimated_chunks": 0,
            "warnings": [],
        }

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
# PART 5: AI SUMMARIZATION, CHUNKING & KEY INFORMATION EXTRACTION
# ===========================================================================

_ABBREV_PATTERN = re.compile(
    r"\b(Dr|Mr|Mrs|Ms|Prof|Sr|Jr|Fig|Eq|Sec|Vol|No|vs|etc|al|e\.g|i\.e)\.",
    re.IGNORECASE,
)


def split_sentences(text: str) -> List[str]:
    """Split text cleanly into sentences while protecting abbreviations and separating headings."""
    if not text or not text.strip():
        return []

    sentences: List[str] = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        # Skip short standalone title/section headers that have no terminal punctuation
        if len(block.split()) <= 12 and not re.search(r"[.!?]$", block) and "|" not in block:
            continue

        protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), block)
        raw_sents = re.split(r"(?<=[.!?])\s+", protected)
        for s in raw_sents:
            restored = s.replace("<DOT>", ".").strip()
            if len(restored.split()) >= 4:
                sentences.append(restored)

    if not sentences and text.strip():
        sentences = [re.sub(r"\s+", " ", text).strip()]
    return sentences


def chunk_text(text: str, max_words: int = 350, overlap_words: int = 40) -> List[str]:
    """Split a long document into clean sentence-aligned overlapping chunks."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    total_words = sum(len(s.split()) for s in sentences)
    if total_words <= max_words:
        return [" ".join(sentences)]

    chunks: List[str] = []
    current_chunk: List[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current_chunk and current_words + sent_words > max_words:
            chunks.append(" ".join(current_chunk))
            # Keep trailing overlap sentences for context continuity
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
    """
    Rank sentences using TF-IDF Cosine Similarity Graph + TextRank (PageRank).
    Returns (normalized_scores, tfidf_matrix).
    """
    n = len(sentences)
    if n == 0:
        return np.array([]), np.array([])
    if n == 1:
        return np.array([1.0]), np.array([[1.0]])

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        tfidf = vectorizer.fit_transform(sentences)
    except ValueError:
        # Fallback when all words are stopwords
        return np.ones(n) / n, np.eye(n)

    sim_matrix = cosine_similarity(tfidf)
    np.fill_diagonal(sim_matrix, 0.0)

    # Row-normalize transition probabilities
    row_sums = sim_matrix.sum(axis=1, keepdims=True)
    transition = np.divide(
        sim_matrix,
        row_sums,
        out=np.full_like(sim_matrix, 1.0 / n),
        where=row_sums != 0,
    )

    # Iterative TextRank power method
    damping = 0.85
    scores = np.ones(n) / n
    for _ in range(30):
        scores = (1 - damping) / n + damping * transition.T.dot(scores)

    # Gentle positional prior: opening/thesis sentences in notes often anchor the topic
    pos_bonus = np.linspace(1.12, 0.96, n)
    scores = scores * pos_bonus
    scores = scores / (scores.max() + 1e-12)
    return scores, sim_matrix


def _select_sentences_mmr(
    sentences: List[str],
    scores: np.ndarray,
    sim_matrix: np.ndarray,
    k: int,
    diversity_lambda: float = 0.72,
) -> List[int]:
    """
    Select top-k sentence indices using Maximal Marginal Relevance (MMR)
    to balance relevance with non-redundancy, preserving original reading order.
    """
    n = len(sentences)
    k = max(1, min(k, n))
    selected: List[int] = []
    remaining = set(range(n))

    while len(selected) < k and remaining:
        best_idx = None
        best_val = -1e9
        for idx in remaining:
            relevance = float(scores[idx])
            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(float(sim_matrix[idx, s]) for s in selected)
            mmr_score = diversity_lambda * relevance - (1.0 - diversity_lambda) * redundancy
            if mmr_score > best_val:
                best_val = mmr_score
                best_idx = idx
        if best_idx is None:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)

    return sorted(selected)


def extract_key_terms(text: str, top_k: int = 8) -> List[str]:
    """Extract top domain key terms and bigrams using TF-IDF weighting."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    custom_stops = list(ENGLISH_STOP_WORDS.union({
        "using", "used", "use", "also", "however", "therefore", "thus",
        "paper", "study", "results", "show", "shows", "shown", "based",
        "method", "methods", "approach", "different", "important", "example",
    }))

    vectorizer = TfidfVectorizer(
        stop_words=custom_stops,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b",
        max_features=200,
    )
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return []

    feature_names = vectorizer.get_feature_names_out()
    weights = np.asarray(matrix.sum(axis=0)).ravel()
    ranked_indices = np.argsort(weights)[::-1]

    selected_terms: List[str] = []
    for idx in ranked_indices:
        term = feature_names[idx].strip()
        # Avoid near-duplicate substrings (e.g., keeping "neural network" over bare "neural")
        if any(term in existing or existing in term for existing in selected_terms):
            continue
        selected_terms.append(term)
        if len(selected_terms) >= top_k:
            break
    return selected_terms


def _format_summary(selected_sentences: List[str], style: str) -> str:
    """Format selected sentences into Structured Headings, Bullet Points, or Study Paragraph."""
    if not selected_sentences:
        return ""

    style = style.lower()
    if style == "paragraph":
        return " ".join(selected_sentences)

    if style == "bullets":
        return "\n".join(f"- {s}" for s in selected_sentences)

    # Default: "structured" with study-friendly Markdown headings
    n = len(selected_sentences)
    if n <= 2:
        lines = ["### Overview", selected_sentences[0]]
        if n == 2:
            lines.extend(["", "### Key Takeaway", f"- {selected_sentences[1]}"])
        return "\n".join(lines)

    overview = selected_sentences[0]
    rest = selected_sentences[1:]
    split_at = max(1, (len(rest) + 1) // 2)
    core_points = rest[:split_at]
    detail_points = rest[split_at:]

    sections = [
        "### Overview",
        overview,
        "",
        "### Core Concepts & Findings",
        *[f"- {s}" for s in core_points],
    ]
    if detail_points:
        sections.extend([
            "",
            "### Additional Details & Takeaways",
            *[f"- {s}" for s in detail_points],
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
    """
    Generate a concise, factual study summary with key terms and key points.
    Automatically applies Map-Reduce chunking when documents exceed chunk_size words.
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Cannot summarize empty text.")

    length = length.lower() if length.lower() in LENGTH_CONFIG else "medium"
    style = style.lower() if style.lower() in {"structured", "bullets", "paragraph"} else "structured"
    cfg = LENGTH_CONFIG[length]

    all_sentences = split_sentences(cleaned)
    orig_word_count = len(cleaned.split())
    chunks = chunk_text(cleaned, max_words=chunk_size, overlap_words=40)

    # Map-Reduce Chunking for Long Documents
    if len(chunks) > 1:
        chunk_candidates: List[str] = []
        seen = set()
        for ch in chunks:
            ch_sents = split_sentences(ch)
            ch_scores, ch_sim = _score_sentences_textrank(ch_sents)
            k_chunk = max(2, min(4, int(round(len(ch_sents) * 0.35))))
            ch_indices = _select_sentences_mmr(ch_sents, ch_scores, ch_sim, k=k_chunk)
            for i in ch_indices:
                sent = ch_sents[i]
                if sent not in seen:
                    seen.add(sent)
                    chunk_candidates.append(sent)
        working_sentences = chunk_candidates
    else:
        working_sentences = all_sentences

    # Global Scoring & MMR Selection (Reduce phase)
    scores, sim_matrix = _score_sentences_textrank(working_sentences)
    target_k = int(round(len(all_sentences) * cfg["ratio"]))
    target_k = max(cfg["min_sents"], min(cfg["max_sents"], target_k))
    target_k = min(target_k, len(working_sentences))

    selected_indices = _select_sentences_mmr(working_sentences, scores, sim_matrix, k=target_k)
    selected_sentences = [working_sentences[i] for i in selected_indices]

    # Key points (top non-redundant sentences)
    kp_k = min(top_k_points, len(working_sentences))
    kp_indices = _select_sentences_mmr(working_sentences, scores, sim_matrix, k=kp_k)
    key_points = [working_sentences[i] for i in kp_indices]

    # Key terms
    key_terms = extract_key_terms(cleaned, top_k=top_k_terms)

    formatted_summary = _format_summary(selected_sentences, style=style)
    plain_summary = " ".join(selected_sentences)
    summary_word_count = len(plain_summary.split())
    compression_ratio = round(summary_word_count / max(1, orig_word_count), 3)

    return {
        "summary": formatted_summary,
        "plain_summary": plain_summary,
        "selected_sentences": selected_sentences,
        "key_terms": key_terms,
        "key_points": key_points,
        "length": length,
        "style": style,
        "original_word_count": orig_word_count,
        "summary_word_count": summary_word_count,
        "compression_ratio": compression_ratio,
        "chunks_used": len(chunks),
        "limitations_notice": LIMITATIONS_NOTICE,
    }


# ===========================================================================
# PART 6: QUALITY EVALUATION (ROUGE-1/2/L) & EXPORT (TXT, DOCX, PDF)
# ===========================================================================

def _tokenize_for_rouge(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngram_f1(hyp_tokens: List[str], ref_tokens: List[str], n: int) -> Tuple[float, float, float]:
    hyp_ngrams = Counter(tuple(hyp_tokens[i:i + n]) for i in range(max(0, len(hyp_tokens) - n + 1)))
    ref_ngrams = Counter(tuple(ref_tokens[i:i + n]) for i in range(max(0, len(ref_tokens) - n + 1)))
    if not hyp_ngrams or not ref_ngrams:
        return 0.0, 0.0, 0.0
    overlap = sum((hyp_ngrams & ref_ngrams).values())
    prec = overlap / sum(hyp_ngrams.values())
    rec = overlap / sum(ref_ngrams.values())
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def _lcs_length(a: List[str], b: List[str]) -> int:
    # Space-optimized DP for ROUGE-L
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def compute_rouge_scores(hypothesis: str, reference: str) -> Dict[str, float]:
    """Compute lightweight ROUGE-1, ROUGE-2, and ROUGE-L F1 & Recall scores."""
    hyp_tokens = _tokenize_for_rouge(hypothesis)
    ref_tokens = _tokenize_for_rouge(reference)
    if not hyp_tokens or not ref_tokens:
        return {
            "rouge1_f1": 0.0, "rouge1_recall": 0.0,
            "rouge2_f1": 0.0, "rougeL_f1": 0.0,
        }

    _, r1_rec, r1_f1 = _ngram_f1(hyp_tokens, ref_tokens, 1)
    _, _, r2_f1 = _ngram_f1(hyp_tokens, ref_tokens, 2)

    lcs = _lcs_length(hyp_tokens, ref_tokens)
    rl_prec = lcs / len(hyp_tokens)
    rl_rec = lcs / len(ref_tokens)
    rl_f1 = (2 * rl_prec * rl_rec / (rl_prec + rl_rec)) if (rl_prec + rl_rec) > 0 else 0.0

    return {
        "rouge1_f1": r1_f1,
        "rouge1_recall": r1_rec,
        "rouge2_f1": r2_f1,
        "rougeL_f1": round(rl_f1, 4),
    }


def _sanitize_for_pdf(text: str) -> str:
    """Replace common Unicode punctuation with Latin-1 safe equivalents for PDF core fonts."""
    replacements = {
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "--", "\u2022": "-", "\u2026": "...",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def export_to_txt_bytes(title: str, summary_result: Dict[str, Any]) -> bytes:
    """Export summary, key terms, key points, and limitations notice as UTF-8 TXT bytes."""
    lines = [
        f"AI NOTES SUMMARIZER - STUDY NOTES",
        "=" * 55,
        f"Title: {title}",
        f"Length: {summary_result['length'].title()} | Style: {summary_result['style'].title()}",
        (
            f"Original Words: {summary_result['original_word_count']} | "
            f"Summary Words: {summary_result['summary_word_count']} | "
            f"Chunks Used: {summary_result['chunks_used']}"
        ),
        "",
        "SUMMARY",
        "-" * 55,
        summary_result["summary"],
        "",
        "KEY TERMS",
        "-" * 55,
        ", ".join(summary_result["key_terms"]) if summary_result["key_terms"] else "None",
        "",
        "KEY POINTS",
        "-" * 55,
        *[f"* {pt}" for pt in summary_result["key_points"]],
        "",
        "NOTICE & LIMITATIONS",
        "-" * 55,
        summary_result.get("limitations_notice", LIMITATIONS_NOTICE),
    ]
    return "\n".join(lines).encode("utf-8")


def export_to_docx_bytes(title: str, summary_result: Dict[str, Any]) -> bytes:
    """Export structured study notes as a formatted DOCX Word document."""
    doc = DocxDocument()
    doc.add_heading(title or "AI Study Notes Summary", level=1)

    meta = (
        f"Length: {summary_result['length'].title()}  |  "
        f"Style: {summary_result['style'].title()}  |  "
        f"Words: {summary_result['original_word_count']} -> {summary_result['summary_word_count']}  |  "
        f"Chunks: {summary_result['chunks_used']}"
    )
    doc.add_paragraph(meta)

    doc.add_heading("Generated Summary", level=2)
    for line in summary_result["summary"].splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("### "):
            doc.add_heading(stripped[4:], level=3)
        elif stripped.startswith("- "):
            doc.add_paragraph(stripped[2:], style="List Bullet")
        else:
            doc.add_paragraph(stripped)

    doc.add_heading("Key Terms", level=2)
    doc.add_paragraph(", ".join(summary_result["key_terms"]) or "None")

    doc.add_heading("Key Points", level=2)
    for pt in summary_result["key_points"]:
        doc.add_paragraph(pt, style="List Bullet")

    doc.add_heading("Factuality & Limitations Notice", level=2)
    doc.add_paragraph(summary_result.get("limitations_notice", LIMITATIONS_NOTICE))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_to_pdf_bytes(title: str, summary_result: Dict[str, Any]) -> bytes:
    """Export structured study notes as a clean PDF document using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    epw = pdf.epw

    def write_block(text: str, height: float, style: str = "", size: int = 10) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(epw, height, _sanitize_for_pdf(text), new_x="LMARGIN", new_y="NEXT")

    # Title
    write_block(title or "AI Study Notes Summary", height=9, style="B", size=16)
    pdf.ln(2)

    # Metadata
    meta = (
        f"Length: {summary_result['length'].title()} | "
        f"Style: {summary_result['style'].title()} | "
        f"Words: {summary_result['original_word_count']} -> {summary_result['summary_word_count']} | "
        f"Chunks: {summary_result['chunks_used']}"
    )
    write_block(meta, height=6, style="I", size=10)
    pdf.ln(4)

    # Summary Section
    write_block("Generated Summary", height=8, style="B", size=13)
    pdf.ln(1)

    for line in summary_result["summary"].splitlines():
        stripped = line.strip()
        if not stripped:
            pdf.ln(2)
            continue
        if stripped.startswith("### "):
            write_block(stripped[4:], height=7, style="B", size=11)
        elif stripped.startswith("- "):
            write_block(f"  - {stripped[2:]}", height=6, style="", size=10)
        else:
            write_block(stripped, height=6, style="", size=10)

    pdf.ln(3)
    write_block("Key Terms", height=8, style="B", size=13)
    write_block(", ".join(summary_result["key_terms"]) or "None", height=6, style="", size=10)

    pdf.ln(3)
    write_block("Key Points", height=8, style="B", size=13)
    for pt in summary_result["key_points"]:
        write_block(f"  - {pt}", height=6, style="", size=10)

    pdf.ln(4)
    write_block("Factuality & Limitations Notice", height=7, style="B", size=11)
    write_block(summary_result.get("limitations_notice", LIMITATIONS_NOTICE), height=5, style="I", size=9)

    return bytes(pdf.output())


def export_summary_files(
    title: str,
    summary_result: Dict[str, Any],
    output_dir: str | Path = "exports",
    stem: str = "study_notes_summary",
) -> Dict[str, Path]:
    """Write TXT, DOCX, and PDF exports to output_dir and return their paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    txt_path = out / f"{stem}.txt"
    docx_path = out / f"{stem}.docx"
    pdf_path = out / f"{stem}.pdf"

    txt_path.write_bytes(export_to_txt_bytes(title, summary_result))
    docx_path.write_bytes(export_to_docx_bytes(title, summary_result))
    pdf_path.write_bytes(export_to_pdf_bytes(title, summary_result))

    return {"txt": txt_path, "docx": docx_path, "pdf": pdf_path}
