"""
AI Notes Summarizer - Simple, Clean & User-Friendly Streamlit App
=================================================================
Covers:
  - Part 2: Clean UI/UX Document Workspace (Upload / Paste, Preview, Summary, Key Terms, Export)
  - Part 3: Secure Login / Signup / Logout & Private User History (SQLite + PBKDF2)
  - Part 4: PDF, DOCX, and TXT Upload with Preprocessing, Validation & Error States
  - Part 5 & 6: Configurable Length/Style, Chunking for Long Docs, Export (TXT/DOCX/PDF), Limitations

Run with:
  streamlit run app.py
  (or directly: python3 app.py)
"""

import html
import re
import subprocess
import sys
from pathlib import Path

import streamlit as st
from streamlit import runtime

# Auto-launch Streamlit if the user clicks "Run Python File" directly in VS Code
if __name__ == "__main__" and not runtime.exists():
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

from summarizer_core import (
    LIMITATIONS_NOTICE,
    delete_user_summary,
    export_to_docx_bytes,
    export_to_pdf_bytes,
    export_to_txt_bytes,
    extract_text_from_bytes,
    extract_text_from_file,
    get_user_summaries,
    init_db,
    login_user,
    preprocess_pasted_text,
    save_user_summary,
    signup_user,
    summarize_text,
)

# ---------------------------------------------------------------------------
# App Configuration & Setup
# ---------------------------------------------------------------------------
DB_PATH = "ai_notes.db"
SAMPLES_DIR = Path("data/samples")
MAX_UPLOAD_MB = 15

init_db(DB_PATH)

st.set_page_config(
    page_title="AI Notes Summarizer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_clean_style() -> None:
    """Apply minimal, clean CSS for neat spacing, badges, and readable cards."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .hero-box {
            background: linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 100%);
            border: 1px solid #DBEAFE;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .hero-box h1 {
            margin: 0;
            font-size: 1.85rem;
            color: #0F172A;
        }
        .hero-box p {
            margin: 0.35rem 0 0 0;
            color: #475569;
            font-size: 0.98rem;
        }
        .step-badge {
            display: inline-block;
            background: #2563EB;
            color: #FFFFFF;
            font-weight: 600;
            font-size: 0.78rem;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
            letter-spacing: 0.02em;
        }
        .term-pill {
            display: inline-block;
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.24rem 0.72rem;
            margin: 0.2rem 0.3rem 0.2rem 0;
            font-size: 0.85rem;
            font-weight: 500;
        }
        .notice-box {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            color: #78350F;
            font-size: 0.88rem;
            margin-top: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Keep all session variables in one clear place."""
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
    """Convert any document title into a safe download filename."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (title or "study_notes").strip()).strip("_")
    return (cleaned[:50] or "study_notes").lower()


def render_key_term_pills(terms: list[str]) -> None:
    """Render extracted key terms as neat blue pill badges."""
    if not terms:
        st.caption("No distinct key terms extracted.")
        return
    pills_html = "".join(
        f'<span class="term-pill">{html.escape(term)}</span>' for term in terms
    )
    st.markdown(pills_html, unsafe_allow_html=True)


def render_limitations_notice(text: str = LIMITATIONS_NOTICE) -> None:
    """Display the factuality & limitations notice clearly."""
    st.markdown(
        f'<div class="notice-box"><strong>Note:</strong> {html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PART 3: LOGIN & SIGNUP SCREEN
# ---------------------------------------------------------------------------
def render_auth_page() -> None:
    """Simple, clean authentication screen with Sign In & Create Account tabs."""
    st.markdown(
        """
        <div class="hero-box" style="text-align:center;">
            <h1>📚 AI Notes Summarizer</h1>
            <p>Upload lecture notes (PDF, DOCX, TXT) or paste text to generate clear, structured study notes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick feature highlights
    f1, f2, f3 = st.columns(3)
    with f1:
        st.info("**1. Upload or Paste**\nSupports PDF, DOCX & TXT with clean text preprocessing.")
    with f2:
        st.info("**2. Smart Study Notes**\nShort / Medium / Long summaries, key terms & long-doc chunking.")
    with f3:
        st.info("**3. Private & Exportable**\nYour saved notes stay private and export to TXT, DOCX & PDF.")

    _, center, _ = st.columns([1, 2, 1])
    with center:
        with st.container(border=True):
            tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

            with tab_login:
                with st.form("login_form"):
                    identifier = st.text_input("Username or Email", placeholder="e.g., ali_student")
                    password = st.text_input("Password", type="password", placeholder="Enter your password")
                    submitted = st.form_submit_button("Log In", type="primary", use_container_width=True)
                    if submitted:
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
                    registered = st.form_submit_button("Create Free Account", type="primary", use_container_width=True)
                    if registered:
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

        # Optional 1-click demo helper for quick testing/presentation
        st.caption("Want to preview quickly without typing?")
        if st.button("Continue with Demo Student Account", use_container_width=True):
            signup_user("demo_student", "demo@student.edu", "demo1234", db_path=DB_PATH)
            res = login_user("demo_student", "demo1234", db_path=DB_PATH)
            if res["ok"]:
                st.session_state["user"] = res["user"]
                st.rerun()

    render_limitations_notice()


# ---------------------------------------------------------------------------
# SIDEBAR: USER PROFILE & QUICK INFO
# ---------------------------------------------------------------------------
def render_sidebar(user: dict) -> int:
    """Render clean sidebar with user account info, logout, and chunk setting."""
    with st.sidebar:
        st.markdown("### 👤 Account")
        with st.container(border=True):
            st.write(f"**{user['username']}**")
            st.caption(user["email"])
            saved_count = len(get_user_summaries(user["id"], db_path=DB_PATH))
            st.caption(f"Saved Notes: **{saved_count}**")

        if st.button("Log Out", use_container_width=True):
            for key in ("user", "extracted", "result", "doc_title", "saved_current"):
                st.session_state[key] = None if key in ("user", "extracted", "result") else ""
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
            help="Documents longer than this word count are automatically split into chunks and combined.",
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


# ---------------------------------------------------------------------------
# PART 2, 4, 5 & 6: NEW SUMMARY WORKSPACE TAB
# ---------------------------------------------------------------------------
def render_summarizer_tab(user: dict, chunk_size: int) -> None:
    """Clean 3-step workspace: (1) Input & Preview, (2) Settings, (3) Summary & Export."""

    # ==================== STEP 1: INPUT & PREPROCESSING ====================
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
            uploaded = st.file_uploader(
                "Drop your file here or click Browse",
                type=None,  # Keep None so unsupported formats show our clear custom error message
            )
            if uploaded is not None:
                size_mb = len(uploaded.getvalue()) / (1024 * 1024)
                if size_mb > MAX_UPLOAD_MB:
                    st.error(f"File is too large ({size_mb:.1f} MB). Please upload a file under {MAX_UPLOAD_MB} MB.")
                else:
                    source_type = f"file:{uploaded.name}"
                    auto_title = Path(uploaded.name).stem.replace("_", " ").title()
                    with st.spinner(f"Reading and cleaning '{uploaded.name}'..."):
                        extracted = extract_text_from_bytes(
                            uploaded.getvalue(),
                            uploaded.name,
                            chunk_size=chunk_size,
                        )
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
            # Built-in sample selector so anyone can test valid + edge-case files in 1 click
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

    # Show Source Text Preview & Preprocessing Stats when extraction succeeds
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
            preview_content = extracted["text"] if show_full else extracted["preview"]
            st.text_area(
                "Extracted Text",
                value=preview_content,
                height=160 if not show_full else 260,
                disabled=True,
                label_visibility="collapsed",
            )

        # ==================== STEP 2: SUMMARY OPTIONS ====================
        st.markdown('<span class="step-badge">STEP 2</span>', unsafe_allow_html=True)
        st.subheader("Choose Summary Length & Style")

        with st.container(border=True):
            c_title, c_len, c_style = st.columns([2, 1.3, 1.3])
            with c_title:
                doc_title = st.text_input(
                    "Note Title",
                    value=auto_title,
                    placeholder="e.g., Lecture 5 - Machine Learning",
                )
            with c_len:
                length_mode = st.selectbox(
                    "Summary Length",
                    options=["short", "medium", "long"],
                    index=1,
                    format_func=lambda x: {
                        "short": "Short (Quick TLDR)",
                        "medium": "Medium (Study Notes)",
                        "long": "Long (Detailed)",
                    }[x],
                )
            with c_style:
                style_mode = st.selectbox(
                    "Summary Style",
                    options=["structured", "bullets", "paragraph"],
                    index=0,
                    format_func=lambda x: {
                        "structured": "Headings + Bullets",
                        "bullets": "Bullet Points",
                        "paragraph": "Study Paragraph",
                    }[x],
                )

            generate_clicked = st.button(
                "✨ Generate Study Summary",
                type="primary",
                use_container_width=True,
            )

        if generate_clicked:
            try:
                with st.spinner("Analyzing text, applying chunking if needed, and extracting key points..."):
                    result = summarize_text(
                        extracted["text"],
                        length=length_mode,
                        style=style_mode,
                        chunk_size=chunk_size,
                    )
                st.session_state["extracted"] = extracted
                st.session_state["result"] = result
                st.session_state["doc_title"] = doc_title.strip() or auto_title or "Untitled Study Notes"
                st.session_state["source_type"] = source_type
                st.session_state["saved_current"] = False
            except Exception as exc:
                st.error(f"Could not generate summary: {exc}")

    # ==================== STEP 3: SUMMARY, KEY POINTS & EXPORT ====================
    if st.session_state["result"]:
        res = st.session_state["result"]
        title = st.session_state["doc_title"]
        file_stem = safe_filename(title)

        st.divider()
        st.markdown('<span class="step-badge">STEP 3</span>', unsafe_allow_html=True)
        st.subheader(f"Study Summary: {title}")

        # Quick Metrics Bar
        s1, s2, s3, s4 = st.columns(4)
        reduction_pct = max(0, int((1 - res["compression_ratio"]) * 100))
        s1.metric("Original Words", f"{res['original_word_count']:,}")
        s2.metric("Summary Words", f"{res['summary_word_count']:,}")
        s3.metric("Shorter By", f"{reduction_pct}%")
        s4.metric("Chunks Used", res["chunks_used"])

        # Side-by-Side Summary & Key Information Cards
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

        # Save & Export Action Bar
        with st.container(border=True):
            st.markdown("#### 💾 Save & Export Your Study Notes")
            b1, b2, b3, b4 = st.columns(4)

            with b1:
                if st.session_state["saved_current"]:
                    st.button("✅ Saved to History", disabled=True, use_container_width=True)
                else:
                    if st.button("💾 Save to My History", type="primary", use_container_width=True):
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
                st.download_button(
                    "⬇️ Export TXT",
                    data=export_to_txt_bytes(title, res),
                    file_name=f"{file_stem}_summary.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with b3:
                st.download_button(
                    "⬇️ Export DOCX",
                    data=export_to_docx_bytes(title, res),
                    file_name=f"{file_stem}_summary.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
            with b4:
                st.download_button(
                    "⬇️ Export PDF",
                    data=export_to_pdf_bytes(title, res),
                    file_name=f"{file_stem}_summary.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

        render_limitations_notice(res["limitations_notice"])


# ---------------------------------------------------------------------------
# PART 3: PRIVATE USER HISTORY TAB
# ---------------------------------------------------------------------------
def render_history_tab(user: dict) -> None:
    """Private dashboard showing ONLY summaries belonging to the logged-in user."""
    st.subheader(f"🗂️ {user['username']}'s Private Saved Notes")
    st.caption("Only summaries saved under your account appear here. Other users cannot view or delete them.")

    saved_items = get_user_summaries(user["id"], db_path=DB_PATH)

    if not saved_items:
        st.info("You haven't saved any summaries yet. Create one in the **New Summary** tab and click **Save to My History**.")
        return

    # Simple dashboard stats + search box
    total_orig = sum(item["original_word_count"] for item in saved_items)
    total_sum = sum(item["summary_word_count"] for item in saved_items)

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Saved Notes", len(saved_items))
    k2.metric("Total Source Words", f"{total_orig:,}")
    k3.metric("Total Summary Words", f"{total_sum:,}")

    query = st.text_input("🔍 Search your saved notes by title or keyword:", placeholder="Type a topic or term...")
    if query.strip():
        q = query.strip().lower()
        filtered = [
            item for item in saved_items
            if q in item["title"].lower()
            or q in item["summary"].lower()
            or any(q in t.lower() for t in item["key_terms"])
        ]
    else:
        filtered = saved_items

    if not filtered:
        st.warning(f"No saved notes matched '{query}'.")
        return

    for item in filtered:
        file_stem = safe_filename(item["title"])
        header = (
            f"📄 {item['title']}  —  {item['length'].title()} ({item['style'].title()})  |  "
            f"{item['created_at']}"
        )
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
                st.download_button(
                    "⬇️ TXT",
                    data=export_to_txt_bytes(item["title"], item),
                    file_name=f"{file_stem}_{item['id']}.txt",
                    mime="text/plain",
                    key=f"hist_txt_{item['id']}",
                    use_container_width=True,
                )
            with ec2:
                st.download_button(
                    "⬇️ DOCX",
                    data=export_to_docx_bytes(item["title"], item),
                    file_name=f"{file_stem}_{item['id']}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    key=f"hist_docx_{item['id']}",
                    use_container_width=True,
                )
            with ec3:
                st.download_button(
                    "⬇️ PDF",
                    data=export_to_pdf_bytes(item["title"], item),
                    file_name=f"{file_stem}_{item['id']}.pdf",
                    mime="application/pdf",
                    key=f"hist_pdf_{item['id']}",
                    use_container_width=True,
                )
            with ec4:
                if st.button("🗑️ Delete", key=f"hist_del_{item['id']}", use_container_width=True):
                    delete_user_summary(item["id"], user["id"], db_path=DB_PATH)
                    st.toast("Note deleted.", icon="🗑️")
                    st.rerun()


# ---------------------------------------------------------------------------
# HELP & LIMITATIONS TAB
# ---------------------------------------------------------------------------
def render_help_tab() -> None:
    """Clear, concise guide to how the AI Notes Summarizer works."""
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
            "3. **Extractive Transitions:** Because sentences come verbatim from your document for factual accuracy, transitions can be slightly less smooth than human rewrites.\n"
            "4. **Study Verification:** Always double-check exam formulas, dates, and definitions against the original notes."
        )


# ---------------------------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------------------------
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
            <h1>📚 AI Notes Summarizer</h1>
            <p>Upload a PDF, DOCX, or TXT document (or paste notes) to generate clean study summaries, key terms, and exportable notes.</p>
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
