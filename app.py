"""
AI Notes Summarizer - Clean Web Workspace (Part 2 & Part 3)
Run with: streamlit run app.py  (or run directly with python3 app.py)
"""

import subprocess
import sys

import streamlit as st
from streamlit import runtime

if __name__ == "__main__" and not runtime.exists():
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

from summarizer_core import (
    LIMITATIONS_NOTICE,
    delete_user_summary,
    export_to_docx_bytes,
    export_to_pdf_bytes,
    export_to_txt_bytes,
    extract_text_from_bytes,
    get_user_summaries,
    init_db,
    login_user,
    preprocess_pasted_text,
    save_user_summary,
    signup_user,
    summarize_text,
)

DB_PATH = "ai_notes.db"
init_db(DB_PATH)

st.set_page_config(
    page_title="AI Notes Summarizer",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session Initialization
# ---------------------------------------------------------------------------
if "user" not in st.session_state:
    st.session_state["user"] = None
if "last_extract" not in st.session_state:
    st.session_state["last_extract"] = None
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_title" not in st.session_state:
    st.session_state["last_title"] = ""
if "last_source_type" not in st.session_state:
    st.session_state["last_source_type"] = "pasted_text"


# ---------------------------------------------------------------------------
# Part 3: Authentication Screen (Login / Signup)
# ---------------------------------------------------------------------------
def render_auth_page():
    st.title("📚 AI Notes Summarizer")
    st.caption(
        "Turn long lecture notes, research papers, and study documents into "
        "concise, structured study notes."
    )

    col_left, col_center, col_right = st.columns([1, 2, 1])
    with col_center:
        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            with st.form("login_form"):
                identifier = st.text_input("Username or Email")
                password = st.text_input("Password", type="password")
                submit = st.form_submit_button("Log In", use_container_width=True)
                if submit:
                    res = login_user(identifier, password, db_path=DB_PATH)
                    if res["ok"]:
                        st.session_state["user"] = res["user"]
                        st.success(res["message"])
                        st.rerun()
                    else:
                        st.error(res["message"])

        with tab_signup:
            with st.form("signup_form"):
                username = st.text_input("Username (min 3 characters)")
                email = st.text_input("Email Address")
                password = st.text_input("Password (min 6 characters)", type="password")
                confirm = st.text_input("Confirm Password", type="password")
                submit_reg = st.form_submit_button("Sign Up", use_container_width=True)
                if submit_reg:
                    if password != confirm:
                        st.error("Passwords do not match.")
                    else:
                        res = signup_user(username, email, password, db_path=DB_PATH)
                        if res["ok"]:
                            st.session_state["user"] = res["user"]
                            st.success("Account created! Loading your private workspace...")
                            st.rerun()
                        else:
                            st.error(res["message"])

    st.info(LIMITATIONS_NOTICE)


# ---------------------------------------------------------------------------
# Part 2: Main Authenticated Document Workspace & Private Dashboard
# ---------------------------------------------------------------------------
def render_workspace():
    user = st.session_state["user"]

    # Sidebar Controls & Profile
    with st.sidebar:
        st.header("👤 Student Account")
        st.write(f"**{user['username']}**")
        st.caption(user["email"])
        if st.button("Log Out", use_container_width=True):
            st.session_state["user"] = None
            st.session_state["last_extract"] = None
            st.session_state["last_result"] = None
            st.rerun()

        st.divider()
        st.subheader("Summary Settings")
        length_mode = st.selectbox(
            "Summary Length",
            options=["short", "medium", "long"],
            index=1,
            format_func=lambda x: {
                "short": "Short (Quick TLDR / 2-3 sentences)",
                "medium": "Medium (Balanced Study Notes)",
                "long": "Long (Detailed Revision Notes)",
            }[x],
        )
        style_mode = st.selectbox(
            "Summary Style",
            options=["structured", "bullets", "paragraph"],
            index=0,
            format_func=lambda x: {
                "structured": "Structured Headings + Bullets",
                "bullets": "Bullet Points",
                "paragraph": "Concise Study Paragraph",
            }[x],
        )
        chunk_size = st.slider(
            "Long-Doc Chunk Size (words)",
            min_value=200,
            max_value=600,
            value=350,
            step=50,
        )

    st.title("📚 AI Notes Summarizer Workspace")
    tab_new, tab_history = st.tabs(["📝 New Summary", "🗂️ My Private History"])

    # ---------------- TAB 1: NEW SUMMARY ----------------
    with tab_new:
        input_mode = st.radio(
            "Choose Input Method",
            options=["Upload Document (PDF / DOCX / TXT)", "Paste Study Text"],
            horizontal=True,
        )

        doc_title = st.text_input(
            "Document Title (optional)",
            placeholder="e.g., Week 4 - Neural Networks Lecture Notes",
        )

        extracted = None
        source_type = "pasted_text"

        if input_mode.startswith("Upload"):
            uploaded = st.file_uploader(
                "Upload a PDF, DOCX, or TXT document",
                type=None,  # Allow checking unsupported formats cleanly with custom error state
            )
            if uploaded is not None:
                source_type = f"file:{uploaded.name}"
                if not doc_title:
                    doc_title = uploaded.name
                with st.spinner("Extracting and preprocessing document text..."):
                    extracted = extract_text_from_bytes(
                        uploaded.getvalue(),
                        uploaded.name,
                        chunk_size=chunk_size,
                    )
                if not extracted["ok"]:
                    st.error(extracted["error"])
                    extracted = None
        else:
            pasted = st.text_area(
                "Paste lecture notes, article text, or study material:",
                height=200,
                placeholder="Paste your text here...",
            )
            if pasted.strip():
                extracted = preprocess_pasted_text(pasted, chunk_size=chunk_size)
                if not extracted["ok"]:
                    st.error(extracted["error"])
                    extracted = None

        if extracted and extracted["ok"]:
            for warn in extracted["warnings"]:
                st.warning(warn)

            with st.expander("📄 Source Text Preview (Cleaned)", expanded=True):
                m1, m2, m3 = st.columns(3)
                m1.metric("Word Count", f"{extracted['word_count']:,}")
                m2.metric("Pages / Blocks", extracted["pages_or_blocks"])
                m3.metric("Estimated Chunks", extracted["estimated_chunks"])
                st.text_area(
                    "Extracted Text Preview",
                    value=extracted["preview"],
                    height=150,
                    disabled=True,
                )

            if st.button("✨ Generate Study Summary", type="primary", use_container_width=True):
                try:
                    with st.spinner("Analyzing text, extracting key terms, and generating summary..."):
                        result = summarize_text(
                            extracted["text"],
                            length=length_mode,
                            style=style_mode,
                            chunk_size=chunk_size,
                        )
                    st.session_state["last_extract"] = extracted
                    st.session_state["last_result"] = result
                    st.session_state["last_title"] = doc_title or "Untitled Study Notes"
                    st.session_state["last_source_type"] = source_type
                except Exception as exc:
                    st.error(f"Summarization failed: {exc}")

        # Display Generated Summary & Key-Points Panels
        if st.session_state["last_result"]:
            res = st.session_state["last_result"]
            title = st.session_state["last_title"]

            st.divider()
            st.subheader(f"Study Notes: {title}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Original Words", f"{res['original_word_count']:,}")
            c2.metric("Summary Words", f"{res['summary_word_count']:,}")
            c3.metric("Compression", f"{int((1 - res['compression_ratio']) * 100)}% shorter")
            c4.metric("Chunks Processed", res["chunks_used"])

            col_summary, col_keys = st.columns([3, 2])
            with col_summary:
                st.markdown("#### 📋 Generated Summary")
                st.markdown(res["summary"])

            with col_keys:
                st.markdown("#### 🔑 Highlighted Key Terms")
                if res["key_terms"]:
                    tags_md = "  ".join(f"`{term}`" for term in res["key_terms"])
                    st.markdown(tags_md)
                else:
                    st.caption("No distinct key terms extracted.")

                st.markdown("#### ⭐ Important Points")
                for pt in res["key_points"]:
                    st.markdown(f"- {pt}")

            st.info(res["limitations_notice"])

            # Save & Export Controls
            st.markdown("#### 💾 Save & Export")
            b_save, b_txt, b_docx, b_pdf = st.columns(4)
            with b_save:
                if st.button("Save to My History", use_container_width=True):
                    new_id = save_user_summary(
                        user_id=user["id"],
                        title=title,
                        source_type=st.session_state["last_source_type"],
                        source_text=st.session_state["last_extract"]["text"],
                        summary_result=res,
                        db_path=DB_PATH,
                    )
                    st.success(f"Saved to your private history (ID #{new_id})!")
            with b_txt:
                st.download_button(
                    "Export TXT",
                    data=export_to_txt_bytes(title, res),
                    file_name="study_summary.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with b_docx:
                st.download_button(
                    "Export DOCX",
                    data=export_to_docx_bytes(title, res),
                    file_name="study_summary.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
            with b_pdf:
                st.download_button(
                    "Export PDF",
                    data=export_to_pdf_bytes(title, res),
                    file_name="study_summary.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

    # ---------------- TAB 2: PRIVATE USER HISTORY ----------------
    with tab_history:
        st.subheader(f"Private Saved Notes for {user['username']}")
        st.caption("Only summaries linked to your account are visible here.")

        saved_items = get_user_summaries(user["id"], db_path=DB_PATH)
        if not saved_items:
            st.info("No saved summaries yet. Generate a summary and click 'Save to My History'.")
        else:
            for item in saved_items:
                header = (
                    f"{item['title']}  |  {item['length'].title()} ({item['style']})  |  "
                    f"{item['created_at']}"
                )
                with st.expander(header):
                    st.caption(
                        f"Source: {item['source_type']} | "
                        f"Words: {item['original_word_count']} -> {item['summary_word_count']} | "
                        f"Chunks: {item['chunks_used']}"
                    )
                    st.markdown(item["summary"])
                    if item["key_terms"]:
                        st.markdown(
                            "**Key Terms:** " + "  ".join(f"`{t}`" for t in item["key_terms"])
                        )
                    st.caption(item["limitations_notice"])

                    ec1, ec2, ec3, ec4 = st.columns(4)
                    with ec1:
                        st.download_button(
                            "TXT",
                            data=export_to_txt_bytes(item["title"], item),
                            file_name=f"summary_{item['id']}.txt",
                            mime="text/plain",
                            key=f"txt_{item['id']}",
                            use_container_width=True,
                        )
                    with ec2:
                        st.download_button(
                            "DOCX",
                            data=export_to_docx_bytes(item["title"], item),
                            file_name=f"summary_{item['id']}.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            key=f"docx_{item['id']}",
                            use_container_width=True,
                        )
                    with ec3:
                        st.download_button(
                            "PDF",
                            data=export_to_pdf_bytes(item["title"], item),
                            file_name=f"summary_{item['id']}.pdf",
                            mime="application/pdf",
                            key=f"pdf_{item['id']}",
                            use_container_width=True,
                        )
                    with ec4:
                        if st.button("Delete", key=f"del_{item['id']}", use_container_width=True):
                            delete_user_summary(item["id"], user["id"], db_path=DB_PATH)
                            st.rerun()


if st.session_state["user"] is None:
    render_auth_page()
else:
    render_workspace()
