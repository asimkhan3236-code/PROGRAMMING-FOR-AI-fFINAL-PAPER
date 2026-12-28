# AI Notes Summarizer

An end-to-end **AI Notes Summarizer** built in a clean, simple Python & Jupyter Notebook pattern for students who need concise, structured study notes from long lecture notes, research papers, or study documents.

## Features Checklist
- **Dataset & Analysis (Part 1):** Uses a manageable 100-paper subset of Hugging Face **SciTLDR** (`allenai/scitldr`, Apache-2.0) plus a documented 3-document **Permitted Lecture Notes Evaluation Set** with human-written reference summaries.
- **Interactive Web Workspace (Part 2):** Clean Streamlit interface (`app.py`) with document upload, pasted-text input, summary length (`Short` / `Medium` / `Long`) and style (`Structured Headings` / `Bullet Points` / `Paragraph`) selectors, cleaned source preview, summary panel, highlighted key terms & key points, loading spinners, and friendly error/warning states.
- **Secure Authentication & Private Dashboard (Part 3):** SQLite database with salted **PBKDF2-HMAC-SHA256** password hashing and strict `user_id` isolation so each student only sees and manages their own saved notes.
- **Document Upload & Preprocessing (Part 4):** Supports **PDF** (`pypdf`), **DOCX** (`python-docx`, including tables), and **TXT**. Removes repeated whitespace, page breaks, and page headers, and gracefully handles empty, unsupported, corrupted, and long documents.
- **AI Summarization & Chunking (Part 5):** Uses **TF-IDF + TextRank + Maximal Marginal Relevance (MMR)** with automatic sentence-aligned **Map-Reduce chunking** for long documents, preserving factual meaning with zero hallucination. Extracts domain key terms and top key points.
- **Quality Evaluation, Testing & Export (Part 6):** Evaluates summaries using **ROUGE-1 / ROUGE-2 / ROUGE-L** and a documented **Human Evaluation Checklist** (Factual Consistency, Coverage, Readability, Conciseness), verifies 8 automated edge-case tests, exports to **TXT, DOCX, and PDF**, and includes a clear **Factuality & Limitations Notice**.

## Project Structure
```text
PAAI/
├── AI_Notes_Summarizer.ipynb   # Main Jupyter notebook (Parts 1-7 with executed outputs & plots)
├── summarizer_core.py          # Simple, reusable core module (Auth, Preprocessing, NLP, Export)
├── app.py                      # Streamlit web UI with Login/Signup & Private Dashboard
├── data/
│   ├── scitldr_subset.csv      # 100-paper subset of AllenAI SciTLDR (Apache-2.0)
│   ├── lecture_notes_eval.csv  # 3-document permitted lecture evaluation set (human references)
│   └── samples/                # Sample PDF, DOCX, TXT, empty, corrupted, & unsupported test files
├── exports/                    # Exported TXT, DOCX, and PDF study notes
├── requirements.txt            # Minimal Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Excludes caches, checkpoints, local DBs, and temp files
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook
Open `AI_Notes_Summarizer.ipynb` in Jupyter Notebook, JupyterLab, or VS Code and click **Run All**.

### 3. Launch the Interactive Web Workspace
```bash
streamlit run app.py
```
1. Create a student account on the **Create Account** tab (or sign in).
2. Upload a **PDF, DOCX, or TXT** file or paste study text.
3. Choose summary length (`Short` / `Medium` / `Long`) and style (`Structured` / `Bullets` / `Paragraph`).
4. Click **Generate Study Summary**, review the key terms & points, save to your **Private History**, or export as **TXT / DOCX / PDF**.

## Dataset Attribution & License
- **Primary Benchmark Dataset:** [AllenAI SciTLDR](https://huggingface.co/datasets/allenai/scitldr) — Cachola et al. (EMNLP 2020 Findings), licensed under **Apache License 2.0**.
  - Full dataset: ~3,229 papers / ~5,411 TLDR summaries (60/20/20 split).
  - Manageable subset: 100 papers from `SciTLDR-A` test split stored in `data/scitldr_subset.csv`.
  - Note: SciTLDR targets extreme 1-sentence TLDRs (~20 words), so it benchmarks our **Short** mode, while multi-point study notes (**Medium/Long**) are evaluated on `data/lecture_notes_eval.csv`.

## Limitations & Responsible Use
- Extractive summarization ensures strict factual grounding (no hallucinated facts), but transitions between selected sentences can be less fluid than human-rewritten notes.
- Scanned/image-only PDFs cannot be extracted without OCR, and complex formulas/figures in PDFs may not transfer into plain text.
- Always double-check exam definitions, equations, and statistics against the original source document.

## GitHub Submission Checklist (Part 7)
1. Push this repository to GitHub:
   ```bash
   git remote add origin https://github.com/<your-username>/ai-notes-summarizer.git
   git push -u origin main
   ```
2. Invite collaborator **`malaikarajpoot523@gmail.com`** via **Settings → Collaborators → Add people**.
3. Submit the GitHub repository URL and screenshot of the collaborator invitation.
