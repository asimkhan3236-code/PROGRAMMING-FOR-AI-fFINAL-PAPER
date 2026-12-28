# AI Notes Summarizer

An end-to-end **AI Notes Summarizer** built in a clean, minimal Python & Jupyter Notebook pattern for students who need concise, structured study notes from long lecture notes, research papers, or study documents.

## Features Checklist
- **Dataset & Analysis (Part 1):** Manageable 100-paper subset of Hugging Face **SciTLDR** (`allenai/scitldr`, Apache-2.0) plus a documented 3-document **Permitted Lecture Notes Evaluation Set** with human-written reference summaries.
- **Interactive Web Workspace (Part 2):** Standalone Streamlit app (`app.py`) with 3-step workflow: upload/paste/samples, cleaned source preview, summary length (`Short` / `Medium` / `Long`) & style (`Headings + Bullets` / `Bullet Points` / `Paragraph`), key terms & key points, loading spinners, and friendly error/warning states.
- **Secure Login, Signup & Private Dashboard (Part 3):** SQLite database with salted **PBKDF2-HMAC-SHA256** password hashing and strict `user_id` isolation.
- **Document Upload & Preprocessing (Part 4):** Supports **PDF** (`pypdf`), **DOCX** (`python-docx`, including tables), and **TXT**. Cleans whitespace and page breaks and safely handles empty, unsupported, corrupted, and long files.
- **AI Summarization & Chunking (Part 5):** Grounded **TF-IDF + Cosine Similarity / TextRank** summarizer with automatic **Map-Reduce chunking** for long documents, key terms, and key points without hallucinating facts.
- **Evaluation, Testing & Export (Part 6):** **ROUGE-1 / ROUGE-2** reference evaluation, documented **Human Evaluation Checklist**, automated edge-case tests, **TXT / DOCX / PDF** export, and clear **Factuality & Limitations Notice**.

## Clean Project Structure
```text
PAAI/
├── AI_Notes_Summarizer.ipynb   # Complete self-contained Jupyter notebook (Parts 1-7)
├── app.py                      # Complete standalone Streamlit web app (Login, Workspace, Export)
├── .streamlit/config.toml      # Clean light theme for Streamlit
├── data/
│   ├── scitldr_subset.csv      # 100-paper subset of AllenAI SciTLDR (Apache-2.0)
│   ├── lecture_notes_eval.csv  # 3-document lecture evaluation set (human-written references)
│   └── samples/                # Sample PDF, DOCX, TXT + edge-case test files
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Excludes caches, local DBs, and generated exports
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook
Open `AI_Notes_Summarizer.ipynb` in Jupyter or VS Code and click **Run All**.

### 3. Run the Streamlit Web App
```bash
streamlit run app.py
```

## Dataset Attribution & License
- **AllenAI SciTLDR:** [huggingface.co/datasets/allenai/scitldr](https://huggingface.co/datasets/allenai/scitldr) — Cachola et al. (EMNLP 2020 Findings), licensed under **Apache License 2.0** (~3.2K papers / ~5.4K TLDRs; 100-paper manageable subset saved in `data/scitldr_subset.csv`).

## GitHub Submission Checklist (Part 7)
1. Push to GitHub:
   ```bash
   git remote add origin https://github.com/<your-username>/ai-notes-summarizer.git
   git push -u origin main
   ```
2. Invite collaborator **`malaikarajpoot523@gmail.com`** via **Settings → Collaborators → Add people** and save the repository URL + invitation screenshot.
