# AI Study Assistant

A Retrieval-Augmented Generation (RAG) application that lets you upload a PDF and ask questions about it in plain English — answers are generated only from the document's actual content, with page-level citations, and the system explicitly refuses to answer when the information isn't present.

Built as a portfolio project to demonstrate a real, working RAG pipeline end-to-end — not a tutorial clone, but a system with genuine engineering decisions, bugs found and fixed, and documented tradeoffs.

## What it does

1. Upload a PDF through the web UI.
2. The backend extracts text page-by-page, splits it into overlapping chunks, and converts each chunk into a vector embedding.
3. Ask a question about the document.
4. The system finds the most semantically relevant chunks (via vector similarity search), feeds them to an LLM along with your question, and returns a grounded answer with the source page numbers cited.
5. If the answer isn't actually in the document, the system says so instead of guessing.

## Demo

```
Q: "What is the plagiarism policy?"
A: "Plagiarism in a project or midterm/final exam may result in an F grade in the course.
    Plagiarism in an assignment will result in zero marks in the whole assignments category."
Sources: Page 1

Q: "Does this course have a final project, and what percentage of the grade is it worth?"
A: "I cannot answer this based on the provided document."
```

## Architecture

```
[Browser: HTML/JS UI]
        │
        ▼
[FastAPI Backend]
        │
   ┌────┴─────────────────────────────────┐
   ▼                                       ▼
[Upload Pipeline]                    [Ask Pipeline]
   │                                       │
   ├─ Validate (type, size)                ├─ Embed question (HF Inference API)
   ├─ Save to disk (UUID filename)         ├─ Query ChromaDB (top-k similarity search)
   ├─ Extract text (pypdf, page-aware)     ├─ Build grounded prompt from retrieved chunks
   ├─ Chunk text (word-boundary safe)      ├─ Generate answer (Groq — Llama 3.1)
   ├─ Embed chunks (HF Inference API)      └─ Attach page citations from chunk metadata
   └─ Store in ChromaDB (persistent)
```

### Why this stack

This project runs on a **hybrid cloud-inference architecture** rather than a fully local one — a deliberate engineering decision, not a default.

The original plan was to run everything locally (embeddings via `sentence-transformers`, LLM via Ollama) to keep the project free and self-contained. In practice, this hit a hard constraint: development happened on an 8GB RAM, dual-booted laptop with roughly 3–4GB actually available to the OS. Loading PyTorch (a dependency of `sentence-transformers`) alongside a local LLM made the machine close to unusable.

**The resolution:** keep local what's cheap and fast (file handling, text extraction, chunking, and vector storage), and offload the two genuinely heavy compute steps to free-tier hosted APIs:

- **Embeddings:** Hugging Face Inference API, using the same `all-MiniLM-L6-v2` model that would have run locally — chosen specifically so the vector space stays identical and nothing needed to be re-embedded when the architecture changed.
- **LLM generation:** Groq Cloud API (`llama-3.1-8b-instant`) — an open-weight model, just hosted on fast inference hardware rather than run locally, at `temperature=0.0` for consistent, factual output.

This mirrors how a lot of real-world RAG systems are actually built: local orchestration and data ownership, cloud compute for the expensive parts. It also means the project is honestly described as **hybrid local/cloud**, not "fully local" or "fully cloud" — worth being precise about in conversation.

### Tech stack

| Layer | Technology | Why |
|---|---|---|
| Backend framework | FastAPI | Async support, automatic validation via Pydantic, built-in interactive docs |
| PDF parsing | `pypdf` | Page-level text extraction needed for citations |
| Chunking | Custom sliding-window algorithm (hand-written) | Full understanding of the chunking strategy, not hidden behind a library |
| Embeddings | Hugging Face Inference API (`all-MiniLM-L6-v2`, 384-dim) | Offloads PyTorch's memory footprint; same model as the original local plan |
| Vector storage | ChromaDB (persistent client) | Simple embedded API, no separate server process, disk-persisted |
| LLM | Groq API (`llama-3.1-8b-instant`) | Open-weight model, fast hosted inference, generous free tier |
| Frontend | Plain HTML/CSS/JS | No framework overhead; direct `fetch()` calls make the HTTP contract with the backend explicit and easy to explain |

## Project structure

```
ai-study-assistant/
├── app/
│   ├── main.py                    # FastAPI app, routes, lifespan startup
│   ├── core/
│   │   └── config.py               # Loads API keys from .env
│   └── services/
│       ├── pdf_service.py          # Text extraction (page-aware)
│       ├── chunking_service.py     # Word-boundary-aware chunking
│       ├── embedding_service.py    # HF Inference API calls
│       ├── vector_store_service.py # ChromaDB persistence
│       ├── retrieval_service.py    # Semantic search over stored chunks
│       └── llm_service.py          # Groq API calls, grounded prompt
├── static/
│   └── index.html                  # Minimal frontend (upload + ask UI)
├── data/                           # Uploaded PDFs + ChromaDB storage (gitignored)
├── tests/
├── .env                            # API keys (gitignored, not committed)
├── .gitignore
└── requirements.txt
```

## Setup

### Prerequisites
- Python 3.10+
- A free Hugging Face account and API token ([huggingface.co](https://huggingface.co))
- A free Groq account and API key ([console.groq.com](https://console.groq.com))

### Installation

```bash
git clone <your-repo-url>
cd ai-study-assistant

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Environment variables

Create a `.env` file in the project root:

```
HF_TOKEN=your_huggingface_token_here
GROQ_API_KEY=your_groq_api_key_here
```

### Run

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/` for the web UI, or `http://127.0.0.1:8000/docs` for interactive API documentation.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/upload` | Upload a PDF (multipart form, `file` field). Validates type (PDF only) and size (3MB max), extracts, chunks, embeds, and stores it. |
| `POST` | `/ask` | Ask a question (JSON body: `{"question": "...", "top_k": 5}`). Retrieves relevant chunks and returns a grounded answer with page citations. |

## Design decisions worth knowing

- **Chunks never cross page boundaries.** Each chunk belongs to exactly one page, which keeps citations unambiguous ("this came from page 4" is always literally true) at the cost of occasionally splitting a concept that spans a page break. A deliberate simplicity tradeoff for MVP.
- **1000-character chunks, 200-character overlap.** Roughly 150–250 tokens per chunk — small enough to stay topically focused for embedding, large enough to hold a complete thought. Overlap prevents a sentence from being orphaned exactly at a chunk boundary.
- **Chunking respects word boundaries**, not just raw character counts — chunks are trimmed back to the nearest space rather than cutting mid-word, which matters for embedding quality.
- **The LLM is explicitly instructed to refuse** rather than answer from outside knowledge, with an exact refusal string that's easy to detect programmatically. Verified against out-of-scope questions during testing.
- **Path traversal protection:** uploaded filenames are never used directly to construct filesystem paths — only a server-generated UUID + validated extension is used, with the original filename preserved solely for display.
- **Streaming file uploads** (64KB chunks) rather than loading entire files into memory, with cleanup of partial files on any failure mid-write.

## Known limitations (and what I'd improve next)

- **Single document at a time.** No support yet for multiple PDFs, subject folders, or filtering retrieval by document — this is the first planned post-MVP feature.
- **No authentication.** Anyone with access to the running instance can upload and query.
- **Citations are retrieval-based, not generation-based.** The cited pages are every page among the top-k retrieved chunks, not necessarily only the page(s) the LLM's answer actually drew from.
- **No conversation history.** Every question is independent; there's no follow-up/multi-turn context yet.
- **Table extraction is unreliable.** `pypdf` doesn't preserve table structure, so questions about tabular data (e.g., mapping tables) may correctly refuse rather than misread garbled text — a safe failure mode, but a real limitation.

## Roadmap

- [ ] Multiple PDF support with per-document filtering
- [ ] Subject folders / organization
- [ ] User authentication
- [ ] Chat history / multi-turn conversation
- [ ] AI-generated summaries, flashcards, and quiz generation
- [ ] Study planner
- [ ] Voice input/output
- [ ] Mobile-friendly UI

## Author

Built by Abdul Mateen, a first-year Computer Science student at FAST University, as a hands-on project to learn RAG systems, FastAPI backend design, and production-adjacent engineering practices — with every line written and understood, not generated wholesale.