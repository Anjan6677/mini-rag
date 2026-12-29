# Mini RAG 🔍

A tiny Retrieval-Augmented Generation (RAG) system built from scratch in Python — no LangChain, just embeddings, a ChromaDB vector database, and an LLM API.

Built by Anjan Halder while learning AI engineering in Bengali — project 6 of his journey, and his first RAG system.

## How it works

1. **Embed** — each document is turned into 384 numbers with `sentence-transformers` (`all-MiniLM-L6-v2`), so similar meanings sit close together.
2. **Store** — the documents and their embeddings are saved in ChromaDB, a vector database with persistent storage. Embeddings are saved in `./chroma_db` and survive restarts.
3. **Retrieve** — the question is embedded the same way, and ChromaDB returns the closest document. ChromaDB reports a distance, where lower is closer.
4. **Generate** — that document is placed into a prompt as context, and an LLM (Groq, `openai/gpt-oss-120b`) answers using only that context. If the answer is not in the context, it says "I don't know".

```
Question → Embed → ChromaDB vector database → Closest document → Prompt + context → LLM → Answer
```

## Tech stack

- **Python**
- **sentence-transformers** (`all-MiniLM-L6-v2`) — embeddings
- **ChromaDB** — persistent vector database
- **Groq** (`openai/gpt-oss-120b`) — LLM answer generation
- **python-dotenv** — API key from `.env`

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file with your Groq API key:

```
GROQ_API_KEY=your_key_here
```

## Run

```bash
python main.py
```

The embeddings are stored in `./chroma_db`, so they persist between runs.

Example output:

```
Question: Where does Anjan want to work?
Best document: Anjan wants to work at BRAC Bank AI Lab, which works on ML models, LLMs and RAG.
Distance: (lower is closer)

--- LLM Answer ---
Anjan wants to work at BRAC Bank AI Lab.
```

## What I learned

- Embeddings turn meaning into numbers — similar meanings end up close together.
- A vector database like ChromaDB stores embeddings and finds the closest documents for a query, with persistent storage that survives restarts.
- RAG is just three steps: embed, retrieve, generate.
- Grounding the LLM with retrieved context stops it from making things up.

## PDF RAG

Put a PDF named `document.pdf` in the folder, then run `python pdf_rag.py`. It extracts text with `pypdf`, chunks it, stores embeddings in ChromaDB, and answers questions from the PDF.


## RAG API

First run `python pdf_rag.py` to load a PDF into ChromaDB. Then start the FastAPI server:

```bash
python -m uvicorn rag_api:app --port 8002
```

Open http://127.0.0.1:8002/docs and use `POST /ask` with a question to get an answer from the PDF.


## Live demo

Streamlit app: `app.py` — Anjan's PDF Assistant (deploying on Streamlit Community Cloud; public URL to be added here).
Live: https://anjan-pdf-assistant.streamlit.app


## RAG Evaluation

`eval_test.py` measures retrieval distance for a set of test questions against the `anjan_pdf` collection in ChromaDB. For each question, it prints the distance and the top retrieved chunk. A lower distance means the retrieved chunk is closer to the question — i.e. more faithful retrieval.

```bash
python eval_test.py
```

## OCR + RAG

OCR support uses Tesseract with Bengali + English (`ben+eng`) via `pytesseract` and `pillow`.

- `preprocess.py` — image preprocessing: converts `test.png` to grayscale, thresholds it to black-and-white, saves `test_clean.png`, and compares OCR output before and after preprocessing.
- `ocr_rag.py` — OCR + RAG: extracts text from `test.png` with Tesseract (`ben+eng`), embeds it with `all-MiniLM-L6-v2`, stores it in the ChromaDB `ocr_docs` collection, and queries it to retrieve the answer chunk with its distance.

   ```bash
  python preprocess.py
  python ocr_rag.py
  ```
  
## Production Skills Practiced
- Testing with pytest and GitHub Actions CI
- Async Python, Pydantic validation, environment config
- Retry with backoff, caching, streaming responses
- Rate limiting, health checks, API key auth, CORS
- File upload, background tasks, WebSocket
- SQLAlchemy ORM, Redis concepts, JWT, password hashing
- Docker Compose and system design basics
