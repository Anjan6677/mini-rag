# Mini RAG 🔍

A tiny Retrieval-Augmented Generation (RAG) system built from scratch in
Python — no LangChain, just embeddings, similarity search, and an LLM API.

Built by Anjan Halder while learning AI engineering in Bengali — project 6
of his journey, and his first RAG system.

## How it works

1. **Embed** — each document is turned into 384 numbers with
   `sentence-transformers` (`all-MiniLM-L6-v2`), so similar meanings sit
   close together.
2. **Retrieve** — the question is embedded the same way, and the document
   with the highest cosine similarity is picked.
3. **Generate** — that document is placed into a prompt as context, and an
   LLM (Groq, `openai/gpt-oss-120b`) answers using only that context. If
   the answer is not in the context, it must say "I don't know".

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then put your free Groq API key in .env
python main.py
```

Get a free key at https://console.groq.com — never commit your `.env`.

Example output:

```
Question: Where does Anjan want to work?
Best document: Anjan wants to work at BRAC Bank AI Lab, which works on ML models, LLMs and RAG.
Similarity: 0.619

--- LLM Answer ---
BRAC Bank AI Lab
```

## Concepts practiced

- Text embeddings with sentence-transformers
- Cosine similarity retrieval
- RAG prompt design with an "I don't know" fallback
- LLM API calls with Groq
- Keeping secrets in `.env`, out of Git

## Honest note

Retrieval only finds what the documents actually say. When the BRAC
document did not mention that Anjan wants to work there, the system
retrieved the wrong document — good documents make good RAG.
