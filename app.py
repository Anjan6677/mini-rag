import os

import chromadb
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

client = Groq(api_key=os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY"))

DOCUMENTS = [
    "Anjan Halder is an aspiring AI engineer from Bangladesh learning Python, machine learning, and LLM applications.",
    "Anjan has built six public projects on GitHub (github.com/Anjan6677): Anjan AI Assistant chatbot, Study Tracker, CSV Expense Analyzer, Study Pass Predictor, Iris Flower API, and Mini RAG.",
    "Anjan holds 10 IBM Coursera certificates including Python for Data Science AI and Development, Developing AI Applications with Python and Flask, and Getting Started with Git and GitHub.",
    "Anjan's Mini RAG project uses sentence-transformers embeddings, ChromaDB vector database, PDF chunking, a FastAPI /ask endpoint, and a Groq LLM to answer questions from documents.",
    "Anjan's Iris Flower API serves a scikit-learn logistic regression model with FastAPI at 91 percent accuracy, plus a Hugging Face sentiment endpoint, packaged with Docker.",
    "Anjan wants to work as an AI engineer, with BRAC Bank AI Lab as a target company, and he creates Bengali AI content on Facebook as Stefan Robat.",
]


@st.cache_resource
def load_index():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    db = chromadb.EphemeralClient()
    collection = db.get_or_create_collection(name="anjan_docs")
    collection.upsert(
        ids=[f"doc{i}" for i in range(len(DOCUMENTS))],
        documents=DOCUMENTS,
        embeddings=model.encode(DOCUMENTS).tolist(),
    )
    return model, collection


model, collection = load_index()

st.title("📄 Anjan's PDF Assistant")
st.write("Ask a question about Anjan Halder — answers come from his documents (RAG demo).")

question = st.text_input("Your question")

if st.button("Ask") and question:
    results = collection.query(
        query_embeddings=model.encode([question]).tolist(),
        n_results=3,
    )
    context = "\n".join(results["documents"][0])
    prompt = f"""Answer using only this context.
If the answer is not in the context, say "I don't know".

Context: {context}

Question: {question}
Answer:"""
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
    )
    st.success(response.choices[0].message.content)
