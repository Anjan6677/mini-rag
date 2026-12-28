import os

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI
from groq import Groq
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
model = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection(name="anjan_pdf")

app = FastAPI(title="Anjan RAG API")


class Question(BaseModel):
    question: str


@app.post("/ask")
def ask(item: Question):
    results = collection.query(
        query_embeddings=model.encode([item.question]).tolist(),
        n_results=1,
    )
    context = results["documents"][0][0]
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't know".

Context: {context}

Question: {item.question}
Answer:"""
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
    )
    return {"answer": response.choices[0].message.content, "context": context}
