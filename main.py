import os

import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
model = SentenceTransformer("all-MiniLM-L6-v2")

# PersistentClient: embeddings are saved in ./chroma_db and survive restarts
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection(name="anjan_docs")

documents = [
    "Anjan loves biryani, kacchi and fuchka.",
    "Anjan is learning Python and machine learning.",
    "The Iris Flower API predicts flower species with FastAPI.",
    "Anjan wants to work at BRAC Bank AI Lab, which works on ML models, LLMs and RAG.",
    "Dhaka is the capital of Bangladesh.",
]

# upsert: same ids update instead of duplicating
collection.upsert(
    ids=[f"doc{i}" for i in range(len(documents))],
    documents=documents,
    embeddings=model.encode(documents).tolist(),
)

question = "Where does Anjan want to work?"

results = collection.query(
    query_embeddings=model.encode([question]).tolist(),
    n_results=1,
)
best_document = results["documents"][0][0]

print("Question:", question)
print("Best document:", best_document)
print("Distance:", round(results["distances"][0][0], 3))

prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't know".

Context: {best_document}

Question: {question}
Answer:"""

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": prompt}],
)

print("\n--- LLM Answer ---")
print(response.choices[0].message.content)
