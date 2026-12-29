import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("anjan_pdf")

questions = [
    "What projects has Anjan built?",
    "How many IBM certificates does Anjan have?",
    "What skills does Anjan have?",
    "What is Anjan's GitHub?",
    "Where does Anjan want to work?",
]

for q in questions:
    emb = model.encode([q]).tolist()
    result = collection.query(query_embeddings=emb, n_results=1)
    print("Q:", q)
    print("Distance:", result["distances"][0][0])
    print("Chunk:", result["documents"][0][0][:200])
    print("-" * 40)
