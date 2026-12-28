import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# 1) Extract text from the PDF
reader = PdfReader("document.pdf")
text = "\n".join((page.extract_text() or "") for page in reader.pages)
print("Pages:", len(reader.pages), "| Characters:", len(text))

# 2) Chunk the text (overlap keeps meaning at chunk boundaries)
def chunk_text(text, chunk_size=500, overlap=80):
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

chunks = chunk_text(text)
print("Chunks:", len(chunks))

# 3) Embed and store in ChromaDB (persistent)
model = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_or_create_collection(name="anjan_pdf")
collection.upsert(
    ids=[f"pdf{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=model.encode(chunks).tolist(),
)

# 4) Ask a question
question = "What projects has Anjan built?"
results = collection.query(
    query_embeddings=model.encode([question]).tolist(),
    n_results=1,
)
print("Question:", question)
print("Best chunk:", results["documents"][0][0])
print("Distance:", round(results["distances"][0][0], 3))
