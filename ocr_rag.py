from PIL import Image
import pytesseract, chromadb
from sentence_transformers import SentenceTransformer

text = pytesseract.image_to_string(Image.open("test.png"), lang="ben+eng")
print("OCR text:", text)

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_or_create_collection("ocr_docs")
col.upsert(ids=["ocr1"], documents=[text], embeddings=model.encode([text]).tolist())

q = "Who is the AI Engineer?"
result = col.query(query_embeddings=model.encode([q]).tolist(), n_results=1)
print("Q:", q)
print("Answer chunk:", result["documents"][0][0])
print("Distance:", result["distances"][0][0])
