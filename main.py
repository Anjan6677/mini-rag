import os

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Anjan loves biryani, kacchi and fuchka.",
    "Anjan is learning Python and machine learning.",
    "The Iris Flower API predicts flower species with FastAPI.",
    "Anjan wants to work at BRAC Bank AI Lab, which works on ML models, LLMs and RAG.",
    "Dhaka is the capital of Bangladesh.",
]

question = "Where does Anjan want to work?"

doc_embeddings = model.encode(documents)
question_embedding = model.encode([question])

similarities = model.similarity(question_embedding, doc_embeddings)[0]
best_index = similarities.argmax().item()

print("Question:", question)
print("Best document:", documents[best_index])
print("Similarity:", round(similarities[best_index].item(), 3))

prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't know".

Context: {documents[best_index]}

Question: {question}
Answer:"""

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": prompt}],
)

print("\n--- LLM Answer ---")
print(response.choices[0].message.content)
