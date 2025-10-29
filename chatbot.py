import faiss
import numpy as np
import json
import requests
from sentence_transformers import SentenceTransformer
import os

# === CONFIGURATION ===
# Choose backend: "ollama" (local) or "openai" (cloud)
BACKEND = os.getenv("CHAT_BACKEND", "ollama")  # default = ollama

if BACKEND == "openai":
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === LOAD DATA ===
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index("index.faiss")

with open("chunks.json") as f:
    chunks = json.load(f)

# === QUERY FUNCTION ===
def query_bot(question, k=3):
    # Encode question and find nearest text chunks
    q_emb = model.encode([question])
    D, I = index.search(np.array(q_emb), k)
    context = "\n\n".join([chunks[i] for i in I[0]])

    # Build prompt
    prompt = f"""Answer the following question using only the information below.

Context:
{context}

Question: {question}
Answer:"""

    # --- Backend: Ollama (local) ---
    if BACKEND == "ollama":
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3", "prompt": prompt, "stream": True},
            stream=True
        )

        full_text = ""
        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    if "response" in data:
                        full_text += data["response"]
                except json.JSONDecodeError:
                    continue
        return full_text



    # --- Backend: OpenAI (cloud) ---
    elif BACKEND == "openai":
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )
        return completion.choices[0].message.content

# === MAIN CHAT LOOP ===
if __name__ == "__main__":
    print(f"🤖 Chatbot Ready! Using backend: {BACKEND}")
    print("Type 'exit' to quit.\n")

    while True:
        q = input("Ask a question: ")
        if q.lower() in ["exit", "quit"]:
            break

        print("\n💬 Thinking...\n")
        answer = query_bot(q)
        print(f"{answer}\n")

