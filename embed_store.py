import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load your scraped page
with open("page_data.json") as f:
    data = json.load(f)

content = data["content"].strip()

# Split content into smaller chunks (~500 characters each)
chunk_size = 500
chunks = [content[i:i+chunk_size] for i in range(0, len(content), chunk_size)]

print(f"🧩 Split content into {len(chunks)} chunks")

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings
embeddings = model.encode(chunks)

# Create FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

# Save index and chunks
faiss.write_index(index, "index.faiss")

with open("chunks.json", "w") as f:
    json.dump(chunks, f, indent=2)

print("✅ Embeddings created and stored in index.faiss")

