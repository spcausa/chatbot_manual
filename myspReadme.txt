
"""
I want a chatbot that:

Takes a webpage URL (e.g., https://example.com)

Scrapes its contents (maybe a few internal links too)

Stores text in a structured format (JSON or vector DB)

Lets a user ask questions — the chatbot answers using that scraped content.

 Major Components:
Component: 1. Scraper / Crawler
Purpose: Fetch main page (and optionally child/internal links)
Tech: requests, BeautifulSoup4, trafilatura, playwright (if JS-heavy)

Component: 2. Text Cleaning + Chunking
Purpose: Remove HTML, clean text, split into manageable pieces
Tech: langchain.text_splitter, nltk, re

Component: 3. Embedding Generation
Purpose: Convert text chunks into numeric vectors for semantic search
Tech: sentence-transformers, OpenAI embeddings, Hugging Face models

Component: 4. Vector Store
Purpose: Save embeddings and retrieve similar chunks efficiently
Tech: FAISS, Chroma, Qdrant

Component: 5. Query Interface (RAG)
Purpose: Answer questions based on retrieved relevant chunks
Tech: LangChain, LlamaIndex, or manual Retrieval-Augmented Generation pipeline

Component: 6. Chat UI (Optional)
Purpose: Provide a user interface to interact with the chatbot
Tech: Streamlit, Gradio, Flask

"""





#Step1 : Enviroment setup 
python3 -m venv chatbot_env
source chatbot_env/bin/activate
pip install --upgrade pip


#Step2 :  A core library install beautifulsoup4
pip install requests beautifulsoup4

#Step3: Build a scraper scrapper.py , ask user the web-page and create .json outof it, by running : python3 scraper.py
import requests
from bs4 import BeautifulSoup
import json

def scrape_page(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')

    # Extract all visible text from paragraph tags
    text = ' '.join([p.get_text() for p in soup.find_all('p')])

    data = {
        "url": url,
        "content": text
    }
    return data


if __name__ == "__main__":
    url = input("Enter webpage URL: ")
    result = scrape_page(url)

    # Save the scraped content to JSON
    with open("page_data.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Scraped {url}")
    print(f"🗂️  Saved to page_data.json")



#Step4: Create Embedding + store ( FAISS)
"""
Read your page_data.json
Split the long text into chunks (so retrieval works better)
Generate vector embeddings
Store them in a FAISS index

A System note to aware:
Machine: Mac M1
RAM usage: ~300–800 MB for most steps
Model: all-MiniLM-L6-v2 — lightweight (≈100 MB download once)
"""

#Inside the chatbot_env, install following required libs
pip install sentence-transformers faiss-cpu numpy

#Create a new file embed_store.py and add following and run this program : python3 embed_store.py . Check  now we have chunks.json, index.faiss,page_data.json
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



#Step5 : Time to build the chatbot.

pip install openai

# If Ollama is not installed, then install ( This is use the FREE stuffs, instead of paying gpt API KEY etc at this point )
#In another TAB ( TAB2) ( better) start:
ollama serve

#In TAB2, Download the llam3, in MAC it may take 4-5GB, and around 5mins
ollama pull llama3


#Step6: NOTICE , in ENV tab 
#Create a new file chatbot.py and copy paste following. Also, notice, it has future code in case you want to use GPT later, but now it will work with llma3 FREE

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

