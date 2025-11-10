
"""
A simple chatbot. No fancy AI jargons in this manual chatbot.
Manual, means it works on MAC, without any dependancies on cloud 
[ no API KEY, no langchain, no GUI etc ]

- Need some URL or contents => Takes a webpage URL (Say https://example.com)
- Scrapes the URL contents ( later easy for few internal links too)
- Stores text in a structured format (JSON or vector DB)

Lets a user ask questions — the chatbot answers using that scraped content.

 Major Components:
Component: 1. Scraper / Crawler
Purpose: Fetch main page (and optionally child/internal links)
Tech: requests, BeautifulSoup4

Component: 2. Text Cleaning + Chunking
Purpose: Remove HTML, clean text, split into manageable pieces
Tech: Options langchain.text_splitter, nltk, re

Component: 3. Embedding Generation
Purpose: Convert text chunks into numeric vectors for semantic search
Tech: sentence-transformers , numpy

Component: 4. Vector Store
Purpose: Save embeddings and retrieve similar chunks efficiently
Tech: FAISS 

Component: 5. Query Interface (RAG)
Purpose: Answer questions based on retrieved relevant chunks
Tech: CLI 

Component: 6. Chat UI (Optional)
Purpose: Provide a user interface to interact with the chatbot
Tech: Options Streamlit, Gradio etc

"""


Try it and update your own code as you learn more.
In case you are stuck on some library pull etc try use online resource by copy pasting the error and sure you can solve it.


#Step1 : Enviroment setup 
  python3 -m venv chatbot_env
  source chatbot_env/bin/activate
  pip install --upgrade pip


#Step2 :  A core library install beautifulsoup4
  pip install requests beautifulsoup4

#Step3: Build a scraper scrapper.py , ask user the web-page and create .json outof it, by running : python3 scraper.py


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

# Copy the file embed_store.py or Create a new file embed_store.py and add the contents and run : python3 embed_store.py .
  After the program executed, check we should have files : chunks.json, index.faiss, page_data.json


#Step5 : Time to build the chatbot.

pip install openai

# If Ollama is not installed, then install ( This is use the FREE stuffs, instead of paying gpt API KEY etc at this point )
#In another TAB ( TAB2) ( better) start:
ollama serve

#In TAB2, Download the llam3, in MAC it may take 4-5GB, and around 5mins
ollama pull llama3


#Step6: NOTICE , in ENV tab 
 Copy the chatbot.py, or Create a new file chatbot.py and copy paste the contents. 
 Also, notice, it has future code in case you want to use GPT later, but now it will work with llma3 FREE



