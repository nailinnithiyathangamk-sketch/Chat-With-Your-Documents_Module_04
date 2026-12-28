# Chat With Your Documents — RAG, Embeddings & Vector Databases

A beginner-friendly document question-answering app built for Module 04. Upload PDF, TXT, or Markdown files and ask questions about their contents.

## What this project demonstrates

- **RAG:** Retrieves relevant document passages before asking an LLM to answer.
- **Text chunking:** Splits long documents into smaller overlapping sections.
- **Embeddings:** Uses `all-MiniLM-L6-v2` from Sentence Transformers to represent text as vectors.
- **Vector database/search:** Uses FAISS for similarity search over document embeddings.
- **Document Q&A:** Sends retrieved passages to Groq's Llama model and instructs it not to invent unsupported facts.

## Architecture

```text
PDF / TXT / MD
      |
      v
Text Extraction
      |
      v
Text Chunking (700 characters, 120 overlap)
      |
      v
Sentence Transformer Embeddings
      |
      v
FAISS Vector Index
      |
User Question ---> Question Embedding
                       |
                       v
               Similarity Search
                       |
                 Top Relevant Chunks
                       |
                       v
              Groq LLM (Llama 3.3)
                       |
                       v
                 Final Answer
```

## Run locally

### 1. Install Python
Use Python 3.10 or 3.11.

### 2. Download this repository
```bash
git clone https://github.com/YOUR-USERNAME/chat-with-your-documents.git
cd chat-with-your-documents
```

### 3. Create a virtual environment (recommended)
```bash
python -m venv .venv
```
Activate it:
- Windows: `.venv\Scripts\activate`
- macOS/Linux: `source .venv/bin/activate`

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Get an API key
Create a Groq API key at https://console.groq.com/keys.
In the app sidebar, paste the key into the **Groq API key** field. Do not upload your key to GitHub.

### 6. Start the app
```bash
streamlit run app.py
```
Your browser should open the Streamlit app. Upload a document and ask a question.

## Example questions
- What is the main topic of this document?
- List the important points mentioned.
- Explain the process described in the document.
- What are the advantages mentioned by the author?

## Project structure

```text
chat-with-your-documents/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── sample_documents/
    └── sample_rag_notes.txt
```

## Important notes
- The first run downloads the Sentence Transformers embedding model.
- A Groq API key is needed for answer generation.
- FAISS index and uploaded document chunks are kept in app memory for the current session; they are not permanently stored.
- Scanned PDFs may need OCR before their text can be extracted.
- This is an educational prototype, not a production system. Avoid uploading private or confidential documents.

## Learning outcomes
After completing this project, you should be able to explain hallucinations, RAG, embeddings, semantic similarity, chunking, vector search, retrieval, and grounded LLM responses.
