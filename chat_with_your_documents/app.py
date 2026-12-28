import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from groq import Groq

load_dotenv()
st.set_page_config(page_title="Chat With Your Documents", page_icon="📚", layout="wide")
st.title("📚 Chat With Your Documents")
st.caption("A simple Retrieval-Augmented Generation (RAG) application")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def read_uploaded_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith((".txt", ".md")):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")
    raise ValueError("Please upload a PDF, TXT, or Markdown file.")

def chunk_text(text, chunk_size=700, overlap=120):
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks

def build_index(chunks, model):
    vectors = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(question, chunks, index, model, top_k=4):
    query_vector = model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    scores, ids = index.search(np.asarray(query_vector, dtype="float32"), min(top_k, len(chunks)))
    return [(chunks[i], float(score)) for i, score in zip(ids[0], scores[0]) if i >= 0]

def generate_answer(question, contexts, api_key):
    client = Groq(api_key=api_key)
    context_text = "\n\n".join(f"[Source {i+1}]\n{item[0]}" for i, item in enumerate(contexts))
    prompt = f"""Answer the question using only the context below.
If the answer is not present, clearly say that the uploaded documents do not contain the answer.
Do not invent facts. Keep the answer clear and concise.

CONTEXT:
{context_text}

QUESTION: {question}
ANSWER:"""
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return response.choices[0].message.content

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "Choose PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    api_key = st.text_input(
        "Groq API key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free development key from https://console.groq.com/keys",
    )
    st.caption("Your documents are processed in this app session.")

if uploaded_files:
    all_chunks = []
    for uploaded in uploaded_files:
        try:
            text = read_uploaded_file(uploaded)
            chunks = chunk_text(text)
            all_chunks.extend(chunks)
        except Exception as exc:
            st.error(f"Could not read {uploaded.name}: {exc}")

    if all_chunks:
        with st.spinner("Creating embeddings and building the vector index..."):
            embedding_model = load_embedding_model()
            vector_index = build_index(all_chunks, embedding_model)
        st.success(f"Ready! Processed {len(uploaded_files)} file(s) into {len(all_chunks)} text chunks.")

        st.header("2. Ask a question")
        question = st.text_input("Ask something from your uploaded documents")
        if st.button("Get answer", type="primary", disabled=not question.strip()):
            if not api_key:
                st.warning("Enter your Groq API key in the sidebar to generate an answer.")
            else:
                with st.spinner("Finding relevant passages and generating an answer..."):
                    matches = retrieve(question, all_chunks, vector_index, embedding_model)
                    answer = generate_answer(question, matches, api_key)
                st.subheader("Answer")
                st.write(answer)
                with st.expander("View retrieved context"):
                    for i, (chunk, score) in enumerate(matches, start=1):
                        st.markdown(f"**Passage {i} · similarity {score:.3f}**")
                        st.write(chunk)
    else:
        st.info("No readable text was found. Check that your document contains selectable text.")
else:
    st.info("Upload one or more documents from the sidebar to begin.")
    st.markdown("""
    **How it works**
    1. Documents are extracted and split into smaller chunks.
    2. Sentence Transformers converts each chunk into an embedding.
    3. FAISS stores and searches the vectors by semantic similarity.
    4. The most relevant chunks are sent to the LLM as context.
    5. The LLM generates an answer grounded in the retrieved content.
    """)
