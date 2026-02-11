import os
import pickle
import numpy as np
import faiss
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Config
FAISS_INDEX_PATH = "faiss_store/index.faiss"
FAISS_META_PATH = "faiss_store/metadata.pkl"

# Initialize OpenAI client
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# --- FAISS Helpers ---

@st.cache_resource
def load_faiss_index():
    """Load the FAISS index and metadata from disk."""
    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(FAISS_META_PATH):
        return None, None
    index = faiss.read_index(FAISS_INDEX_PATH)
    with open(FAISS_META_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata

def get_embedding(text, model="text-embedding-ada-002"):
    """Get embedding from OpenAI API."""
    text = text.replace("\n", " ")
    response = openai_client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

def retrieve_context(question, index, metadata, k=4):
    """Retrieve relevant chunks from FAISS."""
    query_embedding = np.array([get_embedding(question)], dtype=np.float32)
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, k)
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(metadata["documents"]):
            results.append({
                "document": metadata["documents"][idx],
                "metadata": metadata["metadatas"][idx],
                "score": float(distances[0][i]),
            })
    return results

def ask_question(question, context):
    """Send the question + context to OpenAI and get an answer."""
    system_prompt = (
        "You are a helpful assistant. Answer the following question based ONLY on the provided context. "
        "If the answer is not contained within the context, say \"I don't know\" or "
        "\"The provided documents do not contain the answer.\" "
        "DO NOT use any outside knowledge or hallucinate."
    )
    response = openai_client.chat.completions.create(
        model="gpt-3.5-turbo",
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )
    return response.choices[0].message.content

# --- Main UI ---
st.title("RAG-Based Document Q&A System")

# Load FAISS index
index, metadata = load_faiss_index()

if index is not None and metadata is not None:
    doc_count = index.ntotal
    st.info(f"📚 Knowledge base contains **{doc_count}** document chunks from your ingested PDFs.")
else:
    st.warning("⚠️ No documents ingested yet. Run `python ingest.py` to ingest PDFs from the `docs/` folder.")
    doc_count = 0

question = st.text_input("Enter your question:", placeholder="e.g., What is the main topic of the documents?")

if question and doc_count > 0:
    with st.spinner("Searching documents and generating answer..."):
        try:
            results = retrieve_context(question, index, metadata, k=4)
            if results:
                context = "\n\n".join([r["document"] for r in results])
                answer = ask_question(question, context)
                st.markdown(f"**Answer:** {answer}")
                st.markdown("---")
                st.markdown("**Sources:**")
                for r in results:
                    source = r["metadata"].get("source", "Unknown")
                    chunk = r["metadata"].get("chunk", "?")
                    score = r["score"]
                    st.markdown(f"- {source} (chunk {chunk}, score: {score:.3f})")
            else:
                st.warning("No relevant documents found.")
        except Exception as e:
            st.error(f"Error generating answer: {str(e)}")
elif question and doc_count == 0:
    st.warning("Please ingest documents first by running `python ingest.py`.")
