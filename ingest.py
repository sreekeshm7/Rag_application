import os
import glob
import pickle
import numpy as np
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
import faiss

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Config
DOCS_PATH = "docs/"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
FAISS_INDEX_PATH = "faiss_store/index.faiss"
FAISS_META_PATH = "faiss_store/metadata.pkl"
EMBEDDING_DIM = 1536  # text-embedding-ada-002 dimension

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)

def get_embedding(text, model="text-embedding-ada-002"):
    """Get embedding from OpenAI API."""
    text = text.replace("\n", " ")
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

def load_pdf(path):
    """Extract text from a PDF file."""
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text

def load_md(path):
    """Extract text from a markdown file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def ingest_documents():
    """Ingest all PDF and MD files from docs/ into FAISS."""
    files = glob.glob(os.path.join(DOCS_PATH, "*.pdf")) + glob.glob(os.path.join(DOCS_PATH, "*.md"))
    
    if not files:
        print("No documents found in docs/ directory.")
        return

    print(f"Found {len(files)} files to ingest.")
    
    all_embeddings = []
    all_documents = []
    all_metadatas = []
    
    for file in tqdm(files, desc="Loading documents"):
        ext = os.path.splitext(file)[1].lower()
        filename = os.path.basename(file)
        try:
            if ext == ".pdf":
                text = load_pdf(file)
            elif ext == ".md":
                text = load_md(file)
            else:
                continue
            
            if not text.strip():
                print(f"  No text extracted from {filename}. Skipping.")
                continue
            
            chunks = chunk_text(text)
            print(f"  {filename}: {len(chunks)} chunks")
            
            for i, chunk in enumerate(chunks):
                embedding = get_embedding(chunk)
                all_embeddings.append(embedding)
                all_documents.append(chunk)
                all_metadatas.append({"source": filename, "chunk": i})
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    if all_embeddings:
        print(f"\nBuilding FAISS index with {len(all_embeddings)} vectors...")
        
        # Create FAISS index
        embeddings_array = np.array(all_embeddings, dtype=np.float32)
        index = faiss.IndexFlatIP(EMBEDDING_DIM)  # Inner product (cosine with normalized vectors)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings_array)
        index.add(embeddings_array)
        
        # Save FAISS index and metadata
        os.makedirs("faiss_store", exist_ok=True)
        faiss.write_index(index, FAISS_INDEX_PATH)
        
        metadata = {
            "documents": all_documents,
            "metadatas": all_metadatas,
        }
        with open(FAISS_META_PATH, "wb") as f:
            pickle.dump(metadata, f)
        
        print(f"Ingestion complete! {len(all_embeddings)} chunks saved to faiss_store/")
    else:
        print("No content could be extracted from documents.")

if __name__ == "__main__":
    ingest_documents()
