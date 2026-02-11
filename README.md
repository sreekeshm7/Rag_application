# RAG-Based Document Q&A System

A retrieval-augmented generation (RAG) system that answers natural language questions about a corpus of technical PDF documents. Built with FAISS for vector search, OpenAI embeddings for semantic understanding, and Streamlit for the user interface.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  PDF Docs   │────►│  ingest.py   │────►│ FAISS Index │
│  (docs/)    │     │  (chunking + │     │(faiss_store)│
└─────────────┘     │  embedding)  │     └──────┬──────┘
                    └──────────────┘            │
                                               ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   User      │────►│   app.py     │────►│   OpenAI    │
│  Question   │     │ (Streamlit)  │     │  GPT-3.5    │
└─────────────┘     └──────────────┘     └─────────────┘
```

**Pipeline:**
1. **Ingestion** — PDFs are loaded, split into overlapping chunks (1000 chars, 200 overlap), embedded via `text-embedding-ada-002`, and stored in a FAISS index.
2. **Retrieval** — User questions are embedded and matched against the FAISS index using cosine similarity (top-4 results).
3. **Generation** — Retrieved chunks are passed as context to GPT-3.5-turbo, which generates a grounded answer.

## Quick Start

### Prerequisites
- Python 3.10+
- OpenAI API key

### Setup
```bash
# Clone the repository
git clone <your-repo-url>
cd rag_qa_system

# Install dependencies
pip install -r requirements.txt

# Set your OpenAI API key
echo OPENAI_API_KEY=sk-your-key-here > .env
```

### Ingest Documents
Place your PDF or Markdown files in the `docs/` folder, then run:
```bash
python ingest.py
```
This will process all documents, generate embeddings, and save the FAISS index to `faiss_store/`.

### Run the App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to start asking questions.

## Project Structure
```
rag_qa_system/
├── app.py              # Streamlit Q&A interface
├── ingest.py           # Document ingestion pipeline
├── requirements.txt    # Python dependencies
├── .env                # OpenAI API key (not committed)
├── docs/               # Source PDF/Markdown documents
│   ├── imp1.pdf
│   ├── imp2.pdf
│   ├── ...             # (10 PDFs total)
├── faiss_store/        # Generated FAISS index (not committed)
│   ├── index.faiss
│   └── metadata.pkl
└── .streamlit/
    └── config.toml     # Streamlit config
```

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| **Vector Store** | FAISS | Lightweight, no server required, fast cosine similarity |
| **Embedding Model** | `text-embedding-ada-002` | High quality, 1536 dimensions, cost-effective |
| **LLM** | GPT-3.5-turbo | Good balance of quality, speed, and cost |
| **Chunking** | 1000 chars / 200 overlap | Preserves context across chunk boundaries |
| **Similarity** | Cosine (via normalized inner product) | Standard for semantic similarity |
| **Hallucination Control** | Strict system prompt + temperature 0.0 | Forces model to only use provided context |

## Tech Stack
- **Python 3.10+**
- **FAISS** — Vector similarity search
- **OpenAI API** — Embeddings (`text-embedding-ada-002`) + Chat (`gpt-3.5-turbo`)
- **Streamlit** — Web UI
- **PyPDF2** — PDF text extraction

## License
MIT
