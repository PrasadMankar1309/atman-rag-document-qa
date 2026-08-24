(The file `c:\Users\user\Downloads\files\README.md` exists, but is empty)
# RAG Document Q&A System

## Project Overview
This project implements a Retrieval-Augmented Generation (RAG) system that answers user questions grounded in seven PDF documents located in the `data/` folder. The system extracts page-aware text, chunks content, creates local embeddings using Sentence Transformers, stores vectors and metadata in Chroma Cloud, and generates grounded answers with OpenRouter.

## Architecture
PDFs
 ↓
PyMuPDF (per-page extraction)
 ↓
Chunking (paragraph-aware)
 ↓
Sentence Transformers (`all-MiniLM-L6-v2`)
 ↓
Chroma Cloud (`rag_documents` collection)
 ↓
Semantic Retrieval (top-k)
 ↓
OpenRouter (Gemini model)
 ↓
Grounded Answer + Source Attribution

## Tech Stack
- Python
- PyMuPDF (`fitz`) for PDF extraction
- `sentence-transformers` for embeddings
- Chroma Cloud for vector store
- OpenRouter via `openai` Python SDK for LLM
- Streamlit for UI
- python-dotenv for environment variables

## PDF Processing
`src/pdf_loader.py` uses PyMuPDF to open each PDF in `data/` and extracts text per page, preserving document filename and 1-based page numbers. Empty pages are tolerated and skipped during chunking.

## Chunking Strategy
- Chunk size: ~800 words
- Overlap: 150 words
- Strategy: paragraph-aware splitting using paragraph boundaries (double-newline), avoiding mid-paragraph cuts where possible. Large paragraphs are further split deterministically.

Rationale: 800 words balances context size for dense passage retrieval while keeping individual chunk embeddings focused. Overlap reduces edge losses between chunks.

## Embedding Model
We use `sentence-transformers/all-MiniLM-L6-v2` because it provides high-quality semantic embeddings at low compute and memory cost, suitable for retrieval tasks.

## Vector Database
Chroma Cloud (`chromadb.CloudClient`) is used to persist embeddings, document texts, and metadata. A single collection `rag_documents` stores IDs, documents, metadatas (document, page, chunk_id), and embeddings.

## Retrieval
- Query embeddings are computed with the same Sentence Transformer.
- Similarity search returns `top_k=5` results. The code inspects the best result distance and applies a relevance threshold (default 1.4) to detect unanswerable queries.

## LLM
The LLM integration uses the Gemini REST API at `generativelanguage.googleapis.com`. The API key is read from the local `GEMINI_API_KEY` environment variable and is never hard-coded. The default model is `gemini-flash-latest`; it can be overridden with `GEMINI_MODEL`.

## Prompting
The prompt instructs the model to answer using ONLY the provided context and to reply with `I couldn't find this information in the provided documents.` when the context is insufficient. This minimizes hallucinations and ensures grounded responses.

## Source Attribution
Every stored chunk includes metadata: `document`, `page`, and `chunk_id`. Answers returned by the RAG pipeline include a `sources` list pointing to the actual supporting chunks.

## Unanswerable Questions
If the retrieval confidence is low (best result distance > 1.4), the system returns:
```
I couldn't find this information in the provided documents.
```

This threshold is based on observed squared-L2 distances for this corpus: supported test queries were below about 1.3, while unrelated queries were above 1.6. It should be recalibrated if the embedding model or collection distance metric changes.

## Project Structure
```
RAG_SYSTEM/
├── data/ (7 PDFs)
├── src/
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── rag_pipeline.py
├── ingest.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation
Create a virtual environment and install dependencies:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
pip install -r requirements.txt
```

## Environment Setup
Create a `.env` file (do NOT commit it) with:

```
CHROMA_API_KEY=
CHROMA_TENANT=
CHROMA_DATABASE=
OPENROUTER_API_KEY=
GEMINI_API_KEY=
GEMINI_MODEL=gemini-flash-latest
```

## Ingestion
Run the ingestion pipeline to index PDFs into Chroma Cloud:

```bash
python ingest.py
```

## Run Application

```bash
streamlit run app.py
```

## Testing
The repository provides an integration pipeline. Run `python ingest.py` followed by `streamlit run app.py` and then interactively ask questions that reference the seven PDFs.

## Trade-offs
- Chunk size: larger chunks increase context but risk noisy embeddings; smaller chunks increase retrieval precision but many more vectors.
- Local Sentence Transformers: cheaper and deterministic embeddings vs. remote API costs.
- Chroma Cloud: managed vector storage that simplifies deployment.

## Limitations
- Table extraction is conservative and may lose complex table structure.
- Relevance threshold is heuristic and may need tuning per dataset.

## Future Improvements
- Reranking using a cross-encoder
- Hybrid lexical + semantic search
- Better table-aware extraction
- Automated evaluation metrics and test harness

## AI Assistance
ChatGPT and GitHub Copilot were used as AI coding assistants during development, as permitted by the assignment. Final verification and testing were performed manually where the environment allowed.

