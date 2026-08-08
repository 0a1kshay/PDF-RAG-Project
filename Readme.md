
# PDF RAG System

A production-grade Retrieval-Augmented Generation (RAG) application that answers questions **strictly from a set of supplied PDF documents**. No fabricated answers. No outside knowledge.

## Project Overview

This project implements an end-to-end PDF question-answering system using Retrieval-Augmented Generation.

The application:

- Extracts text from supplied PDF documents.
- Preserves document and page-level metadata.
- Splits extracted text into overlapping chunks.
- Generates semantic embeddings using Sentence Transformers.
- Stores embeddings and metadata in Qdrant Cloud.
- Converts user questions into embeddings.
- Retrieves semantically relevant PDF chunks.
- Applies a configurable relevance threshold.
- Sends only relevant PDF context to an OpenRouter LLM.
- Generates answers using only the retrieved PDF context.
- Generates citations programmatically from Qdrant metadata.
- Refuses to answer when the supplied documents do not contain sufficient information.

## Architecture

```text
PDF files (data/)
    ↓  PyMuPDF — page-level extraction, 1-based page numbers
Text cleaning + chunking (600 chars, 120 overlap)
    ↓  sentence-transformers/all-MiniLM-L6-v2 (384-d, L2-normalized)
Qdrant Cloud (COSINE distance, idempotent upserts via UUID5 IDs)
    ↓
User question → embedding → Qdrant similarity search
    ↓  Relevance gate (RAG_SCORE_THRESHOLD, default 0.45)
OpenRouter free LLM (context-only, temperature=0)
    ↓
Answer + application-generated citations (from Qdrant payload)
````

## RAG Workflow

1.  PDF files are loaded from the `data/` directory. 
2.  Text is extracted page-by-page using PyMuPDF. 
3.  Document names and page numbers are preserved as metadata. 
4.  Extracted text is divided into overlapping chunks. 
5.  Each chunk is converted into a 384-dimensional embedding. 
6.  Embeddings and metadata are stored in Qdrant Cloud. 
7.  The user's question is converted into an embedding. 
8.  Qdrant performs cosine-similarity search. 
9.  The top-k chunks are retrieved. 
10.  A relevance threshold is applied. 
11.  If no sufficiently relevant context exists, the LLM is not called. 
12.  Relevant PDF context is sent to the OpenRouter LLM. 
13.  The LLM generates an answer using only the supplied context. 
14.  Citation metadata is generated programmatically from Qdrant. 
15.  The answer and citations are displayed to the user. 

## Dataset

The supplied PDF dataset was successfully processed with:

| Metric                | Value           |
| --------------------- | --------------- |
| PDF documents         | 28              |
| Pages with valid text | 2,870           |
| Text chunks           | 21,034          |
| Embedding dimension   | 384             |
| Qdrant collection     | `pdf_documents` |

## Stack

| Component             | Choice                 |Reason                                             |
| --------------------- | ---------------------- | ------------------------------------------------- |
| Language              | Python                 | Application implementation                        |
| PDF parser            | PyMuPDF (`fitz`)       | Fast, reliable page-level extraction              |
| Embedder              | `all-MiniLM-L6-v2`     | Free, local, 384-dimensional semantic embeddings  |
| Vector DB             | Qdrant Cloud           | Cloud-hosted vector search with metadata payloads |
| LLM                   | OpenRouter free models | No paid LLM API required                          |
| Distance              | COSINE                 | Suitable for Sentence Transformer embeddings      |
| Testing               | Pytest                 | Automated testing                                 |

## Project Structure

RAg-Assignment/
│
├── data/
│   └── *.pdf
│
├── src/
│   ├── main.py
│   ├── config.py
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── rag.py
│   ├── llm.py
│   └── models.py
│
├── tests/
│   └── ...
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Assumptions

-  PDFs must be downloaded manually and placed in `data/` before ingestion. 
-  Ingestion can be run initially and repeated when the PDF dataset changes. 
-  Deterministic UUID5 point IDs make repeated ingestion idempotent for the same chunks. 
-  If no chunk scores ≥ `RAG_SCORE_THRESHOLD`, the LLM is **not called** and a refusal is returned. 
-  Citations are assembled by Python from Qdrant payloads — the LLM never generates citation metadata. 
-  The application answers only from the supplied PDF context. 

## Setup

### 1. Create a virtual environment


python -m venv .venv


### 2. Activate the virtual environment

Windows:

.venv\Scripts\activate
```
Linux/macOS:
```
source .venv/bin/activate
```

### 3. Install dependencies


```
pip install -r requirements.txt
```

### 4. Configure environment variables

Create `.env` from `.env.example` and fill in the required credentials.

Windows PowerShell:

```
```

```
Copy-Item .env.example .env
```

Linux/macOS:

```
```

```
cp .env.example .env
```

## Environment Variables (`.env`)

| Variable              |           Description                              |
| --------------------- | -------------------------------------------------- |
| `QDRANT_URL`          | Qdrant Cloud cluster URL                           |
| `QDRANT_API_KEY`      | Qdrant Cloud API key                               |
| `QDRANT_COLLECTION`   | Collection name, default: `pdf_documents`          |
| `OPENROUTER_API_KEY`  | OpenRouter API key                                 |
| `OPENROUTER_MODEL`    | OpenRouter model slug                              |
| `RAG_SCORE_THRESHOLD` | Relevance cutoff from 0–1, default: `0.45`         |
| `RAG_TOP_K`           | Number of chunks retrieved per query, default: `5` |

**Do not commit the real** **`.env`** **file or API keys to GitHub.**

## Usage

### Step 1 — Place PDFs

Place all supplied PDF documents into:

```
```

```
data/
```

### Step 2 — Ingest Documents

Run the ingestion pipeline:

```
```

```
python -m src.main --ingest
```

The ingestion pipeline performs:

```
```

```
PDF files
    ↓
Text extraction
    ↓
Chunking
    ↓
Embedding generation
    ↓
Qdrant collection creation/verification
    ↓
Vector upsert
```

Example successful ingestion:

```
```

```
Found 28 PDF file(s).
Extracted 2870 page(s) with valid text.
Created 21034 chunk(s).
Vector dimension: 384.
Collection 'pdf_documents' created.
Upserted 21034/21034 vectors.
```

### Step 3 — Query

Start the interactive RAG application:

```
```

```
python -m src.main
```

The application accepts multiple questions until `exit`, `quit`, or `q` is entered.

### Run Tests

```
python -m pytest tests/ -v
```

## Retrieval Configuration

The current retrieval configuration is:

| Parameter           | Value                                    |
| ------------------- | ---------------------------------------- |
| Chunk size          | 600 characters                           |
| Chunk overlap       | 120 characters                           |
| Embedding model     | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimension | 384                                      |
| Distance metric     | COSINE                                   |
| Default Top-K       | 5                                        |
| Relevance threshold | 0.45                                     |

The relevance threshold prevents weakly related chunks from being passed to the LLM.

## Grounding and Refusal Behavior

The system is designed to avoid unsupported answers.

If the retrieved context does not contain sufficient information, the application returns:

```
The information is not available in the supplied documents.
```

The LLM is not called when no retrieved chunk reaches the configured relevance threshold.

For example:

```
Question: What is the capital of France?

Answer:
The information is not available in the supplied documents.
```

This ensures that general knowledge is not used to answer questions that are unsupported by the supplied PDFs.

## Citation Generation

Citations are generated programmatically by the application rather than by the LLM.

Each citation contains:

```
```

```
Document
Page
Retrieved Text
```

Example:

```
```

```
Sources:

1. Document: example.pdf
   Page: 17
   Retrieved Text:
   "Relevant text retrieved from the PDF..."
```

The citation metadata comes directly from Qdrant payloads.

This prevents the LLM from inventing document names, page numbers, or source information.

## Example

### Supported Question

```
```

```
Question: What does the document say about dissenting judgments?

Answer:
It says that a dissent in a court of last resort is an appeal to the
intelligence of a future day, when a later decision may reconsider
the legal position.

Sources:

1. Document: 23_Justice_K_S_Puttaswamy_Retd_and_Anr_vs_Union_of_India_and_Ors_p2455-p2726.pdf
   Page: 177
   Retrieved Text:
   "This judgment will refer to three great dissents by Justices
   Fazl Ali, Subba Rao and Khanna..."
```

### Unsupported Question

```
```

```
Question: What is the capital of France?

Answer:
The information is not available in the supplied documents.
```

## API Error Handling

The OpenRouter client handles common API failures including:

-  Invalid or expired API key 
-  Rate limiting 
-  Request timeout 
-  Network connectivity errors 
-  Empty API responses 
-  Unexpected HTTP responses 

Qdrant connection and similarity-search errors are also handled by the application.

## Security

Credentials are loaded through environment variables and are not hard-coded into the application.

The `.env` file must not be committed to Git.

Recommended `.gitignore` entries:

```
```

```
.env
.venv/
__pycache__/
.pytest_cache/
```

## Limitations

-  PDF quality affects text extraction quality. 
-  Scanned/image-only PDFs may require OCR. 
-  Retrieval quality depends on chunking, embeddings, and the relevance threshold. 
-  Broad questions may retrieve multiple sections from different documents. 
-  The LLM can only answer using the context retrieved from Qdrant. 
-  The application does not use web search for answering questions. 

## Design Principles

### Document Grounding

Answers must be supported by retrieved PDF content.

### No Outside Knowledge

The LLM is explicitly instructed not to use external or general knowledge when answering questions.

### Retrieval Before Generation

The LLM is called only after document retrieval and relevance filtering.

### Relevance Gating

Low-relevance results are rejected before answer generation.

### Programmatic Citations

Citation metadata is generated from Qdrant payloads rather than from LLM output.

### Idempotent Ingestion

Deterministic UUID5 point IDs prevent duplicate vector records when identical chunks are ingested again.

### Configuration Through Environment Variables

API credentials and runtime parameters are stored outside the source code.

## Complete Execution

First-time setup:

```
```

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Configure `.env`, place PDFs in `data/`, then run:

```
```

```
python -m src.main --ingest
```

After ingestion:

```
```

```
python -m src.main
```

Run tests:

```
```

```
python -m pytest tests/ -v
```

## Summary

The application implements a complete document-grounded RAG pipeline:

```
```

```
PDF Documents
      ↓
Text Extraction
      ↓
Chunking
      ↓
Embeddings
      ↓
Qdrant Cloud
      ↓
Semantic Retrieval
      ↓
Relevance Filtering
      ↓
Context Construction
      ↓
OpenRouter LLM
      ↓
Grounded Answer
      ↓
Programmatic Citations
```

The primary objective is to ensure that answers are generated **only from the supplied PDF documents**, while unsupported questions are rejected instead of being answered using outside knowledge.
