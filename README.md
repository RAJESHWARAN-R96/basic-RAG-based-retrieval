# Basic RAG-Based Retrieval

A minimal two-step **Retrieval-Augmented Generation (RAG)** pipeline in Python that indexes PDF documents into a local **ChromaDB** vector store and answers questions using semantic search and an LLM (Groq or OpenAI).

## How It Works

1. **Ingest (`ingest.py`)**
   - Reads all `*.pdf` files in `data/` using `pypdf`.
   - Splits each page into overlapping text chunks (`CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 150`).
   - Generates normalized 384-dimensional embeddings locally with `sentence-transformers` (`all-MiniLM-L6-v2`).
   - Stores chunks, metadata (`source`, `page`), and embeddings in a persistent ChromaDB collection (`solar_energy_documents`) at `index/chroma_db`.

2. **Ask (`ask.py`)**
   - Embeds the user's question with `all-MiniLM-L6-v2` and retrieves the top `4` (`TOP_K = 4`) closest chunks using cosine similarity.
   - If `GROQ_API_KEY` is set, sends the retrieved context and question to Groq's OpenAI-compatible API (`https://api.groq.com/openai/v1`, defaulting to `openai/gpt-oss-20b`) and prints a cited answer.
   - Else if `OPENAI_API_KEY` is set, uses OpenAI (defaulting to `gpt-4o-mini`).
   - If no API key is set, prints the top matching PDF passages with similarity scores.

## Project Structure

```text
.
├── data/
│   └── solar_energy_guide.pdf   # Sample PDF document
├── ingest.py                    # Step 1: PDF -> chunks -> embeddings -> ChromaDB
├── ask.py                       # Step 2: Question -> retrieve -> LLM -> answer
├── rag_utils.py                 # Runtime fallback when optional `kernels` DLL is blocked
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
└── .gitignore
```

## Setup

> **Note:** Python **3.12** is recommended for `chromadb` compatibility.

1. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   py -3.12 -m venv venv312
   .\venv312\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure an API key (optional):**
   Copy `.env.example` to `.env` and set either `GROQ_API_KEY` or `OPENAI_API_KEY`:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   ```
   *(Skip this step if you only want local passage retrieval without an LLM.)*

## Usage

### Step 1: Build the Vector Index
Place one or more `.pdf` files in `data/`, then run:
```powershell
python ingest.py
```

### Step 2: Ask Questions

**Single question:**
```powershell
python ask.py "How long do solar panels last?"
```

**Interactive mode:**
```powershell
python ask.py
```

### Sample Questions (for `data/solar_energy_guide.pdf`)
- `"How long do solar panels last?"`
- `"What is the typical payback period?"`
- `"What is the difference between monocrystalline and polycrystalline panels?"`
- `"What happens to an on-grid solar system during a power outage?"`

## Notes

- On Windows systems with Application Control policies that block the optional Hugging Face `kernels._rust` binary, `rag_utils.py` automatically disables hub kernels before importing `sentence_transformers` so `transformers` falls back to standard PyTorch.
