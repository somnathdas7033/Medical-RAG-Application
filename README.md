# Medical Guideline Assistant

Medical Guideline Assistant is a Streamlit-based Retrieval-Augmented Generation (RAG) application for asking general medical questions using a collection of official medical guideline documents.

The application retrieves relevant guideline passages, evaluates their relevance, and generates an answer with a safety-focused response pipeline. It is designed for general information only and does not diagnose conditions or replace a qualified healthcare professional.

## Live Application

The application is deployed with Streamlit Community Cloud:

<https://medical-rag-application-l55287jwdvbj44sejjqck.streamlit.app>

## Features

- Streamlit web interface for medical guideline questions
- Input guardrails for diagnosis, personalized advice, dosing, emergency, and out-of-scope queries
- HyDE-based hypothetical document generation to improve semantic retrieval
- Hybrid dense and sparse retrieval with Qdrant
- Dense embeddings from `all-MiniLM-L6-v2`
- Sparse BM25 embeddings from `Qdrant/bm25`
- Cross-encoder reranking with `cross-encoder/ms-marco-MiniLM-L-6-v2`
- CRAG relevance grading and corrective query rewriting
- Output guardrails for answer safety and grounding
- Source documents, retrieval results, and pipeline details available in the interface

## How It Works

```text
User question
   |
   v
Input safety classification
   |
   v
HyDE + query processing
   |
   v
Hybrid Qdrant retrieval
   |
   v
Cross-encoder reranking
   |
   v
CRAG relevance grading
   |
   v
Corrective retrieval when required
   |
   v
Answer generation and output safety check
```

## Project Structure

```text
.
├── streamlit_app_updated.py       # Main Streamlit application
├── rag_backend_updated.py         # RAG pipeline used by the deployed app
├── indexing_hybrid.py             # Index guideline PDFs in Qdrant
├── guardrails1.py                 # Input safety classification
├── output_guardrails1.py          # Output safety and grounding checks
├── config.py                      # Environment and Streamlit secret lookup
├── Medical_guidelines/            # Source PDF guideline documents
├── requirements.txt               # Python dependencies
├── docker-compose.yml             # Local Qdrant service
└── .env                           # Local secrets, not committed to Git
```

## Requirements

- Python 3.10 or later
- A Groq API key
- Qdrant, either local through Docker or hosted with Qdrant Cloud
- Enough disk space for downloaded embedding and reranker models

## Local Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/somnathdas7033/Medical-RAG-Application.git
cd Medical-RAG-Application

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

For local development, create a `.env` file in the project root:

```env
GROQ_API_KEY=your-groq-api-key
QDRANT_URL=https://your-qdrant-cloud-url
QDRANT_API_KEY=your-qdrant-api-key
```

Do not commit `.env` or expose API keys publicly. The repository's `.gitignore` excludes local secrets.

## Indexing Guideline Documents

The deployed backend expects a Qdrant collection named:

```text
Medical_Guidelines_Hybrid
```

After configuring Qdrant, run the hybrid indexing script once:

```bash
python indexing_hybrid.py
```

This loads PDFs from `Medical_guidelines/`, splits them into chunks, creates dense and sparse embeddings, and uploads the vectors to the configured Qdrant instance. Do not rerun the script against the same collection unless you intend to add or replace data.

## Run Locally

Start the Streamlit application:

```bash
streamlit run streamlit_app_updated.py
```

The application opens at `http://localhost:8501`.

### Optional Local Qdrant

To run Qdrant locally with Docker:

```bash
docker compose up -d
```

For local Qdrant, use this URL in `.env`:

```env
QDRANT_URL=http://localhost:6333
```

For Streamlit Cloud, use a Qdrant Cloud URL instead. Streamlit Cloud cannot access a Qdrant instance running on your computer.

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io).
3. Create an app from the `main` branch.
4. Set the main file to `streamlit_app_updated.py`.
5. In **Settings → Secrets**, add:

```toml
GROQ_API_KEY = "your-groq-api-key"
QDRANT_URL = "https://your-qdrant-cloud-url"
QDRANT_API_KEY = "your-qdrant-api-key"
```

6. Deploy or reboot the application.

The Qdrant Cloud collection must already contain the indexed `Medical_Guidelines_Hybrid` data before the deployed app can retrieve documents.

## Safety Notice

This project provides general educational information from medical guideline documents. It is not medical advice, diagnosis, emergency support, or a substitute for consultation with a licensed healthcare professional. For urgent symptoms or emergencies, contact local emergency services.

## License

No license has been specified for this repository yet. Add a license before distributing the project for reuse.
