# Agentic RAG - Production

A production-grade Agentic RAG system with intelligent routing, multi-document support, and a REST API.

## Stack

- **LangGraph** for agentic routing with StateGraph
- **Unstructured.io** for document parsing (PDF, DOCX, PPTX, and more)
- **Pinecone** for vector database
- **OpenAI** for embeddings and LLM (gpt-4o-mini, text-embedding-3-small)
- **DuckDuckGo** for web search
- **FastAPI** for REST API

## How it works

The router LLM decides whether to answer from:

- **RAG** retrieves relevant chunks from Pinecone
- **Web** searches the web for real-time information
- **Direct** answers general knowledge questions directly

## Setup

1. Clone the repo
2. Install dependencies

```
pip install -r requirements.txt
```

3. Add a `.env` file

```
OPENAI_API_KEY=your_key
PINECONE_API_KEY=your_key
```

4. Ingest documents

```
python ingest.py
```

5. Run CLI

```
python main.py
```

6. Run API

```
uvicorn api:app --reload
```

## API

POST `/question`

```json
{"question": "your question here"}
```