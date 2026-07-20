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

3. Create a Pinecone index

   - Go to pinecone.io and create a free account
   - Create a new index with the following settings:
     - Name: `agentic-rag`
     - Vector type: Dense
     - Dimensions: `1536`
     - Metric: `cosine`
     - Cloud: AWS, Region: us-east-1

4. Add a `.env` file

```
OPENAI_API_KEY=your_openai_key
PINECONE_API_KEY=your_pinecone_key
```

5. Add documents to a folder on your machine

6. Ingest documents

```
python ingest.py
```

Enter the path to your documents folder when prompted.

7. Run CLI

```
python main.py
```

8. Run API

```
uvicorn api:app --reload
```

API docs available at `http://localhost:8000/docs`

## API

POST `/question`

```json
{"question": "your question here"}
```

Response:

```json
{"answer": "answer here"}
```
