from unstructured.partition.auto import partition
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

folder = input("Enter path to the directory: ")
all_chunks = []

for filename in os.listdir(folder):
    filepath = os.path.join(folder, filename)
    elements = partition(filepath)
    text = "\n".join([str(el) for el in elements])
    chunks = splitter.create_documents([text])
    for chunk in chunks:
        chunk.metadata["source"] = filename
    all_chunks.extend(chunks)

PineconeVectorStore.from_documents(documents=all_chunks, embedding=embeddings, index_name="agentic-rag")
print("done")