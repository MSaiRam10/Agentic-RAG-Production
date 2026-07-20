from langgraph.graph import StateGraph, END
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
import os
from typing import TypedDict

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")

llm = ChatOpenAI(model="gpt-4o-mini")
search = DuckDuckGoSearchRun()

class AgenticRag(TypedDict):
    question: str
    documents: str
    web_results: str
    answer: str
    route: str

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = PineconeVectorStore(index_name="agentic-rag", embedding=embeddings)
retriever = vectorstore.as_retriever(search_type="similarity",search_kwargs={"k": 20})

def router(state: AgenticRag):
    question = state["question"]
    answer = llm.invoke(f"""
    You are a router. Given the question, respond with exactly one word.

    ALWAYS choose rag first unless the question is CLEARLY about real-time data (live prices, today's weather, breaking news happening right now) or simple math/greetings.

    When in doubt, choose rag.

    rag - documents, schedules, agreements, reports, historical data, any factual question
    web - ONLY for live/real-time information
    direct - ONLY for math or greetings

    Question: {question}

    Respond with only one word: rag, web, or direct
    """)
    return {"route": answer.content.strip().lower()}

#rag_node
def rag_node(state: AgenticRag):
    question = state["question"]
    documents = retriever.invoke(question)
    context = ""
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        context += f"[Source: {source}]\n{doc.page_content}\n\n"
    answer = llm.invoke(f"""
    Answer the question based on the given question and the context.
    Question: {question}
    Context: {context}
    """)
    return {"answer": answer.content}

#web_node
def web_node(state: AgenticRag):
    question = state["question"]
    results = search.invoke(question)
    answer = llm.invoke(f"""
    Answer the question based onb the question and the following web results.
    Question: {question}
    Results: {results}
    """)
    return {"answer": answer.content}

#direct_node
def direct_node(state: AgenticRag):
    question = state["question"]
    answer = llm.invoke(question)
    return {"answer": answer.content}

graph = StateGraph(AgenticRag)

graph.add_node("router", router)
graph.add_node("rag", rag_node)
graph.add_node("web", web_node)
graph.add_node("direct", direct_node)

graph.set_entry_point("router")
graph.add_conditional_edges("router", lambda state: state["route"])
graph.add_edge("rag", END)
graph.add_edge("web", END)
graph.add_edge("direct", END)

agent = graph.compile()

def main():
    while True:
        question = input("Enter a question: ")
        if question.lower() == "exit":
            break
        answer = agent.invoke({
            "question": question,
            "documents": "",
            "web_results": "",
            "answer": "",
            "route": "",
        })
        print(answer["answer"])
        print(answer["route"])

if __name__ == "__main__":
    main()