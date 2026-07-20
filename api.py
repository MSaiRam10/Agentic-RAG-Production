from main import agent
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

class QuestionRequest(BaseModel):
    question: str

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins = ["*"],
    allow_methods = ["*"],
    allow_headers = ["*"],
)

@app.post("/question")
def user_question(request: QuestionRequest):
    answer = agent.invoke({
        "question": request.question,
        "documents": "",
        "web_results": "",
        "answer": "",
        "route": "",
    })
    return {"answer": answer["answer"]}