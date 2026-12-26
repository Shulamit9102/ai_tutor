import os
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()
MODEL = os.getenv("OPENAI_MODEL")
client = OpenAI()

app = FastAPI(title="Smart Tutor")

EXPERT_ROLE = (
    "You are an expert cooking and culinary tutor. Answer clearly and accurately. "
    "Answer ONLY questions about cooking, baking, ingredients, kitchen techniques and food preparation. "
    "If the question is outside this field, reply briefly that it is outside your area of expertise."
)

QUIZ_ROLE = (
    "You are a cooking quiz generator. Given a cooking topic (and optionally a difficulty level), "
    "invent exactly ONE practice question about cooking. Return only the question, without the answer."
)

EVALUATOR_ROLE = (
    "You are a strict but fair cooking evaluator. You get a cooking question and a student's answer. "
    "Give a score from 0 to 100, short verbal feedback, and the correct answer."
)
class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str

class QuestionRequest(BaseModel):
    topic: str
    difficulty: Optional[str] = None

class QuestionResponse(BaseModel):
    question: str

class EvaluateRequest(BaseModel):
    question: str
    user_answer: str

class Eval(BaseModel):
    score: int = Field(ge=0, le=100)
    feedback: str
    correct_answer: str

class EvaluateResponse(BaseModel):
    score: int
    feedback: str
    correct_answer: Optional[str] = None

@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    resp = client.responses.create(
        model=MODEL,
        input=req.question,
        instructions=EXPERT_ROLE,
    )
    return {"answer": resp.output_text}
@app.post("/question", response_model=QuestionResponse)
async def generate_question(req: QuestionRequest):
    user_input = req.topic
    if req.difficulty:
        user_input += f" (difficulty: {req.difficulty})"

    resp = client.responses.create(
        model=MODEL,
        input=user_input,
        instructions=QUIZ_ROLE,
    )
    return {"question": resp.output_text}
@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate(req: EvaluateRequest):
    resp = client.responses.parse(
        model=MODEL,
        input=f"Question: {req.question}\nStudent answer: {req.user_answer}",
        instructions=EVALUATOR_ROLE,
        text_format=Eval,
    )
    result = resp.output_parsed

    correct = result.correct_answer if result.score < 80 else None

    return {
        "score": result.score,
        "feedback": result.feedback,
        "correct_answer": correct,
    }