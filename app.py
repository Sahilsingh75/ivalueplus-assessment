from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from rag import ServiceError, answer


app = FastAPI(title="Vectra IT Help Desk", description="Ask a question and see the answer and its KB citations.")


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)


class Answer(BaseModel):
    answer: str
    citations: list[str]
    abstained: bool


@app.get("/", include_in_schema=False)
def demo():
    return RedirectResponse("/docs")


@app.post("/api/answer", responses={503: {"description": "The help desk service is unavailable"}})
def answer_question(request: Question) -> Answer:
    try:
        return Answer(**answer(request.question))
    except ServiceError as error:
        raise HTTPException(status_code=503, detail="The IT help desk demo is temporarily unavailable.") from error
