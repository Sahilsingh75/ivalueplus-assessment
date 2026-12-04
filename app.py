import os
from pathlib import Path
from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from rag import ServiceError, answer


app = FastAPI(title="Vectra IT Help Desk", description="Ask a question and see the answer and its KB citations.")
demo_bearer = HTTPBearer(auto_error=False, scheme_name="DemoAccessToken")
demo_files = Path(__file__).resolve().parent / "web"
app.mount("/demo-assets", StaticFiles(directory=demo_files), name="demo_assets")


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)


class Answer(BaseModel):
    answer: str
    citations: list[str]
    abstained: bool


def require_demo_access(credentials: Annotated[HTTPAuthorizationCredentials | None, Security(demo_bearer)]):
    token = os.getenv("DEMO_ACCESS_TOKEN", "")
    if os.getenv("VERCEL") != "1" and not token:
        return
    if not token:
        raise HTTPException(status_code=503, detail="Hosted demo access is not configured.")

    supplied = credentials.credentials if credentials else ""
    if not compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(status_code=401, detail="Enter the demo access token.",
                            headers={"WWW-Authenticate": "Bearer"})
    if not os.getenv("DATABASE_URL"):
        raise HTTPException(status_code=503, detail="The hosted knowledge base is not configured.")


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(demo_files / "index.html", headers={
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        ),
    })


@app.post(
    "/api/answer",
    dependencies=[Depends(require_demo_access)],
    responses={401: {"description": "A demo access token is required"},
               503: {"description": "The help desk service is unavailable"}},
)
def answer_question(request: Question) -> Answer:
    try:
        return Answer(**answer(request.question))
    except ServiceError as error:
        raise HTTPException(status_code=503, detail="The IT help desk demo is temporarily unavailable.") from error
