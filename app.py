from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any

from db import get_vector_db, get_hybrid_retriever
from agent import build_self_correction_agent, ask


class QueryRequest(BaseModel):
    question: str
    include_trace: bool = True


class QueryResponse(BaseModel):
    answer: str
    trace: list[dict[str, Any]] | None = None


app = FastAPI(title="AI AGENT FOR RETRIEVAL-ENHANCED QUESTION ANSWERING", version="1.0")


@app.on_event("startup")
def startup_event():
    global graph
    db = get_vector_db()
    retriever = get_hybrid_retriever(
        db,
        k=40,
        rerank_top_n=15,
        use_multi_query=True,
        use_rerank=True,
        llm_temperature=0.3,
        llm_think=True,
    )
    graph = build_self_correction_agent(retriever, strict=True, max_attempts=3)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if req.include_trace:
        result = ask(graph, req.question, collect_trace=True)
        return QueryResponse(answer=result["answer"], trace=result["trace"])

    answer = ask(graph, req.question)
    return QueryResponse(answer=answer, trace=None)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

