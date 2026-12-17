"""FastAPI application for the UdS B.Sc. Informatik Course Advisor."""

from __future__ import annotations

from contextlib import asynccontextmanager
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from app.config import FRONTEND_DIR, Settings, get_settings
from app.llm import CourseAdvisorLLM
from app.models import AskRequest, AskResponse, CourseDetailResponse, GraphData, HealthResponse
from app.retrieval import GraphRetriever, UpstreamServiceError, infer_term


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if not hasattr(app.state, "settings"):
        app.state.settings = settings
    if not hasattr(app.state, "retriever"):
        app.state.retriever = GraphRetriever(app.state.settings)
    if not hasattr(app.state, "advisor_llm"):
        app.state.advisor_llm = CourseAdvisorLLM(app.state.settings)
    try:
        yield
    finally:
        retriever = getattr(app.state, "retriever", None)
        if retriever is not None:
            retriever.close()


app = FastAPI(
    title="UdS Course Advisor (Neo4j GraphRAG)",
    version="1.0.0",
    description="Grounded B.Sc. Informatik course advisor backed by Neo4j 5 vector + graph retrieval.",
    lifespan=lifespan,
)


def _get_retriever(request: Request) -> GraphRetriever:
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        settings = getattr(request.app.state, "settings", get_settings())
        retriever = GraphRetriever(settings)
        request.app.state.retriever = retriever
    return retriever


def _get_llm(request: Request) -> CourseAdvisorLLM:
    advisor_llm = getattr(request.app.state, "advisor_llm", None)
    if advisor_llm is None:
        settings = getattr(request.app.state, "settings", get_settings())
        advisor_llm = CourseAdvisorLLM(settings)
        request.app.state.advisor_llm = advisor_llm
    return advisor_llm


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", get_settings())


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page frontend."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> JSONResponse:
    """Check Neo4j connectivity, loaded course/embedding counts, and OpenAI key presence."""
    retriever = _get_retriever(request)
    settings = _get_settings(request)
    openai_ok = settings.has_openai_key()
    try:
        counts = retriever.health_check()
        payload = HealthResponse(
            status="ok",
            neo4j="connected",
            courses_loaded=counts["total"],
            embeddings_loaded=counts["embedded"],
            openai_configured=openai_ok,
        )
        return JSONResponse(status_code=200, content=payload.model_dump())
    except UpstreamServiceError:
        payload = HealthResponse(
            status="degraded",
            neo4j="unreachable",
            courses_loaded=0,
            embeddings_loaded=0,
            openai_configured=openai_ok,
        )
        return JSONResponse(status_code=503, content=payload.model_dump())


def _is_no_match_answer(answer: str) -> bool:
    """Return True when the LLM indicates no matching Informatik/Math course exists."""
    low = answer.lower()
    markers = (
        "no matching course was found",
        "no matching courses were found",
        "no matching course in the uds",
        "kein passender kurs",
        "keine passenden kurse",
        "keinen passenden kurs",
    )
    return any(marker in low for marker in markers)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    """Embed question, retrieve Neo4j vector+graph candidates, and synthesize grounded advice."""
    started = time.perf_counter()
    retriever = _get_retriever(request)
    advisor_llm = _get_llm(request)
    preferred_term = infer_term(payload.semester, payload.term)

    try:
        query_embedding = retriever.embed_query(payload.question)
        courses, graph = retriever.retrieve_graph(
            query_embedding=query_embedding,
            question=payload.question,
            semester=payload.semester,
            preferred_term=preferred_term,
            top_k=5,
        )
        if not courses:
            counts = retriever.health_check()
            if counts["total"] > 0 and counts["embedded"] == 0:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Course embeddings are not loaded in Neo4j yet. "
                        "Add OPENAI_API_KEY to .env and restart the api container (or run `python -m scripts.load`)."
                    ),
                )
        answer = advisor_llm.generate_answer(
            question=payload.question,
            semester=payload.semester,
            preferred_term=preferred_term,
            courses=courses,
            language=payload.language,
        )
        if _is_no_match_answer(answer):
            courses = []
            graph = GraphData()
    except UpstreamServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return AskResponse(
        answer=answer,
        courses=courses,
        graph=graph,
        inferred_term=preferred_term or "any",
        latency_ms=elapsed_ms,
    )


@app.get("/course/{name}", response_model=CourseDetailResponse)
def get_course(name: str, request: Request) -> CourseDetailResponse:
    """Return a course node, direct prerequisites, dependents, and 1..3-hop study path."""
    retriever = _get_retriever(request)
    try:
        detail = retriever.get_course_detail(name)
    except UpstreamServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Course '{name}' not found.")
    return detail


@app.get("/courses")
def list_courses(request: Request) -> list[dict[str, Any]]:
    """Return sorted catalogue metadata for inspection."""
    retriever = _get_retriever(request)
    try:
        return retriever.list_courses()
    except UpstreamServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
