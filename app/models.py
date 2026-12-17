"""Pydantic request and response models for the UdS Course Advisor API."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class PrereqItem(BaseModel):
    """Prerequisite relationship attached to a course."""

    name: str
    type: Literal["required", "recommended"]


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    question: str = Field(..., min_length=2, max_length=2000)
    semester: int | None = Field(default=None, ge=1, le=6)
    language: Literal["en", "de"] | None = None
    term: Literal["winter", "summer"] | None = None


class CourseCard(BaseModel):
    """Course summary returned to the UI and answer synthesizer."""

    name: str
    cp: int
    semester: int | None = None
    description: str
    term: str | None = None
    area: str | None = None
    chair: str | None = None
    score: float
    languages_taught: list[str] = Field(default_factory=list)
    languages_used: list[str] = Field(default_factory=list)
    prerequisites: list[PrereqItem] = Field(default_factory=list)
    prereq_chain: list[str] = Field(default_factory=list)
    via_graph: bool = False
    term_fit: bool = True


class GraphNode(BaseModel):
    """Node in the returned subgraph for visualization."""

    id: str
    label: str
    group: Literal["course", "prereq", "area", "chair", "term"]
    meta: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """Directed edge in the returned subgraph."""

    source: str
    target: str
    label: str
    type: str | None = None


class GraphData(BaseModel):
    """Subgraph of courses, prerequisites, areas, chairs, and terms."""

    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class AskResponse(BaseModel):
    """Response payload for POST /ask."""

    answer: str
    courses: list[CourseCard]
    graph: GraphData
    inferred_term: str
    latency_ms: int


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok", "degraded"]
    neo4j: Literal["connected", "unreachable"]
    courses_loaded: int
    embeddings_loaded: int
    openai_configured: bool


class CourseDetailResponse(BaseModel):
    """Response payload for GET /course/{name}."""

    name: str
    cp: int
    semester: int | None = None
    description: str
    term: str | None = None
    area: str | None = None
    chair: str | None = None
    languages_taught: list[str] = Field(default_factory=list)
    languages_used: list[str] = Field(default_factory=list)
    prerequisites: list[PrereqItem] = Field(default_factory=list)
    required_by: list[PrereqItem] = Field(default_factory=list)
    study_path: GraphData
