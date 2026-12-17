"""Idempotent Neo4j loader: constraints, vector index, cached embeddings, and graph MERGE."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from neo4j import Driver, GraphDatabase

from app.config import DATA_DIR, Settings, get_settings

SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE CONSTRAINT course_name IF NOT EXISTS FOR (c:Course) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT area_name IF NOT EXISTS FOR (a:Area) REQUIRE a.name IS UNIQUE",
    "CREATE CONSTRAINT chair_name IF NOT EXISTS FOR (h:Chair) REQUIRE h.name IS UNIQUE",
    "CREATE CONSTRAINT term_name IF NOT EXISTS FOR (t:Term) REQUIRE t.name IS UNIQUE",
    (
        "CREATE VECTOR INDEX course_embedding IF NOT EXISTS FOR (c:Course) ON (c.embedding) "
        "OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}}"
    ),
)

MERGE_NODES_CYPHER = """
UNWIND $rows AS row
MERGE (c:Course {name: row.name})
SET c.cp = row.cp,
    c.semester = row.recommended_semester,
    c.description = row.description,
    c.languages_taught = row.languages_taught,
    c.languages_used = row.languages_used
FOREACH (_ IN CASE WHEN row.embedding IS NOT NULL THEN [1] ELSE [] END |
    SET c.embedding = row.embedding
)
FOREACH (a_name IN CASE WHEN row.area IS NOT NULL THEN [row.area] ELSE [] END |
    MERGE (a:Area {name: a_name})
    MERGE (c)-[:BELONGS_TO]->(a)
)
FOREACH (h_name IN CASE WHEN row.chair IS NOT NULL THEN [row.chair] ELSE [] END |
    MERGE (h:Chair {name: h_name})
    MERGE (c)-[:OFFERED_BY]->(h)
)
FOREACH (t_name IN CASE WHEN row.term IS NOT NULL THEN [row.term] ELSE [] END |
    MERGE (t:Term {name: t_name})
    MERGE (c)-[:OFFERED_IN]->(t)
)
"""

MERGE_PREREQS_CYPHER = """
UNWIND $rows AS row
MATCH (c:Course {name: row.source})
MATCH (p:Course {name: row.target})
MERGE (c)-[r:REQUIRES]->(p)
SET r.type = row.type
"""


def build_embedding_text(course: dict[str, Any]) -> str:
    """Build exact text representation embedded for course vector search."""
    area = course.get("area") or "Other"
    parts = [f"{course['name']}. Area: {area}."]
    taught = course.get("languages_taught") or []
    used = course.get("languages_used") or []
    if taught:
        parts.append(f"Programming languages taught: {', '.join(taught)}.")
    if used:
        parts.append(f"Programming languages and tools used: {', '.join(used)}.")
    parts.append(course["description"])
    return " ".join(parts)


def load_courses(courses_path: Path) -> list[dict[str, Any]]:
    """Load validated course records from JSON."""
    data = json.loads(courses_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {courses_path}")
    return data


def load_or_compute_embeddings(
    courses: list[dict[str, Any]],
    cache_path: Path,
    settings: Settings,
    client: Any | None = None,
    batch_size: int = 50,
    skip_embeddings: bool = False,
    force_embeddings: bool = False,
) -> tuple[dict[str, list[float]], int, int]:
    """Load cached embeddings and compute missing ones in batches of <= 50."""
    cache: dict[str, list[float]] = {}
    if cache_path.exists() and not force_embeddings:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            cache = {
                k: v for k, v in raw.items() if isinstance(v, list) and len(v) == 1536
            }

    missing = [c for c in courses if c["name"] not in cache]
    cached_count = len(courses) - len(missing)
    computed_count = 0

    if missing and not skip_embeddings:
        if client is None and settings.has_openai_key():
            from openai import OpenAI

            client = OpenAI(
                api_key=settings.api_key_value(),
                base_url=settings.openai_base_url,
            )

        if client is None:
            print(
                f"[load] Warning: OPENAI_API_KEY is not set; {len(missing)} course embeddings "
                "are not cached yet. Loading graph structure without vector embeddings.",
                file=sys.stderr,
            )
            return cache, cached_count, 0

        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            texts = [build_embedding_text(course) for course in batch]
            resp = client.embeddings.create(model=settings.embed_model, input=texts)
            for course, item in zip(batch, resp.data):
                cache[course["name"]] = list(item.embedding)
                computed_count += 1

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(cache_path)

    return cache, cached_count, computed_count


def wait_for_neo4j(
    driver: Driver,
    max_retries: int = 30,
    delay: float = 2.0,
) -> None:
    """Wait until Neo4j Bolt responds to connectivity verification."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            driver.verify_connectivity()
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_retries:
                print(
                    f"[load] Waiting for Neo4j ({attempt}/{max_retries})...",
                    file=sys.stderr,
                )
                time.sleep(delay)
    raise RuntimeError(f"Neo4j did not become ready after {max_retries} attempts") from last_exc


def ensure_schema(driver: Driver) -> None:
    """Create uniqueness constraints and the Neo4j 5 cosine vector index."""
    with driver.session() as session:
        for stmt in SCHEMA_STATEMENTS:
            session.run(stmt).consume()


def load_graph(
    driver: Driver,
    courses: list[dict[str, Any]],
    embeddings: dict[str, list[float]],
) -> tuple[int, int]:
    """Idempotently MERGE all course nodes, metadata nodes, and prerequisite edges."""
    course_names = {c["name"] for c in courses}
    node_rows: list[dict[str, Any]] = []
    prereq_rows: list[dict[str, Any]] = []

    for course in courses:
        node_rows.append(
            {
                "name": course["name"],
                "cp": int(course["cp"]),
                "recommended_semester": course.get("recommended_semester"),
                "description": course["description"],
                "languages_taught": list(course.get("languages_taught") or []),
                "languages_used": list(course.get("languages_used") or []),
                "area": course.get("area"),
                "chair": course.get("chair"),
                "term": course.get("term"),
                "embedding": embeddings.get(course["name"]),
            }
        )
        for prereq in course.get("prerequisites", []):
            target = prereq["name"]
            if target not in course_names:
                raise ValueError(
                    f"Dangling prerequisite '{target}' on course '{course['name']}'"
                )
            prereq_rows.append(
                {
                    "source": course["name"],
                    "target": target,
                    "type": prereq.get("type", "recommended"),
                }
            )

    with driver.session() as session:
        session.run(MERGE_NODES_CYPHER, rows=node_rows).consume()
        if prereq_rows:
            session.run(MERGE_PREREQS_CYPHER, rows=prereq_rows).consume()
        if embeddings:
            try:
                session.run("CALL db.awaitIndex('course_embedding', 60)").consume()
            except Exception:  # noqa: BLE001
                pass

    return len(node_rows), len(prereq_rows)


def run_load(
    courses_path: Path,
    embeddings_path: Path,
    settings: Settings | None = None,
    driver: Driver | None = None,
    openai_client: Any | None = None,
    batch_size: int = 50,
    skip_embeddings: bool = False,
    force_embeddings: bool = False,
    embeddings_only: bool = False,
) -> dict[str, int]:
    """Execute schema setup, embedding caching, and two-pass idempotent Neo4j load."""
    cfg = settings or get_settings()
    courses = load_courses(courses_path)
    embeddings, cached_count, computed_count = load_or_compute_embeddings(
        courses=courses,
        cache_path=embeddings_path,
        settings=cfg,
        client=openai_client,
        batch_size=batch_size,
        skip_embeddings=skip_embeddings,
        force_embeddings=force_embeddings,
    )

    if embeddings_only:
        return {
            "courses_merged": 0,
            "prereqs_merged": 0,
            "embeddings_cached": cached_count,
            "embeddings_computed": computed_count,
        }

    own_driver = driver is None
    active_driver = driver or GraphDatabase.driver(
        cfg.neo4j_uri,
        auth=(cfg.neo4j_user, cfg.neo4j_password),
    )
    try:
        wait_for_neo4j(active_driver)
        ensure_schema(active_driver)
        courses_merged, prereqs_merged = load_graph(active_driver, courses, embeddings)
    finally:
        if own_driver:
            active_driver.close()

    return {
        "courses_merged": courses_merged,
        "prereqs_merged": prereqs_merged,
        "embeddings_cached": cached_count,
        "embeddings_computed": computed_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently load UdS courses and cached embeddings into Neo4j 5."
    )
    parser.add_argument(
        "--courses",
        type=Path,
        default=DATA_DIR / "courses.json",
        help="Path to courses.json (default: data/courses.json).",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DATA_DIR / "embeddings.json",
        help="Path to embeddings.json cache (default: data/embeddings.json).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Max embedding texts per OpenAI API request (default: 50).",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Load graph structure without generating missing embeddings.",
    )
    parser.add_argument(
        "--force-embeddings",
        action="store_true",
        help="Recompute all course embeddings and overwrite cache.",
    )
    parser.add_argument(
        "--embeddings-only",
        action="store_true",
        help="Only refresh data/embeddings.json without connecting to Neo4j.",
    )
    args = parser.parse_args(argv)

    stats = run_load(
        courses_path=args.courses,
        embeddings_path=args.embeddings,
        batch_size=args.batch_size,
        skip_embeddings=args.skip_embeddings,
        force_embeddings=args.force_embeddings,
        embeddings_only=args.embeddings_only,
    )
    print(
        "[load] Complete: "
        f"{stats['courses_merged']} courses, "
        f"{stats['prereqs_merged']} prerequisite edges, "
        f"{stats['embeddings_cached']} cached embeddings, "
        f"{stats['embeddings_computed']} newly computed embeddings."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
