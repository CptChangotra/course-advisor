"""Neo4j GraphRAG retrieval: vector index lookup, term/semester ranking, and 1..3-hop prereqs."""

from __future__ import annotations

from collections import deque
import re
from typing import Any

from neo4j import Driver, GraphDatabase

from app.config import Settings
from app.models import (
    CourseCard,
    CourseDetailResponse,
    GraphData,
    GraphEdge,
    GraphNode,
    PrereqItem,
)

VECTOR_CANDIDATES_CYPHER = """
CALL db.index.vector.queryNodes('course_embedding', $k, $query_embedding)
YIELD node AS c, score
OPTIONAL MATCH (c)-[:OFFERED_IN]->(t:Term)
OPTIONAL MATCH (c)-[:BELONGS_TO]->(a:Area)
OPTIONAL MATCH (c)-[:OFFERED_BY]->(h:Chair)
OPTIONAL MATCH (c)-[r:REQUIRES]->(p:Course)
RETURN c.name AS name,
       c.cp AS cp,
       c.semester AS semester,
       c.description AS description,
       coalesce(c.languages_taught, []) AS languages_taught,
       coalesce(c.languages_used, []) AS languages_used,
       t.name AS term,
       a.name AS area,
       h.name AS chair,
       score,
       [x IN collect(DISTINCT CASE WHEN p IS NOT NULL THEN {name: p.name, type: r.type} END)
        WHERE x IS NOT NULL] AS prerequisites
ORDER BY score DESC
"""

KEYWORD_CANDIDATES_CYPHER = """
MATCH (c:Course)
WHERE any(lang IN $langs WHERE
    lang IN [x IN coalesce(c.languages_taught, []) | toLower(x)]
    OR lang IN [x IN coalesce(c.languages_used, []) | toLower(x)]
)
OPTIONAL MATCH (c)-[:OFFERED_IN]->(t:Term)
OPTIONAL MATCH (c)-[:BELONGS_TO]->(a:Area)
OPTIONAL MATCH (c)-[:OFFERED_BY]->(h:Chair)
OPTIONAL MATCH (c)-[r:REQUIRES]->(p:Course)
RETURN c.name AS name,
       c.cp AS cp,
       c.semester AS semester,
       c.description AS description,
       coalesce(c.languages_taught, []) AS languages_taught,
       coalesce(c.languages_used, []) AS languages_used,
       t.name AS term,
       a.name AS area,
       h.name AS chair,
       0.65 AS score,
       [x IN collect(DISTINCT CASE WHEN p IS NOT NULL THEN {name: p.name, type: r.type} END)
        WHERE x IS NOT NULL] AS prerequisites
"""

AREA_CANDIDATES_CYPHER = """
MATCH (c:Course)-[:BELONGS_TO]->(a:Area)
WHERE a.name IN $areas
OPTIONAL MATCH (c)-[:OFFERED_IN]->(t:Term)
OPTIONAL MATCH (c)-[:OFFERED_BY]->(h:Chair)
OPTIONAL MATCH (c)-[r:REQUIRES]->(p:Course)
RETURN c.name AS name,
       c.cp AS cp,
       c.semester AS semester,
       c.description AS description,
       coalesce(c.languages_taught, []) AS languages_taught,
       coalesce(c.languages_used, []) AS languages_used,
       t.name AS term,
       a.name AS area,
       h.name AS chair,
       0.72 AS score,
       [x IN collect(DISTINCT CASE WHEN p IS NOT NULL THEN {name: p.name, type: r.type} END)
        WHERE x IS NOT NULL] AS prerequisites
"""

PREREQ_CHAIN_CYPHER = """
UNWIND $names AS course_name
MATCH path = (c:Course {name: course_name})-[:REQUIRES*1..3]->(p:Course)
UNWIND relationships(path) AS rel
WITH DISTINCT startNode(rel) AS src, endNode(rel) AS dst, rel.type AS rel_type
OPTIONAL MATCH (dst)-[:OFFERED_IN]->(dt:Term)
OPTIONAL MATCH (dst)-[:BELONGS_TO]->(da:Area)
OPTIONAL MATCH (dst)-[:OFFERED_BY]->(dh:Chair)
RETURN src.name AS source,
       dst.name AS target,
       rel_type AS type,
       dst.cp AS target_cp,
       dst.semester AS target_semester,
       dst.description AS target_description,
       dt.name AS target_term,
       da.name AS target_area,
       dh.name AS target_chair
"""

HEALTH_CYPHER = """
MATCH (c:Course)
RETURN count(c) AS total, count(c.embedding) AS embedded
"""

COURSE_DETAIL_CYPHER = """
MATCH (c:Course {name: $name})
OPTIONAL MATCH (c)-[:OFFERED_IN]->(t:Term)
OPTIONAL MATCH (c)-[:BELONGS_TO]->(a:Area)
OPTIONAL MATCH (c)-[:OFFERED_BY]->(h:Chair)
OPTIONAL MATCH (c)-[r:REQUIRES]->(p:Course)
OPTIONAL MATCH (d:Course)-[dr:REQUIRES]->(c)
RETURN c.name AS name,
       c.cp AS cp,
       c.semester AS semester,
       c.description AS description,
       coalesce(c.languages_taught, []) AS languages_taught,
       coalesce(c.languages_used, []) AS languages_used,
       t.name AS term,
       a.name AS area,
       h.name AS chair,
       [x IN collect(DISTINCT CASE WHEN p IS NOT NULL THEN {name: p.name, type: r.type} END)
        WHERE x IS NOT NULL] AS prerequisites,
       [x IN collect(DISTINCT CASE WHEN d IS NOT NULL THEN {name: d.name, type: dr.type} END)
        WHERE x IS NOT NULL] AS required_by
"""

LIST_COURSES_CYPHER = """
MATCH (c:Course)
OPTIONAL MATCH (c)-[:OFFERED_IN]->(t:Term)
OPTIONAL MATCH (c)-[:BELONGS_TO]->(a:Area)
RETURN c.name AS name,
       c.cp AS cp,
       c.semester AS semester,
       t.name AS term,
       a.name AS area
ORDER BY c.name ASC
"""


class UpstreamServiceError(RuntimeError):
    """Sanitized upstream Neo4j or OpenAI connectivity/configuration error."""

    def __init__(self, service: str, detail: str) -> None:
        self.service = service
        super().__init__(f"{service} error: {detail}")


def _sanitize_detail(exc: Exception, secret: str) -> str:
    msg = str(exc) or type(exc).__name__
    if secret:
        msg = msg.replace(secret, "***")
    return msg[:300]


def infer_term(
    semester: int | None = None,
    explicit_term: str | None = None,
) -> str | None:
    """Resolve explicit term or infer from semester (odd=winter, even=summer); None means any term."""
    if explicit_term in ("winter", "summer"):
        return explicit_term
    if semester is not None:
        return "winter" if semester % 2 == 1 else "summer"
    return None


def _is_term_fit(course_term: str | None, preferred_term: str | None) -> bool:
    if preferred_term is None:
        return True
    return course_term is None or course_term == "both" or course_term == preferred_term


_SECURITY_HACKING_RE = re.compile(
    r"\b(?:hack(?:ing|er|ers)?|cyber\s*security|cysec|infosec|pentest(?:ing)?|"
    r"penetration\s+testing|exploit(?:s|ation)?|vulnerabilit(?:y|ies)|malware|ctf|"
    r"it-?sicherheit)\b",
    re.IGNORECASE,
)


def extract_query_areas(question: str) -> set[str]:
    """Detect colloquial CS/domain terms that map directly to catalogue areas."""
    if _SECURITY_HACKING_RE.search(question):
        return {"Security"}
    return set()


def extract_query_languages(question: str) -> set[str]:
    """Detect explicit programming languages or tools requested in a user question."""
    if not question:
        return set()
    low = question.lower()
    langs: set[str] = set()
    checks: list[tuple[str, str]] = [
        ("java", r"\bjava\b"),
        ("python", r"\bpython\b"),
        ("c++", r"(?<![a-z0-9])c\+\+(?![a-z0-9])"),
        ("ocaml", r"\bocaml\b"),
        ("rust", r"\brust\b"),
        ("pseuco", r"\bpseuco\b"),
        ("risc-v assembly", r"\brisc-?v\b|\bassembly\b"),
        ("sql", r"\bsql\b"),
        ("postgresql", r"\bpostgres(?:ql)?\b"),
        ("mongodb", r"\bmongodb\b"),
        ("spark", r"\bspark\b"),
        ("flink", r"\bflink\b"),
        ("mapreduce", r"\bmapreduce\b"),
        ("hadoop", r"\bhadoop\b"),
        ("opengl", r"\bopengl\b"),
        ("glsl", r"\bglsl\b"),
        ("jupyter", r"\bjupyter\b"),
        ("uml", r"\buml\b"),
    ]
    for label, pat in checks:
        if re.search(pat, low):
            langs.add(label)

    # Case-sensitive or context-guarded checks for Go, C, and R to avoid English stopword collisions.
    if re.search(r"\bgolang\b|(?:learn|teach(?:es|ing)?|in|using|with|language)\s+go\b|\bGo\b", question):
        langs.add("go")
    if re.search(
        r"(?<![A-Za-z0-9+#])(?:learn|teach(?:es|ing)?|know|using|with|in|language)\s+[cC](?![A-Za-z0-9+#])"
        r"|\b[cC]\s+(?:programming|language|code|pointers)\b",
        question,
    ):
        langs.add("c")
    if re.search(
        r"(?<![A-Za-z0-9])(?:learn|teach(?:es|ing)?|know|using|with|in|language)\s+[rR]\b"
        r"|\b[rR]\s+(?:programming|language|studio)\b",
        question,
    ):
        langs.add("r")
    return langs


def _is_prereq_intent(question: str) -> bool:
    low = question.lower()
    return any(
        kw in low
        for kw in (
            "prerequisite",
            "prereq",
            "before taking",
            "need first",
            "prepare for",
            "requirements for",
            "voraussetzung",
            "brauche ich",
            "davor",
        )
    )


def _normalize_prereq_list(raw: list[dict[str, Any]] | None) -> list[PrereqItem]:
    items: list[PrereqItem] = []
    seen: set[str] = set()
    for row in raw or []:
        name = row.get("name")
        if not name or name in seen:
            continue
        seen.add(name)
        ptype = "required" if row.get("type") == "required" else "recommended"
        items.append(PrereqItem(name=name, type=ptype))
    items.sort(key=lambda p: (0 if p.type == "required" else 1, p.name))
    return items


class GraphRetriever:
    """Manages Neo4j vector + graph retrieval and OpenAI query embeddings."""

    def __init__(
        self,
        settings: Settings,
        driver: Driver | None = None,
        openai_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self._owns_driver = driver is None
        self._driver = driver
        self._openai_client = openai_client

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
        return self._driver

    def close(self) -> None:
        if self._owns_driver and self._driver is not None:
            self._driver.close()
            self._driver = None

    def _get_openai_client(self) -> Any:
        if not self.settings.has_openai_key():
            raise UpstreamServiceError(
                "OpenAI",
                "OPENAI_API_KEY is not configured. Add your key to .env and restart.",
            )
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(
                api_key=self.settings.api_key_value(),
                base_url=self.settings.openai_base_url,
                timeout=20.0,
                max_retries=1,
            )
        return self._openai_client

    def health_check(self) -> dict[str, int]:
        """Verify Neo4j connectivity and return course + embedding counts."""
        try:
            with self.driver.session() as session:
                record = session.run(HEALTH_CYPHER).single()
                if record is None:
                    return {"total": 0, "embedded": 0}
                return {
                    "total": int(record["total"]),
                    "embedded": int(record["embedded"]),
                }
        except Exception as exc:  # noqa: BLE001
            raise UpstreamServiceError(
                "Neo4j",
                _sanitize_detail(exc, self.settings.neo4j_password),
            ) from exc

    def embed_query(self, text: str) -> list[float]:
        """Embed the student's question using the configured embedding model."""
        client = self._get_openai_client()
        try:
            resp = client.embeddings.create(model=self.settings.embed_model, input=[text])
            return list(resp.data[0].embedding)
        except UpstreamServiceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise UpstreamServiceError(
                "OpenAI",
                _sanitize_detail(exc, self.settings.api_key_value()),
            ) from exc

    def retrieve_vector_only(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[CourseCard]:
        """Pure vector-similarity baseline without graph expansion or re-ranking."""
        try:
            with self.driver.session() as session:
                rows = [
                    dict(r)
                    for r in session.run(
                        VECTOR_CANDIDATES_CYPHER,
                        k=top_k,
                        query_embedding=query_embedding,
                    )
                ]
        except Exception as exc:  # noqa: BLE001
            raise UpstreamServiceError(
                "Neo4j",
                _sanitize_detail(exc, self.settings.neo4j_password),
            ) from exc

        return [
            CourseCard(
                name=row["name"],
                cp=int(row["cp"]),
                semester=row.get("semester"),
                description=row["description"],
                term=row.get("term"),
                area=row.get("area"),
                chair=row.get("chair"),
                score=round(float(row["score"]), 4),
                languages_taught=list(row.get("languages_taught") or []),
                languages_used=list(row.get("languages_used") or []),
                prerequisites=_normalize_prereq_list(row.get("prerequisites")),
            )
            for row in rows[:top_k]
        ]

    def retrieve_graph(
        self,
        query_embedding: list[float],
        question: str = "",
        semester: int | None = None,
        preferred_term: str | None = None,
        top_k: int = 5,
    ) -> tuple[list[CourseCard], GraphData]:
        """Run hybrid vector + language/keyword + graph retrieval with optional term/semester ranking."""
        query_langs = extract_query_languages(question)
        query_areas = extract_query_areas(question)
        try:
            with self.driver.session() as session:
                vector_rows = [
                    dict(r)
                    for r in session.run(
                        VECTOR_CANDIDATES_CYPHER,
                        k=15,
                        query_embedding=query_embedding,
                    )
                ]
                kw_rows: list[dict[str, Any]] = []
                if query_langs:
                    kw_rows = [
                        dict(r)
                        for r in session.run(
                            KEYWORD_CANDIDATES_CYPHER,
                            langs=sorted(query_langs),
                        )
                    ]
                area_rows: list[dict[str, Any]] = []
                if query_areas:
                    area_rows = [
                        dict(r)
                        for r in session.run(
                            AREA_CANDIDATES_CYPHER,
                            areas=sorted(query_areas),
                        )
                    ]
                all_seed_names = list(
                    dict.fromkeys(
                        [row["name"] for row in vector_rows]
                        + [row["name"] for row in kw_rows]
                        + [row["name"] for row in area_rows]
                    )
                )
                chain_rows: list[dict[str, Any]] = []
                if all_seed_names:
                    chain_rows = [
                        dict(r)
                        for r in session.run(PREREQ_CHAIN_CYPHER, names=all_seed_names)
                    ]
        except Exception as exc:  # noqa: BLE001
            raise UpstreamServiceError(
                "Neo4j",
                _sanitize_detail(exc, self.settings.neo4j_password),
            ) from exc

        merged_rows_by_name: dict[str, dict[str, Any]] = {}
        for row in vector_rows:
            merged_rows_by_name[row["name"]] = row
        for row in kw_rows:
            if row["name"] not in merged_rows_by_name:
                merged_rows_by_name[row["name"]] = row
        for row in area_rows:
            existing = merged_rows_by_name.get(row["name"])
            if existing is None or float(row["score"]) > float(existing["score"]):
                merged_rows_by_name[row["name"]] = row

        if not merged_rows_by_name:
            return [], GraphData()

        candidates: dict[str, CourseCard] = {}
        adjusted_scores: dict[str, float] = {}
        raw_top_score = float(vector_rows[0]["score"]) if vector_rows else 0.40
        query_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", question.lower())}

        has_title_overlap = any(
            bool(query_tokens & set(re.findall(r"[a-z0-9]{3,}", n.lower())))
            for n in merged_rows_by_name
        )
        if not query_langs and not query_areas and not has_title_overlap and raw_top_score < 0.35:
            return [], GraphData()

        for name, row in merged_rows_by_name.items():
            base_score = float(row["score"])
            term = row.get("term")
            rec_sem = row.get("semester")
            term_fit = _is_term_fit(term, preferred_term)
            taught = list(row.get("languages_taught") or [])
            used = list(row.get("languages_used") or [])
            taught_low = {x.lower() for x in taught}
            used_low = {x.lower() for x in used}

            adj = base_score

            # Exact programming language/tool match signal
            if query_langs:
                if query_langs & taught_low:
                    adj += 0.30
                elif query_langs & used_low:
                    adj += 0.12
                elif taught_low:
                    # Course explicitly teaches a different programming language (e.g., OCaml when user asked for Java)
                    adj -= 0.08

            # Colloquial CS-domain / area match signal (e.g. "hacking" -> Security)
            if query_areas and row.get("area") in query_areas:
                adj += 0.30

            # Gentle title token overlap boost
            title_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", name.lower())}
            if query_tokens & title_tokens:
                adj += 0.04

            # Optional term & semester proximity adjustments (inactive when None)
            if preferred_term is not None:
                if term in (preferred_term, "both"):
                    adj += 0.03
                elif not term_fit:
                    adj -= 0.04

            if semester is not None and rec_sem is not None:
                if rec_sem <= semester + 1:
                    adj += 0.02
                elif rec_sem >= semester + 3:
                    adj -= 0.02

            candidates[name] = CourseCard(
                name=name,
                cp=int(row["cp"]),
                semester=rec_sem,
                description=row["description"],
                term=term,
                area=row.get("area"),
                chair=row.get("chair"),
                score=round(base_score, 4),
                languages_taught=taught,
                languages_used=used,
                prerequisites=_normalize_prereq_list(row.get("prerequisites")),
                via_graph=False,
                term_fit=term_fit,
            )
            adjusted_scores[name] = adj

        # Build prerequisite graph maps from 1..3-hop chain rows
        adj_prereqs: dict[str, list[PrereqItem]] = {}
        prereq_meta: dict[str, dict[str, Any]] = {}
        for row in chain_rows:
            src = row["source"]
            dst = row["target"]
            ptype: Any = "required" if row.get("type") == "required" else "recommended"
            adj_prereqs.setdefault(src, [])
            if not any(item.name == dst for item in adj_prereqs[src]):
                adj_prereqs[src].append(PrereqItem(name=dst, type=ptype))
            if dst not in prereq_meta:
                prereq_meta[dst] = {
                    "name": dst,
                    "cp": int(row["target_cp"]),
                    "semester": row.get("target_semester"),
                    "description": row.get("target_description") or "",
                    "term": row.get("target_term"),
                    "area": row.get("target_area"),
                    "chair": row.get("target_chair"),
                }

        # Prereq-trap surfacing: only when semester is specified OR the user explicitly asks about prereqs.
        should_promote_prereqs = semester is not None or _is_prereq_intent(question)
        if should_promote_prereqs and raw_top_score >= 0.35:
            top3_names = sorted(
                candidates.keys(),
                key=lambda n: adjusted_scores[n],
                reverse=True,
            )[:3]
            promoted_count = 0
            for parent_name in top3_names:
                if promoted_count >= 2:
                    break
                parent = candidates[parent_name]
                parent_is_advanced = (
                    semester is not None
                    and parent.semester is not None
                    and parent.semester > semester + 1
                )
                parent_adj = adjusted_scores[parent_name]
                for prereq in parent.prerequisites:
                    if promoted_count >= 2:
                        break
                    if not (_is_prereq_intent(question) or parent_is_advanced or prereq.type == "required"):
                        continue
                    target_name = prereq.name
                    meta = prereq_meta.get(target_name)
                    if meta is None:
                        continue
                    target_sem = meta.get("semester")
                    if semester is not None and target_sem is not None and target_sem > semester + 2:
                        continue
                    term_fit = _is_term_fit(meta.get("term"), preferred_term)
                    promo_score = parent_adj * 0.96 + (0.03 if (preferred_term and term_fit) else 0.0)
                    if target_name in candidates:
                        if promo_score > adjusted_scores[target_name]:
                            adjusted_scores[target_name] = promo_score
                            candidates[target_name].via_graph = True
                        continue

                    candidates[target_name] = CourseCard(
                        name=target_name,
                        cp=meta["cp"],
                        semester=target_sem,
                        description=meta["description"],
                        term=meta.get("term"),
                        area=meta.get("area"),
                        chair=meta.get("chair"),
                        score=round(parent.score * 0.95, 4),
                        prerequisites=_normalize_prereq_list(
                            [
                                {"name": p.name, "type": p.type}
                                for p in adj_prereqs.get(target_name, [])
                            ]
                        ),
                        via_graph=True,
                        term_fit=term_fit,
                    )
                    adjusted_scores[target_name] = promo_score
                    promoted_count += 1

        ranked_names = sorted(
            candidates.keys(),
            key=lambda n: (adjusted_scores[n], candidates[n].score),
            reverse=True,
        )[:top_k]
        selected = [candidates[n] for n in ranked_names]

        # Populate ordered 1..3-hop prereq chains via BFS per selected course
        for card in selected:
            card.prereq_chain = _bfs_prereq_chain(card.name, adj_prereqs, max_depth=3)

        graph = _build_subgraph(selected, adj_prereqs, prereq_meta)
        return selected, graph

    def get_course_detail(self, name: str) -> CourseDetailResponse | None:
        """Fetch course details, direct dependents, and 1..3-hop study path."""
        try:
            with self.driver.session() as session:
                record = session.run(COURSE_DETAIL_CYPHER, name=name).single()
                if record is None:
                    return None
                row = dict(record)
                chain_rows = [
                    dict(r) for r in session.run(PREREQ_CHAIN_CYPHER, names=[name])
                ]
        except Exception as exc:  # noqa: BLE001
            raise UpstreamServiceError(
                "Neo4j",
                _sanitize_detail(exc, self.settings.neo4j_password),
            ) from exc

        card = CourseCard(
            name=row["name"],
            cp=int(row["cp"]),
            semester=row.get("semester"),
            description=row["description"],
            term=row.get("term"),
            area=row.get("area"),
            chair=row.get("chair"),
            score=1.0,
            languages_taught=list(row.get("languages_taught") or []),
            languages_used=list(row.get("languages_used") or []),
            prerequisites=_normalize_prereq_list(row.get("prerequisites")),
        )
        adj_prereqs: dict[str, list[PrereqItem]] = {}
        prereq_meta: dict[str, dict[str, Any]] = {}
        for cr in chain_rows:
            src = cr["source"]
            dst = cr["target"]
            ptype: Any = "required" if cr.get("type") == "required" else "recommended"
            adj_prereqs.setdefault(src, [])
            if not any(i.name == dst for i in adj_prereqs[src]):
                adj_prereqs[src].append(PrereqItem(name=dst, type=ptype))
            if dst not in prereq_meta:
                prereq_meta[dst] = {
                    "name": dst,
                    "cp": int(cr["target_cp"]),
                    "semester": cr.get("target_semester"),
                    "description": cr.get("target_description") or "",
                    "term": cr.get("target_term"),
                    "area": cr.get("target_area"),
                    "chair": cr.get("target_chair"),
                }

        study_path = _build_subgraph([card], adj_prereqs, prereq_meta)
        return CourseDetailResponse(
            name=card.name,
            cp=card.cp,
            semester=card.semester,
            description=card.description,
            term=card.term,
            area=card.area,
            chair=card.chair,
            languages_taught=card.languages_taught,
            languages_used=card.languages_used,
            prerequisites=card.prerequisites,
            required_by=_normalize_prereq_list(row.get("required_by")),
            study_path=study_path,
        )

    def list_courses(self) -> list[dict[str, Any]]:
        """List all courses sorted alphabetically for inspection."""
        try:
            with self.driver.session() as session:
                return [dict(r) for r in session.run(LIST_COURSES_CYPHER)]
        except Exception as exc:  # noqa: BLE001
            raise UpstreamServiceError(
                "Neo4j",
                _sanitize_detail(exc, self.settings.neo4j_password),
            ) from exc

    def list_all_course_names(self) -> list[str]:
        """Return sorted canonical course names stored in Neo4j."""
        return [row["name"] for row in self.list_courses()]


def _bfs_prereq_chain(
    root: str,
    adj_prereqs: dict[str, list[PrereqItem]],
    max_depth: int = 3,
) -> list[str]:
    visited: set[str] = {root}
    ordered: list[str] = []
    queue: deque[tuple[str, int]] = deque([(root, 0)])
    while queue:
        node, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for item in adj_prereqs.get(node, []):
            if item.name not in visited:
                visited.add(item.name)
                ordered.append(item.name)
                queue.append((item.name, depth + 1))
    return ordered


def _build_subgraph(
    selected: list[CourseCard],
    adj_prereqs: dict[str, list[PrereqItem]],
    prereq_meta: dict[str, dict[str, Any]],
) -> GraphData:
    nodes_by_id: dict[str, GraphNode] = {}
    edges_seen: set[tuple[str, str, str]] = set()
    edges: list[GraphEdge] = []

    def _add_node(node: GraphNode) -> None:
        if node.id not in nodes_by_id:
            nodes_by_id[node.id] = node

    def _add_edge(source: str, target: str, label: str, edge_type: str | None = None) -> None:
        key = (source, target, label)
        if key not in edges_seen:
            edges_seen.add(key)
            edges.append(GraphEdge(source=source, target=target, label=label, type=edge_type))

    selected_names = {c.name for c in selected}

    for card in selected:
        cid = f"course:{card.name}"
        _add_node(
            GraphNode(
                id=cid,
                label=card.name,
                group="course",
                meta={
                    "cp": card.cp,
                    "semester": card.semester,
                    "term": card.term,
                    "area": card.area,
                    "chair": card.chair,
                    "score": card.score,
                },
            )
        )
        if card.area:
            aid = f"area:{card.area}"
            _add_node(GraphNode(id=aid, label=card.area, group="area"))
            _add_edge(cid, aid, "BELONGS_TO")
        if card.chair:
            hid = f"chair:{card.chair}"
            _add_node(GraphNode(id=hid, label=card.chair, group="chair"))
            _add_edge(cid, hid, "OFFERED_BY")
        if card.term:
            tid = f"term:{card.term}"
            _add_node(GraphNode(id=tid, label=card.term, group="term"))
            _add_edge(cid, tid, "OFFERED_IN")

    # Traverse up to 3 hops from every selected course to add prereq nodes & REQUIRES edges
    queue: deque[tuple[str, int]] = deque([(c.name, 0) for c in selected])
    visited_sources: set[str] = set()
    while queue:
        src_name, depth = queue.popleft()
        if src_name in visited_sources or depth >= 3:
            continue
        visited_sources.add(src_name)
        src_id = f"course:{src_name}"
        for item in adj_prereqs.get(src_name, []):
            dst_name = item.name
            dst_id = f"course:{dst_name}"
            if dst_id not in nodes_by_id:
                meta = prereq_meta.get(dst_name, {})
                _add_node(
                    GraphNode(
                        id=dst_id,
                        label=dst_name,
                        group="course" if dst_name in selected_names else "prereq",
                        meta={
                            "cp": meta.get("cp"),
                            "semester": meta.get("semester"),
                            "term": meta.get("term"),
                            "area": meta.get("area"),
                        },
                    )
                )
            _add_edge(src_id, dst_id, "REQUIRES", edge_type=item.type)
            queue.append((dst_name, depth + 1))

    return GraphData(nodes=list(nodes_by_id.values()), edges=edges)
