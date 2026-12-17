"""End-to-end test suite for extraction, normalization, Neo4j loading, retrieval, LLM, API, and eval."""

from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from pydantic import SecretStr
import pytest
import yaml

from app.config import DATA_DIR, PROJECT_ROOT, Settings
from app.llm import CourseAdvisorLLM, format_course_context
from app.main import app
from app.models import CourseCard, GraphData, PrereqItem
from app.retrieval import GraphRetriever, UpstreamServiceError, extract_query_languages, infer_term
from eval.run_eval import check_faithfulness, compute_hit_at_k, load_questions, run_evaluation
from scripts.extract import Module, Prereq, VALID_AREAS, normalize_prerequisites
from scripts.load import build_embedding_text, load_or_compute_embeddings, run_load
from scripts.pdf_clean import clean_pdf_text, extract_module_chunks


# ---------------------------------------------------------------------------
# 1. Real data/courses.json and modulhandbuch.pdf verification
# ---------------------------------------------------------------------------

def test_courses_json_integrity() -> None:
    courses_path = DATA_DIR / "courses.json"
    unmatched_path = DATA_DIR / "unmatched.txt"
    assert courses_path.exists()
    assert unmatched_path.exists()

    courses = json.loads(courses_path.read_text(encoding="utf-8"))
    assert len(courses) >= 40
    assert len(courses) == 53

    names = [c["name"] for c in courses]
    assert len(names) == len(set(names)), "Course names must be unique"
    name_set = set(names)

    # Zero unmatched prerequisites
    assert unmatched_path.read_text(encoding="utf-8").strip() == ""

    raw_text = courses_path.read_text(encoding="utf-8")
    assert not any(0xE000 <= ord(ch) <= 0xF8FF for ch in raw_text), "PUA characters leaked into JSON"
    assert "sofware" not in raw_text.lower(), "Broken ft-ligature 'Sofware' leaked into JSON"

    for c in courses:
        assert isinstance(c["cp"], int) and c["cp"] > 0
        assert c["area"] in VALID_AREAS
        assert c["term"] in ("winter", "summer", "both", None)
        assert c["language"] in ("de", "en")
        assert c["recommended_semester"] is None or (1 <= c["recommended_semester"] <= 6)
        assert isinstance(c["description"], str) and len(c["description"]) >= 40
        assert isinstance(c.get("languages_taught"), list)
        assert isinstance(c.get("languages_used"), list)
        # Ensure German prose was translated to English (no German sentences left in description)
        german_sentence_words = re.findall(
            r"\b(Studierende|Teilnehmer|Lernziele|Veranstaltung|Fähigkeit|Kenntnisse|Abschlussklausur)\b",
            c["description"],
        )
        assert not german_sentence_words, f"Untranslated German found in {c['name']}: {german_sentence_words}"

        for pr in c["prerequisites"]:
            assert pr["name"] in name_set, f"Dangling prereq {pr['name']} on {c['name']}"
            assert pr["name"] != c["name"], f"Self-loop on {c['name']}"
            assert pr["type"] in ("required", "recommended")

    by_name = {c["name"]: c for c in courses}
    assert "Java" in by_name["Programming 2"]["languages_taught"]
    assert "C" in by_name["Programming 2"]["languages_taught"]
    assert "RISC-V Assembly" in by_name["Programming 2"]["languages_taught"]
    assert "Object-oriented programming with Java" in by_name["Programming 2"]["description"]
    assert "Java" in by_name["Nebenläufige Programmierung"]["languages_taught"]
    assert "OCaml" in by_name["Programming 1"]["languages_taught"]
    assert "R" in by_name["Elements of Machine Learning"]["languages_taught"]
    assert "Python" in by_name["Automated Debugging"]["languages_used"]
    assert "Java" in by_name["Database Systems"]["languages_used"]


def test_pdf_extraction_on_real_handbook() -> None:
    pdf_path = PROJECT_ROOT / "modulhandbuch.pdf"
    assert pdf_path.exists()
    chunks = extract_module_chunks(pdf_path)
    assert len(chunks) == 53
    assert chunks[0]["canonical_name"] == "Perspektiven der Informatik"
    assert chunks[12]["canonical_name"] == "Software Engineering Lab (Softwarepraktikum)"
    assert chunks[-1]["canonical_name"] == "Bachelor-Arbeit"
    assert "Sofware" not in chunks[12]["raw_text"]
    assert clean_pdf_text("Sofware \ue001lgebra \ue01f\ue01c") == "Software Algebra ff"


# ---------------------------------------------------------------------------
# 2. Prerequisite normalization & loader unit tests
# ---------------------------------------------------------------------------

def test_normalize_prerequisites_exact_alias_fuzzy_and_unmatched() -> None:
    modules = [
        Module(name="Programming 1", cp=9, description_original="Intro", description="Intro", language="en"),
        Module(name="Programming 2", cp=9, description_original="OOP", description="OOP", language="en"),
        Module(
            name="Mathematik für Informatiker 1",
            cp=9,
            description_original="Math",
            description="Math",
            language="de",
        ),
        Module(
            name="Target Course",
            cp=6,
            description_original="Target",
            description="Target",
            language="en",
            prerequisites=[
                Prereq(name="Programming 1", type="recommended"),
                Prereq(name="Mathematics for Computer Scientists 1", type="required"),
                Prereq(name="Programing 2", type="recommended"),  # fuzzy typo
                Prereq(name="Quantum Basket Weaving", type="required"),  # unmatched
            ],
        ),
    ]
    normalized, unmatched = normalize_prerequisites(modules)
    target = normalized[-1]
    resolved_map = {p.name: p.type for p in target.prerequisites}
    assert resolved_map == {
        "Programming 1": "recommended",
        "Mathematik für Informatiker 1": "required",
        "Programming 2": "recommended",
    }
    assert len(unmatched) == 1
    assert "Quantum Basket Weaving" in unmatched[0]


def test_load_embeddings_batching_cache_and_idempotency(tmp_path: Path) -> None:
    courses = [
        {
            "name": f"Course {i}",
            "cp": 6,
            "area": "Systems",
            "chair": "Prof. Test",
            "term": "winter",
            "recommended_semester": 3,
            "description": f"Description {i}",
            "prerequisites": [{"name": "Course 0", "type": "recommended"}] if i > 0 else [],
        }
        for i in range(53)
    ]
    courses_path = tmp_path / "courses.json"
    courses_path.write_text(json.dumps(courses), encoding="utf-8")
    cache_path = tmp_path / "embeddings.json"

    class FakeEmbeddingsAPI:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def create(self, model: str, input: list[str]) -> SimpleNamespace:  # noqa: A002
            self.calls.append(list(input))
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[0.01] * 1536) for _ in input]
            )

    fake_openai = SimpleNamespace(embeddings=FakeEmbeddingsAPI())
    settings = Settings(openai_api_key=SecretStr("sk-test-fake"))

    class FakeResult:
        def consume(self) -> None:
            return None

    class FakeSession:
        def __init__(self, log: list[str]) -> None:
            self.log = log

        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, query: str, **params: object) -> FakeResult:
            self.log.append(query.strip())
            return FakeResult()

    class FakeDriver:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def verify_connectivity(self) -> None:
            return None

        def session(self) -> FakeSession:
            return FakeSession(self.queries)

        def close(self) -> None:
            return None

    driver = FakeDriver()
    stats1 = run_load(
        courses_path=courses_path,
        embeddings_path=cache_path,
        settings=settings,
        driver=driver,  # type: ignore[arg-type]
        openai_client=fake_openai,
        batch_size=50,
    )
    assert stats1 == {
        "courses_merged": 53,
        "prereqs_merged": 52,
        "embeddings_cached": 0,
        "embeddings_computed": 53,
    }
    # 53 items batched into 50 + 3
    assert [len(c) for c in fake_openai.embeddings.calls] == [50, 3]
    assert cache_path.exists()
    assert build_embedding_text(courses[0]) == "Course 0. Area: Systems. Description 0"

    # Second run must use cached embeddings -> 0 OpenAI calls
    stats2 = run_load(
        courses_path=courses_path,
        embeddings_path=cache_path,
        settings=settings,
        driver=driver,  # type: ignore[arg-type]
        openai_client=fake_openai,
        batch_size=50,
    )
    assert stats2["embeddings_cached"] == 53
    assert stats2["embeddings_computed"] == 0
    assert len(fake_openai.embeddings.calls) == 2  # unchanged


def test_load_without_api_key_does_not_crash(tmp_path: Path) -> None:
    courses = [{"name": "Programming 1", "area": "Software Engineering", "description": "Intro"}]
    cache, cached, computed = load_or_compute_embeddings(
        courses=courses,
        cache_path=tmp_path / "embeddings.json",
        settings=Settings(openai_api_key=SecretStr("")),
    )
    assert cache == {}
    assert cached == 0
    assert computed == 0


# ---------------------------------------------------------------------------
# 3. Retrieval & GraphRAG prerequisite-trap tests
# ---------------------------------------------------------------------------

def test_infer_term() -> None:
    assert infer_term() is None
    assert infer_term(1) == "winter"
    assert infer_term(2) == "summer"
    assert infer_term(3) == "winter"
    assert infer_term(4) == "summer"
    assert infer_term(2, explicit_term="winter") == "winter"
    assert infer_term(None, explicit_term="summer") == "summer"


def test_extract_query_languages_and_java_ranking() -> None:
    assert extract_query_languages("where to learn java") == {"java"}
    assert extract_query_languages("How do I learn C programming?") == {"c"}
    assert extract_query_languages("Where can I learn R and Python?") == {"r", "python"}
    assert extract_query_languages("I want to go to a lecture about JavaScript") == set()

    # Simulate vector search returning Programming 1 slightly ahead of Programming 2/NP;
    # hybrid language boost must put Programming 2 and Nebenläufige Programmierung first
    # and MUST NOT promote Programming 1 or MfI1 via prerequisites.
    vector_rows = [
        {
            "name": "Programming 1",
            "cp": 9,
            "semester": 1,
            "description": "Functional programming in OCaml.",
            "languages_taught": ["OCaml"],
            "languages_used": ["OCaml"],
            "term": "winter",
            "area": "Software Engineering",
            "chair": "Prof. Dr.-Ing. Holger Hermanns",
            "score": 0.42,
            "prerequisites": [],
        },
        {
            "name": "Mathematik für Informatiker 1",
            "cp": 9,
            "semester": 1,
            "description": "Discrete math and calculus.",
            "languages_taught": [],
            "languages_used": [],
            "term": "winter",
            "area": "Math",
            "chair": "Prof. Dr. Joachim Weickert",
            "score": 0.39,
            "prerequisites": [],
        },
        {
            "name": "Programming 2",
            "cp": 9,
            "semester": 2,
            "description": "Imperative and object-oriented programming in RISC-V, C, and Java.",
            "languages_taught": ["Java", "C", "RISC-V Assembly"],
            "languages_used": ["Java", "C", "RISC-V Assembly", "C0"],
            "term": "summer",
            "area": "Software Engineering",
            "chair": "Prof. Dr. Sebastian Hack",
            "score": 0.38,
            "prerequisites": [
                {"name": "Programming 1", "type": "recommended"},
                {"name": "Mathematik für Informatiker 1", "type": "recommended"},
            ],
        },
        {
            "name": "Nebenläufige Programmierung",
            "cp": 6,
            "semester": 4,
            "description": "Concurrency in pseuCo, Java, Go, and Rust.",
            "languages_taught": ["Java", "pseuCo", "Go", "Rust"],
            "languages_used": ["Java", "pseuCo", "Go", "Rust"],
            "term": "summer",
            "area": "Systems",
            "chair": "Prof. Dr.-Ing. Holger Hermanns",
            "score": 0.36,
            "prerequisites": [],
        },
    ]

    class FakeSession:
        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, query: str, **params: object) -> list[dict]:
            if "db.index.vector.queryNodes" in query:
                return vector_rows
            return []

    fake_driver = MagicMock()
    fake_driver.session.return_value = FakeSession()

    retriever = GraphRetriever(Settings(), driver=fake_driver)
    cards, _ = retriever.retrieve_graph(
        query_embedding=[0.1] * 1536,
        question="where to learn java",
        semester=None,
        preferred_term=None,
        top_k=5,
    )
    assert cards[0].name == "Programming 2"
    assert cards[1].name == "Nebenläufige Programmierung"
    assert not any(c.via_graph for c in cards)


def test_retrieve_graph_surfaces_prereq_trap_and_builds_subgraph() -> None:
    vector_rows = [
        {
            "name": "Automated Debugging",
            "cp": 6,
            "semester": 6,
            "description": "Automated bug localization and repair.",
            "term": None,
            "area": "Software Engineering",
            "chair": "Prof. Dr. Andreas Zeller",
            "score": 0.88,
            "prerequisites": [
                {"name": "Software Engineering Lab (Softwarepraktikum)", "type": "required"},
                {"name": "Programming 2", "type": "required"},
            ],
        },
        {
            "name": "Software Engineering",
            "cp": 9,
            "semester": 5,
            "description": "Software processes and testing.",
            "term": None,
            "area": "Software Engineering",
            "chair": "Prof. Dr. Sven Apel",
            "score": 0.61,
            "prerequisites": [],
        },
    ]
    chain_rows = [
        {
            "source": "Automated Debugging",
            "target": "Software Engineering Lab (Softwarepraktikum)",
            "type": "required",
            "target_cp": 9,
            "target_semester": 2,
            "target_description": "Team software development lab.",
            "target_term": "summer",
            "target_area": "Software Engineering",
            "target_chair": "Prof. Dr. Sven Apel",
        },
        {
            "source": "Automated Debugging",
            "target": "Programming 2",
            "type": "required",
            "target_cp": 9,
            "target_semester": 2,
            "target_description": "Imperative and object-oriented programming.",
            "target_term": "summer",
            "target_area": "Software Engineering",
            "target_chair": "Prof. Dr. Sebastian Hack",
        },
        {
            "source": "Software Engineering Lab (Softwarepraktikum)",
            "target": "Programming 2",
            "type": "required",
            "target_cp": 9,
            "target_semester": 2,
            "target_description": "Imperative and object-oriented programming.",
            "target_term": "summer",
            "target_area": "Software Engineering",
            "target_chair": "Prof. Dr. Sebastian Hack",
        },
    ]

    class FakeSession:
        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, query: str, **params: object) -> list[dict]:
            if "db.index.vector.queryNodes" in query:
                return vector_rows
            if "REQUIRES*1..3" in query:
                return chain_rows
            return []

    fake_driver = MagicMock()
    fake_driver.session.return_value = FakeSession()

    retriever = GraphRetriever(Settings(), driver=fake_driver)
    cards, graph = retriever.retrieve_graph(
        query_embedding=[0.1] * 1536,
        question="I want to take Automated Debugging",
        semester=2,
        preferred_term="summer",
        top_k=5,
    )
    names = [c.name for c in cards]
    assert "Automated Debugging" in names
    assert "Software Engineering Lab (Softwarepraktikum)" in names
    assert "Programming 2" in names
    promoted = [c for c in cards if c.via_graph]
    assert len(promoted) >= 1
    assert cards[0].prereq_chain == ["Software Engineering Lab (Softwarepraktikum)", "Programming 2"]
    assert any(e.label == "REQUIRES" and e.type == "required" for e in graph.edges)
    assert any(n.group == "area" and n.label == "Software Engineering" for n in graph.nodes)


# ---------------------------------------------------------------------------
# 4. LLM prompt formatting & FastAPI endpoint tests
# ---------------------------------------------------------------------------

def test_llm_grounding_prompt_and_disclaimer() -> None:
    captured: dict[str, object] = {}

    class FakeChatModel:
        def invoke(self, messages: list[object]) -> SimpleNamespace:
            captured["messages"] = messages
            return SimpleNamespace(
                content="**Programming 1** (9 CP, winter) fits your first semester.\n\nNote: Please check LSF and the official Modulhandbuch before enrolling."
            )

    llm = CourseAdvisorLLM(
        Settings(openai_api_key=SecretStr("sk-dummy")),
        chat_model=FakeChatModel(),
    )
    cards = [
        CourseCard(
            name="Programming 1",
            cp=9,
            semester=1,
            description="Functional programming in OCaml.",
            term="winter",
            area="Software Engineering",
            chair="Prof. Dr.-Ing. Holger Hermanns",
            score=0.91,
            prerequisites=[],
        )
    ]
    ctx = format_course_context(cards)
    assert "Programming 1" in ctx
    assert "CP: 9" in ctx

    out = llm.generate_answer(
        question="What should I take for functional programming?",
        semester=1,
        preferred_term="winter",
        courses=cards,
    )
    assert "Programming 1" in out
    assert "LSF" in out
    sys_msg = str(captured["messages"][0].content)  # type: ignore[index]
    assert "Recommend ONLY courses explicitly listed in COURSE CONTEXT" in sys_msg


def test_fastapi_endpoints_and_no_secret_leak() -> None:
    fake_secret = "sk-super-secret-value-99999"
    fake_cards = [
        CourseCard(
            name="Programming 1",
            cp=9,
            semester=1,
            description="Functional programming in OCaml.",
            term="winter",
            area="Software Engineering",
            chair="Prof. Dr.-Ing. Holger Hermanns",
            score=0.92,
            prerequisites=[],
        )
    ]
    fake_graph = GraphData()

    class StubRetriever:
        def health_check(self) -> dict[str, int]:
            return {"total": 53, "embedded": 53}

        def embed_query(self, text: str) -> list[float]:
            return [0.1] * 1536

        def retrieve_graph(
            self,
            query_embedding: list[float],
            question: str = "",
            semester: int | None = None,
            preferred_term: str | None = None,
            top_k: int = 5,
        ) -> tuple[list[CourseCard], GraphData]:
            return fake_cards, fake_graph

        def get_course_detail(self, name: str) -> None:
            return None

        def close(self) -> None:
            return None

    class StubLLM:
        def generate_answer(self, **kwargs: object) -> str:
            return "Take **Programming 1** (9 CP). Note: Please check LSF and the official Modulhandbuch before enrolling."

    app.state.settings = Settings(openai_api_key=SecretStr(fake_secret))
    app.state.retriever = StubRetriever()
    app.state.advisor_llm = StubLLM()

    with TestClient(app) as client:
        # Index HTML
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Help! What course to take?!" in r_idx.text

        # Health 200
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["courses_loaded"] == 53
        assert fake_secret not in r_health.text

        # Ask 200 without semester (default UI flow)
        r_no_sem = client.post("/ask", json={"question": "where can I learn Java?"})
        assert r_no_sem.status_code == 200
        assert r_no_sem.json()["inferred_term"] == "any"

        # Ask 200 with explicit semester
        r_ask = client.post("/ask", json={"question": "I want to learn OCaml programming", "semester": 1})
        assert r_ask.status_code == 200
        body = r_ask.json()
        assert body["inferred_term"] == "winter"
        assert body["courses"][0]["name"] == "Programming 1"

        # Validation 422
        r_bad = client.post("/ask", json={"question": "hi", "semester": 7})
        assert r_bad.status_code == 422

        # Course 404
        r_404 = client.get("/course/DoesNotExist")
        assert r_404.status_code == 404

        # Upstream 503 with zero secret leakage
        def _fail_embed(text: str) -> list[float]:
            raise UpstreamServiceError("OpenAI", f"Auth failed for key ***")

        app.state.retriever.embed_query = _fail_embed  # type: ignore[method-assign]
        r_503 = client.post("/ask", json={"question": "machine learning", "semester": 3})
        assert r_503.status_code == 503
        assert fake_secret not in r_503.text


# ---------------------------------------------------------------------------
# 5. Evaluation harness tests
# ---------------------------------------------------------------------------

def test_eval_questions_match_canonical_catalogue() -> None:
    courses = json.loads((DATA_DIR / "courses.json").read_text(encoding="utf-8"))
    canonical = {c["name"] for c in courses}

    questions = load_questions(PROJECT_ROOT / "eval" / "questions.yaml")
    assert len(questions) == 16
    for q in questions:
        for expected in q.get("expected_courses", []):
            assert expected in canonical, f"{q['id']} expects unknown course {expected!r}"


def test_eval_runner_and_faithfulness_checks() -> None:
    all_courses = {
        "Programming 1",
        "Software Engineering Lab (Softwarepraktikum)",
        "Programming 2",
        "Elements of Machine Learning",
        "Machine Learning",
    }
    ctx = [
        CourseCard(name="Programming 1", cp=9, description="Intro", score=0.9),
        CourseCard(name="Programming 2", cp=9, description="OOP", score=0.8),
        CourseCard(name="Elements of Machine Learning", cp=6, description="EML", score=0.85),
    ]
    ok, viol = check_faithfulness(
        "I recommend **Programming 1** (9 CP) and **Elements of Machine Learning** (6 CP). Note: Please check LSF and the official Modulhandbuch before enrolling.",
        all_graph_courses=all_courses,
        context_courses=ctx,
    )
    assert ok and viol == []

    bad, viol2 = check_faithfulness(
        "Take **Quantum Magic 101** right away!",
        all_graph_courses=all_courses,
        context_courses=ctx,
    )
    assert not bad and len(viol2) == 1

    ooc_ok, _ = check_faithfulness(
        "Organic chemistry is not in the UdS B.Sc. Informatik catalogue.",
        all_graph_courses=all_courses,
        context_courses=ctx,
        out_of_catalogue=True,
    )
    assert ooc_ok

    assert compute_hit_at_k(ctx, ["Programming 2"], k=5) is True
    assert compute_hit_at_k(ctx, ["Compiler Construction"], k=5) is False

    # Smoke test run_evaluation with stubbed retriever & LLM
    courses = json.loads((DATA_DIR / "courses.json").read_text(encoding="utf-8"))
    by_name = {c["name"]: c for c in courses}

    class EvalStubRetriever:
        def list_all_course_names(self) -> list[str]:
            return list(by_name.keys())

        def embed_query(self, text: str) -> list[float]:
            return [0.05] * 1536

        def retrieve_vector_only(self, q_emb: list[float], top_k: int = 5) -> list[CourseCard]:
            return [
                CourseCard(name=n, cp=by_name[n]["cp"], description=by_name[n]["description"], score=0.7)
                for n in ["Elements of Machine Learning", "Security", "Computer Graphics", "Compiler Construction", "Database Systems"]
            ]

        def retrieve_graph(
            self,
            q_emb: list[float],
            question: str = "",
            semester: int | None = None,
            preferred_term: str | None = None,
            top_k: int = 5,
        ) -> tuple[list[CourseCard], GraphData]:
            return self.retrieve_vector_only(q_emb, top_k), GraphData()

        def close(self) -> None:
            return None

    class EvalStubLLM:
        def generate_answer(
            self,
            question: str,
            semester: int | None = None,
            preferred_term: str | None = None,
            courses: list[CourseCard] | None = None,
            language: str | None = None,
        ) -> str:
            if "chemistry" in question.lower():
                return "Not in the UdS B.Sc. Informatik catalogue. Note: Please check LSF and the official Modulhandbuch before enrolling."
            return f"Consider **{courses[0].name}** ({courses[0].cp} CP). Note: Please check LSF and the official Modulhandbuch before enrolling."

    report = run_evaluation(
        questions_path=PROJECT_ROOT / "eval" / "questions.yaml",
        retriever=EvalStubRetriever(),  # type: ignore[arg-type]
        advisor_llm=EvalStubLLM(),  # type: ignore[arg-type]
    )
    assert report["total_questions"] == 16
    assert report["faithfulness_rate"] == 1.0


def test_out_of_domain_query_returns_no_study_path() -> None:
    vector_rows = [
        {
            "name": "Programming 1",
            "cp": 9,
            "semester": 1,
            "description": "Functional programming in OCaml.",
            "term": "winter",
            "area": "Software Engineering",
            "chair": "Prof. Dr.-Ing. Holger Hermanns",
            "score": 0.24,
            "prerequisites": [],
        }
    ]

    class FakeSession:
        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, query: str, **params: object) -> list[dict]:
            if "db.index.vector.queryNodes" in query:
                return vector_rows
            return []

    fake_driver = MagicMock()
    fake_driver.session.return_value = FakeSession()

    retriever = GraphRetriever(Settings(), driver=fake_driver)
    cards, graph = retriever.retrieve_graph(
        query_embedding=[0.1] * 1536,
        question="I want to learn French cooking and pastry baking",
        semester=1,
        preferred_term="winter",
        top_k=5,
    )
    assert cards == []
    assert graph.nodes == []
    assert graph.edges == []


def test_ask_clears_courses_and_graph_when_no_matching_course() -> None:
    from app.models import GraphNode

    fake_cards = [
        CourseCard(
            name="Programming 1",
            cp=9,
            semester=1,
            description="Functional programming in OCaml.",
            term="winter",
            area="Software Engineering",
            chair="Prof. Dr.-Ing. Holger Hermanns",
            score=0.45,
            prerequisites=[],
            prereq_chain=["Mathematik für Informatiker 1"],
        )
    ]
    fake_graph = GraphData(
        nodes=[GraphNode(id="course:Programming 1", label="Programming 1", group="course")],
        edges=[],
    )

    class StubRetriever:
        def health_check(self) -> dict[str, int]:
            return {"total": 53, "embedded": 53}

        def embed_query(self, text: str) -> list[float]:
            return [0.1] * 1536

        def retrieve_graph(self, **kwargs: object) -> tuple[list[CourseCard], GraphData]:
            return fake_cards, fake_graph

        def close(self) -> None:
            return None

    class OutOfDomainLLM:
        def generate_answer(self, **kwargs: object) -> str:
            return (
                "No matching course was found in the UdS B.Sc. Informatik catalogue. "
                "Note: Please check LSF and the official Modulhandbuch before enrolling."
            )

    app.state.settings = Settings(openai_api_key=SecretStr("sk-dummy"))
    app.state.retriever = StubRetriever()
    app.state.advisor_llm = OutOfDomainLLM()

    with TestClient(app) as client:
        res = client.post("/ask", json={"question": "I want to study medieval European history"})
        assert res.status_code == 200
        body = res.json()
        assert body["courses"] == []
        assert body["graph"]["nodes"] == []
        assert body["graph"]["edges"] == []
        assert "No matching course was found" in body["answer"]


def test_hacking_query_surfaces_security_courses() -> None:
    vector_rows = [
        {
            "name": "Programming 1",
            "cp": 9,
            "semester": 1,
            "description": "Functional programming in OCaml.",
            "term": "winter",
            "area": "Software Engineering",
            "chair": "Prof. Dr.-Ing. Holger Hermanns",
            "score": 0.28,
            "prerequisites": [],
        }
    ]
    area_rows = [
        {
            "name": "Security",
            "cp": 9,
            "semester": 5,
            "description": "Description, assessment, development and application of security mechanisms.",
            "term": "winter",
            "area": "Security",
            "chair": "Prof. Dr. Michael Backes",
            "score": 0.72,
            "prerequisites": [],
        },
        {
            "name": "Cryptography",
            "cp": 9,
            "semester": 5,
            "description": "Symmetric and asymmetric encryption, digital signatures.",
            "term": "summer",
            "area": "Security",
            "chair": "Prof. Dr. Nico Döttling",
            "score": 0.72,
            "prerequisites": [],
        },
    ]

    class FakeSession:
        def __enter__(self) -> "FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, query: str, **params: object) -> list[dict]:
            if "db.index.vector.queryNodes" in query:
                return vector_rows
            if "a.name IN $areas" in query:
                return area_rows
            return []

    fake_driver = MagicMock()
    fake_driver.session.return_value = FakeSession()

    retriever = GraphRetriever(Settings(), driver=fake_driver)
    cards, graph = retriever.retrieve_graph(
        query_embedding=[0.1] * 1536,
        question="i want to learn hacking",
        semester=None,
        preferred_term=None,
        top_k=5,
    )
    names = [c.name for c in cards]
    assert "Security" in names
    assert "Cryptography" in names
    assert len(graph.nodes) > 0
