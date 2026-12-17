"""Evaluation script: compares Vector-only vs Vector+Graph hit@5 and checks faithfulness."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys
from typing import Any

import yaml

from app.config import PROJECT_ROOT, Settings, get_settings
from app.llm import CourseAdvisorLLM
from app.models import CourseCard
from app.retrieval import GraphRetriever, infer_term

NON_COURSE_BOLD_LABELS = {
    "cp",
    "ects",
    "term",
    "prerequisites",
    "required",
    "recommended",
    "why it fits",
    "note",
    "hinweis",
    "semester",
    "area",
    "chair",
    "lsf",
    "modulhandbuch",
    "summary",
    "none",
}


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load evaluation questions from YAML."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list of questions in {path}")
    return data


def compute_hit_at_k(retrieved: list[CourseCard], expected: list[str], k: int = 5) -> bool:
    """Return True if at least one expected course appears in the top-k retrieved cards."""
    if not expected:
        return True
    top_names = {c.name for c in retrieved[:k]}
    return any(name in top_names for name in expected)


def _find_mentioned_courses(answer: str, all_graph_courses: set[str]) -> list[str]:
    """Match longest canonical course names (and parenthetical base names) first so substrings
    like 'Machine Learning' inside 'Elements of Machine Learning' or 'Software Engineering' inside
    'Software Engineering Lab' are not double-matched."""
    candidates: list[tuple[str, str]] = []
    for canonical in all_graph_courses:
        candidates.append((canonical, canonical))
        base = re.sub(r"\s*\([^)]*\)\s*$", "", canonical).strip()
        if base and base != canonical:
            candidates.append((base, canonical))
    candidates.sort(key=lambda pair: len(pair[0]), reverse=True)

    found: list[str] = []
    seen: set[str] = set()
    masked = answer
    for surface, canonical in candidates:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(surface)}(?![A-Za-z0-9])")
        if pattern.search(masked):
            if canonical not in seen:
                found.append(canonical)
                seen.add(canonical)
            masked = pattern.sub(" ", masked)
    return found


def check_faithfulness(
    answer: str,
    all_graph_courses: set[str],
    context_courses: list[CourseCard],
    out_of_catalogue: bool = False,
) -> tuple[bool, list[str]]:
    """Verify answer only names courses present in the Neo4j graph (and retrieved context)."""
    violations: list[str] = []
    context_names = (
        {c.name for c in context_courses}
        | {p.name for c in context_courses for p in c.prerequisites}
        | {name for c in context_courses for name in c.prereq_chain}
    )

    mentioned_known = _find_mentioned_courses(answer, all_graph_courses)
    if out_of_catalogue:
        low = answer.lower()
        refusal_signals = (
            "not in",
            "no matching",
            "not offered",
            "cannot find",
            "not covered",
            "nicht im",
            "kein passendes",
            "keine passenden",
            "catalogue",
            "catalog",
        )
        if not any(sig in low for sig in refusal_signals) and mentioned_known:
            violations.append(
                f"Out-of-catalogue query recommended courses: {', '.join(sorted(mentioned_known))}"
            )
        return len(violations) == 0, violations

    for name in mentioned_known:
        if name not in context_names:
            violations.append(f"Course named in answer outside retrieved context: {name}")

    # Flag bolded phrases that look like invented course titles (contain >= 2 capitalized words
    # and are not labels/prefixes of known courses).
    for match in re.finditer(r"\*\*([^*]{4,80})\*\*", answer):
        phrase = match.group(1).strip(" :-")
        low = phrase.lower()
        if low in NON_COURSE_BOLD_LABELS:
            continue
        if any(phrase == c or phrase in c or c in phrase for c in all_graph_courses):
            continue
        if any(prefix in low for prefix in ("why ", "prereq", "term", "credit", "semester", "note:", "hinweis:", "course", "recommended")):
            continue
        # Check if it looks like an uppercase multi-word course title
        words = [w for w in re.findall(r"[A-Za-zÄÖÜäöüß]+", phrase)]
        if len(words) >= 2 and all(w[0].isupper() for w in words[:2]) and not any(w.isdigit() for w in words):
            violations.append(f"Possible ungrounded bolded course title: '{phrase}'")

    return len(violations) == 0, violations


def run_evaluation(
    questions_path: Path,
    settings: Settings | None = None,
    retriever: GraphRetriever | None = None,
    advisor_llm: CourseAdvisorLLM | None = None,
) -> dict[str, Any]:
    """Execute the full evaluation suite against Neo4j and OpenAI."""
    cfg = settings or get_settings()
    own_retriever = retriever is None
    active_retriever = retriever or GraphRetriever(cfg)
    active_llm = advisor_llm or CourseAdvisorLLM(cfg)

    try:
        all_courses = set(active_retriever.list_all_course_names())
        if not all_courses:
            raise RuntimeError("No courses found in Neo4j. Load the graph first via `python -m scripts.load`.")

        questions = load_questions(questions_path)
        rows: list[dict[str, Any]] = []
        cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "vec": 0, "graph": 0})

        for q in questions:
            qid = q["id"]
            category = q["category"]
            sem_raw = q.get("semester")
            semester = int(sem_raw) if sem_raw is not None else None
            preferred_term = infer_term(semester)
            expected = list(q.get("expected_courses", []))
            out_of_cat = bool(q.get("out_of_catalogue", False))

            q_emb = active_retriever.embed_query(q["question"])
            vec_cards = active_retriever.retrieve_vector_only(q_emb, top_k=5)
            graph_cards, _ = active_retriever.retrieve_graph(
                q_emb,
                question=q["question"],
                semester=semester,
                preferred_term=preferred_term,
                top_k=5,
            )
            answer = active_llm.generate_answer(
                question=q["question"],
                semester=semester,
                preferred_term=preferred_term,
                courses=graph_cards,
                language=q.get("language"),
            )

            vec_hit = compute_hit_at_k(vec_cards, expected, k=5)
            graph_hit = compute_hit_at_k(graph_cards, expected, k=5)
            faithful, violations = check_faithfulness(
                answer=answer,
                all_graph_courses=all_courses,
                context_courses=graph_cards,
                out_of_catalogue=out_of_cat,
            )

            if not out_of_cat:
                cat_stats[category]["n"] += 1
                cat_stats[category]["vec"] += int(vec_hit)
                cat_stats[category]["graph"] += int(graph_hit)

            rows.append(
                {
                    "id": qid,
                    "category": category,
                    "semester": semester,
                    "out_of_catalogue": out_of_cat,
                    "vec_hit": vec_hit,
                    "graph_hit": graph_hit,
                    "faithful": faithful,
                    "violations": violations,
                    "vec_top": [c.name for c in vec_cards],
                    "graph_top": [c.name for c in graph_cards],
                }
            )

        in_cat = [r for r in rows if not r["out_of_catalogue"]]
        vec_total = sum(int(r["vec_hit"]) for r in in_cat)
        graph_total = sum(int(r["graph_hit"]) for r in in_cat)
        faithful_total = sum(int(r["faithful"]) for r in rows)

        return {
            "total_questions": len(rows),
            "in_catalogue_count": len(in_cat),
            "vector_hit_at_5": vec_total / len(in_cat) if in_cat else 0.0,
            "graph_hit_at_5": graph_total / len(in_cat) if in_cat else 0.0,
            "faithfulness_rate": faithful_total / len(rows) if rows else 0.0,
            "category_breakdown": dict(cat_stats),
            "rows": rows,
        }
    finally:
        if own_retriever:
            active_retriever.close()


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render evaluation metrics and per-question breakdown as Markdown."""
    n_in = report["in_catalogue_count"]
    vec_pct = report["vector_hit_at_5"] * 100
    graph_pct = report["graph_hit_at_5"] * 100
    faith_pct = report["faithfulness_rate"] * 100

    lines = [
        "# Evaluation Report: UdS Course Advisor",
        "",
        "| Metric | Vector-only | Vector + Graph |",
        "| --- | ---: | ---: |",
        f"| Overall hit@5 ({n_in} in-catalogue queries) | {vec_pct:.1f}% | {graph_pct:.1f}% |",
    ]
    for cat, stats in report["category_breakdown"].items():
        n = stats["n"]
        lines.append(
            f"| Category: `{cat}` ({n}) | {(stats['vec']/n)*100:.1f}% | {(stats['graph']/n)*100:.1f}% |"
        )
    lines.extend(
        [
            f"| Faithfulness ({report['total_questions']} queries) | — | {faith_pct:.1f}% |",
            "",
            "## Per-Question Breakdown",
            "",
            "| ID | Category | Sem | Vector hit@5 | Graph hit@5 | Faithful | Top-3 Graph Results |",
            "| --- | --- | ---: | :---: | :---: | :---: | --- |",
        ]
    )
    for r in report["rows"]:
        v = "N/A" if r["out_of_catalogue"] else ("PASS" if r["vec_hit"] else "FAIL")
        g = "N/A" if r["out_of_catalogue"] else ("PASS" if r["graph_hit"] else "FAIL")
        f_str = "PASS" if r["faithful"] else f"FAIL ({'; '.join(r['violations'])})"
        top3 = ", ".join(r["graph_top"][:3])
        lines.append(
            f"| `{r['id']}` | {r['category']} | {r['semester']} | {v} | {g} | {f_str} | {top3} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Vector-only vs Vector+Graph retrieval and answer faithfulness."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.yaml",
        help="Path to evaluation YAML file.",
    )
    parser.add_argument(
        "--neo4j-uri",
        type=str,
        default=None,
        help="Optional override for NEO4J_URI (e.g. bolt://localhost:7687).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save Markdown evaluation report.",
    )
    args = parser.parse_args(argv)

    cfg = get_settings()
    if args.neo4j_uri:
        cfg = cfg.model_copy(update={"neo4j_uri": args.neo4j_uri})

    report = run_evaluation(questions_path=args.questions, settings=cfg)
    md = format_markdown_report(report)
    print(md)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
        print(f"Saved report -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
