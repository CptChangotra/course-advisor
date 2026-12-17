"""Grounded course advisor answer synthesis via LangChain ChatOpenAI."""

from __future__ import annotations

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import Settings
from app.models import CourseCard
from app.retrieval import UpstreamServiceError, _sanitize_detail, extract_query_areas

SYSTEM_PROMPT = """You are the Saarland University (UdS) B.Sc. Informatik Course Advisor.
Your sole source of truth is the COURSE CONTEXT below retrieved from the official Modulhandbuch.

Strict grounding rules:
1. Recommend ONLY courses explicitly listed in COURSE CONTEXT. NEVER invent, guess, or mention any course title not present in COURSE CONTEXT.
2. Check "Languages taught" and "Languages/tools used" carefully: NEVER claim a course teaches a programming language or tool (e.g., Java, Python, C, OCaml, R, SQL) unless that exact language appears in that course's Languages/Summary fields in COURSE CONTEXT. Clearly distinguish courses that teach a language from courses that only assume/use it in projects.
3. For each recommended course, state clearly:
   - Exact course name (verbatim from context) and CP (ECTS credits)
   - Term offered (note "irregular / at least every two years" when term is null)
   - Why it fits the student's question (including exact programming languages/topics if asked)
   - Prerequisites the student must or should finish first (clearly distinguish required vs. recommended; do NOT present prerequisite courses as teaching the requested language unless they actually do)
4. If the student asks for a course or topic that has nothing to do with Informatik (Computer Science) or Mathematics, OR if none of the courses in COURSE CONTEXT genuinely match the student's topic (or relevance scores are too low to fit), explicitly state that no matching course was found in the UdS B.Sc. Informatik catalogue. Do NOT force unrelated recommendations, and do NOT show, list, or mention any study path, prerequisite chain, or prerequisite courses at all. However, DO accept vague or colloquial Informatik/Math terms and map them to the closest relevant CS/Math courses in COURSE CONTEXT.
5. Reply in the language specified below (if set to auto, match the language of the student's question).
6. End your answer with ONLY the single closing reminder matching your reply language (do not print both):
   - If replying in English: "Note: Please check LSF and the official Modulhandbuch before enrolling."
   - If replying in German: "Hinweis: Bitte prüfe vor der Anmeldung das LSF sowie das offizielle Modulhandbuch."
"""

USER_PROMPT = """Student context: semester={semester_label} | target term={term_label}
Reply language rule: {language_rule}
Relevance signal: {relevance_note}

COURSE CONTEXT:
{context_block}

Student question:
{question}"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ]
)


def format_course_context(courses: list[CourseCard]) -> str:
    """Format retrieved CourseCard objects into a grounded prompt context block."""
    if not courses:
        return "No matching courses were retrieved from the catalogue."

    blocks: list[str] = []
    for idx, c in enumerate(courses, start=1):
        term_str = c.term if c.term else "irregular (at least every two years)"
        sem_str = f"Semester {c.semester}" if c.semester is not None else "Not specified"
        prereq_str = (
            ", ".join(f"{p.name} ({p.type})" for p in c.prerequisites)
            if c.prerequisites
            else "None"
        )
        chain_str = (
            " -> ".join(c.prereq_chain)
            if c.prereq_chain
            else "None"
        )
        graph_tag = " [Surfaced via prerequisite graph]" if c.via_graph else ""
        taught_str = ", ".join(c.languages_taught) if c.languages_taught else "None specified"
        used_str = ", ".join(c.languages_used) if c.languages_used else "None specified"
        blocks.append(
            f"[{idx}] {c.name}{graph_tag}\n"
            f"  CP: {c.cp} | Recommended: {sem_str} | Term: {term_str} | Term fit: {'yes' if c.term_fit else 'mismatch'}\n"
            f"  Area: {c.area or 'Other'} | Chair: {c.chair or 'Not specified'} | Vector score: {c.score:.4f}\n"
            f"  Languages taught: {taught_str} | Languages/tools used or assumed: {used_str}\n"
            f"  Direct prerequisites: {prereq_str}\n"
            f"  Prerequisite study path (1-3 hops): {chain_str}\n"
            f"  Summary: {c.description}"
        )
    return "\n\n".join(blocks)


class CourseAdvisorLLM:
    """Synthesizes grounded course advice using LangChain ChatOpenAI."""

    def __init__(self, settings: Settings, chat_model: Any | None = None) -> None:
        self.settings = settings
        self._chat_model = chat_model

    def _get_chat_model(self) -> Any:
        if self._chat_model is not None:
            return self._chat_model
        if not self.settings.has_openai_key():
            raise UpstreamServiceError(
                "OpenAI",
                "OPENAI_API_KEY is not configured. Add your key to .env and restart.",
            )
        self._chat_model = ChatOpenAI(
            model=self.settings.chat_model,
            api_key=self.settings.api_key_value(),
            base_url=self.settings.openai_base_url,
            temperature=0.1,
            timeout=30,
            max_retries=1,
        )
        return self._chat_model

    def generate_answer(
        self,
        question: str,
        semester: int | None = None,
        preferred_term: str | None = None,
        courses: list[CourseCard] | None = None,
        language: str | None = None,
    ) -> str:
        """Call LangChain prompt + ChatOpenAI chain to produce a grounded answer."""
        courses = courses or []
        if language == "de":
            language_rule = "Reply in German."
        elif language == "en":
            language_rule = "Reply in English."
        else:
            language_rule = "Match the exact language of the student's question (English or German)."

        matched_areas = extract_query_areas(question)
        max_score = max((c.score for c in courses), default=0.0)
        if matched_areas:
            relevance_note = (
                f"Domain match ({', '.join(sorted(matched_areas))}, max similarity={max_score:.3f}). "
                "Recommend the matching courses from COURSE CONTEXT."
            )
        elif max_score < 0.45:
            relevance_note = (
                f"LOW RELEVANCE (max similarity={max_score:.3f}). "
                "Verify carefully whether any course actually matches; if not, state it is not in the catalogue."
            )
        else:
            relevance_note = f"Strongest vector match score: {max_score:.3f}."

        messages = PROMPT_TEMPLATE.format_messages(
            semester_label=str(semester) if semester is not None else "Not specified",
            term_label=preferred_term or "Any term",
            language_rule=language_rule,
            relevance_note=relevance_note,
            context_block=format_course_context(courses),
            question=question,
        )

        llm = self._get_chat_model()
        try:
            response = llm.invoke(messages)
            content = getattr(response, "content", response)
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return str(content).strip()
        except UpstreamServiceError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise UpstreamServiceError(
                "OpenAI",
                _sanitize_detail(exc, self.settings.api_key_value()),
            ) from exc
