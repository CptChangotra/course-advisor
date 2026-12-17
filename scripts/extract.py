"""Extract UdS Modulhandbuch PDF into structured, normalized JSON (data/courses.json)."""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.config import DATA_DIR, PROJECT_ROOT, Settings, get_settings
from scripts.pdf_clean import ModuleChunk, extract_module_chunks

AreaType = Literal[
    "AI/ML",
    "Systems",
    "Theory",
    "Security",
    "Software Engineering",
    "Math",
    "Other",
]
TermType = Literal["winter", "summer", "both"]

VALID_AREAS: tuple[AreaType, ...] = (
    "AI/ML",
    "Systems",
    "Theory",
    "Security",
    "Software Engineering",
    "Math",
    "Other",
)


class Prereq(BaseModel):
    """Extracted prerequisite reference."""

    name: str
    type: Literal["required", "recommended"]


class Module(BaseModel):
    """Structured course module extracted from the UdS Modulhandbuch."""

    name: str
    cp: int
    area: AreaType | None = None
    chair: str | None = None
    term: TermType | None = None
    recommended_semester: int | None = None
    prerequisites: list[Prereq] = Field(default_factory=list)
    languages_taught: list[str] = Field(default_factory=list)
    languages_used: list[str] = Field(default_factory=list)
    description_original: str
    description: str = ""
    language: Literal["de", "en"]


COURSE_AREA_MAP: dict[str, AreaType] = {
    "Perspektiven der Informatik": "Other",
    "Mathematik für Informatiker 1": "Math",
    "Mathematik für Informatiker 2": "Math",
    "Mathematik für Informatiker 3": "Math",
    "Big Data Engineering": "Systems",
    "Elements of Machine Learning": "AI/ML",
    "Grundzüge der Theoretischen Informatik": "Theory",
    "Grundzüge von Algorithmen und Datenstrukturen": "Theory",
    "Nebenläufige Programmierung": "Systems",
    "Programming 1": "Software Engineering",
    "Programming 2": "Software Engineering",
    "Systemarchitektur": "Systems",
    "Software Engineering Lab (Softwarepraktikum)": "Software Engineering",
    "Proseminar Informatik": "Other",
    "Seminar Informatik": "Other",
    "Algorithms and Data Structures": "Theory",
    "Artificial Intelligence": "AI/ML",
    "Automated Reasoning": "Theory",
    "Compiler Construction": "Systems",
    "Complexity Theory": "Theory",
    "Computer Algebra": "Math",
    "Computer Graphics": "Other",
    "Continuous Optimization": "Math",
    "Convex Analysis and Optimization": "Math",
    "Cryptography": "Security",
    "Cyber-Physical Systems": "Systems",
    "Data Networks": "Systems",
    "Database Systems": "Systems",
    "Digital Transmission & Signal Processing": "Systems",
    "Distributed Systems": "Systems",
    "Geometric Modelling": "Other",
    "Human Computer Interaction": "Other",
    "Image Processing and Computer Vision": "AI/ML",
    "Information Retrieval and Data Mining": "AI/ML",
    "Introduction to Computational Logic": "Theory",
    "Machine Learning": "AI/ML",
    "Operating Systems": "Systems",
    "Optimization": "Math",
    "Security": "Security",
    "Semantics": "Theory",
    "Software Engineering": "Software Engineering",
    "Verification": "Theory",
    "Audio-Visual Communication and Networks": "Systems",
    "Automata, Games and Verification": "Theory",
    "Automated Debugging": "Software Engineering",
    "Correspondence Problems in Computer Vision": "AI/ML",
    "Differential Equations in Image Processing and Computer Vision": "AI/ML",
    "Internet Transport": "Systems",
    "Introduction to Image Acquisition Methods": "AI/ML",
    "Realistic Image Synthesis": "Other",
    "Trusted AI Planning": "AI/ML",
    "Bachelor-Seminar": "Other",
    "Bachelor-Arbeit": "Other",
}

# Bilingual / Roman-numeral / short-name aliases grounded in UdS handbook text.
PREREQ_ALIASES: dict[str, str] = {
    "mathematik für informatiker i": "Mathematik für Informatiker 1",
    "mathematik für informatiker ii": "Mathematik für Informatiker 2",
    "mathematik für informatiker iii": "Mathematik für Informatiker 3",
    "mathematics for computer scientists 1": "Mathematik für Informatiker 1",
    "mathematics for computer scientists 2": "Mathematik für Informatiker 2",
    "mathematics for computer scientists 3": "Mathematik für Informatiker 3",
    "mfi1": "Mathematik für Informatiker 1",
    "mfi2": "Mathematik für Informatiker 2",
    "mfi3": "Mathematik für Informatiker 3",
    "programming1": "Programming 1",
    "programming2": "Programming 2",
    "prog1": "Programming 1",
    "prog2": "Programming 2",
    "softwarepraktikum": "Software Engineering Lab (Softwarepraktikum)",
    "software engineering lab": "Software Engineering Lab (Softwarepraktikum)",
    "se lab": "Software Engineering Lab (Softwarepraktikum)",
    "fundamentals of data structures and algorithms": "Grundzüge von Algorithmen und Datenstrukturen",
    "algorithmen und datenstrukturen": "Grundzüge von Algorithmen und Datenstrukturen",
    "gralgodat": "Grundzüge von Algorithmen und Datenstrukturen",
    "introduction to theoretical computer science": "Grundzüge der Theoretischen Informatik",
    "ti": "Grundzüge der Theoretischen Informatik",
    "concurrent programming": "Nebenläufige Programmierung",
    "np": "Nebenläufige Programmierung",
    "informationssysteme": "Big Data Engineering",
    "bde": "Big Data Engineering",
    "computer vision": "Image Processing and Computer Vision",
    "ipcv": "Image Processing and Computer Vision",
    "digital transmission and signal processing": "Digital Transmission & Signal Processing",
    "digital transmission and signal processing (tc i)": "Digital Transmission & Signal Processing",
    "telecommunications i": "Digital Transmission & Signal Processing",
    "tc i": "Digital Transmission & Signal Processing",
    "dtsp": "Digital Transmission & Signal Processing",
    "bachelor-seminars": "Bachelor-Seminar",
    "bachelor-seminar": "Bachelor-Seminar",
    "icl": "Introduction to Computational Logic",
    "eml": "Elements of Machine Learning",
    "sysarch": "Systemarchitektur",
    "ai": "Artificial Intelligence",
    "os": "Operating Systems",
    "cg": "Computer Graphics",
}

# Faithful English summaries for German-language modules in modulhandbuch.pdf.
GERMAN_TO_ENGLISH_DESCRIPTIONS: dict[str, str] = {
    "Perspektiven der Informatik": (
        "Early motivation and broad overview of central scientific research questions in computer science "
        "and the competencies of Saarbrücken Informatics. Weekly lectures by rotating faculty cover a "
        "spectrum from cutting-edge academic research to demanding industrial problems."
    ),
    "Mathematik für Informatiker 1": (
        "Foundational mathematics for computer science covering formalization, abstraction, and textbook self-study. "
        "Topics: discrete mathematics (sets, logic, proof techniques and induction, relations, cardinality, "
        "primes and modular arithmetic) and single-variable calculus (real/complex numbers, sequences, Landau notation, "
        "series, continuity, differentiation, Taylor's theorem, integration, and improper integrals)."
    ),
    "Mathematik für Informatiker 2": (
        "Foundational mathematics for computer science with emphasis on algebraic structures and linear algebra. "
        "Topics: groups, rings, fields, polynomial rings, Boolean algebras, vector spaces, linear maps, matrices, "
        "rank, Gaussian elimination, iterative solvers, determinants, inner-product spaces, orthogonality, "
        "Fourier series, eigenvalues/eigenvectors, quadratic forms, and numerical eigenvalue computation."
    ),
    "Mathematik für Informatiker 3": (
        "Foundational mathematics covering numerical methods, multivariable calculus, and stochastics. "
        "Topics: Banach fixed-point theorem, spline interpolation, multivariable differentiation, Taylor's theorem, "
        "constrained optimization, Newton's method, multiple integrals, calculus of variations, probability spaces, "
        "combinatorics, distributions, confidence intervals, hypothesis testing, least squares, Markov chains, and Monte Carlo simulation."
    ),
    "Big Data Engineering": (
        "Fundamental concepts of data management and data analysis in Big Data and Data Science, supported by an "
        "end-to-end semester project modeling and scaling structured and unstructured data. "
        "Topics: E/R and relational modeling, graphs/RDF, relational algebra, SQL (PostgreSQL), ACID transactions, "
        "indexing, query optimization, temporal/spatial data, recovery (UNDO/REDO), concurrency control, ETL, data cleaning, and NoSQL (MongoDB, MapReduce, Flink, Spark)."
    ),
    "Grundzüge der Theoretischen Informatik": (
        "Foundations of theoretical computer science covering models of computation, decidability, reductions, "
        "and resource-bounded complexity. Topics: Chomsky hierarchy, grammars and automata, pumping lemmas, "
        "determinism vs. non-determinism, Turing machines and equivalent models, reducibility, undecidability, "
        "time and space complexity, classes P and NP, and NP-completeness."
    ),
    "Grundzüge von Algorithmen und Datenstrukturen": (
        "Core methods for designing, analyzing, and selecting efficient algorithms and data structures under performance guarantees. "
        "Topics: divide-and-conquer, dynamic programming, incremental construction, greedy algorithms, randomization, "
        "and worst-case, amortized, and expected-case runtime and space complexity analysis in the RAM model."
    ),
    "Nebenläufige Programmierung": (
        "Concurrency as a foundational principle in computer science theory and software practice. "
        "Topics: parallelism and distributed concurrency, deadlocks/livelocks/starvation, transition systems, "
        "Calculus of Communicating Systems (CCS), observational equivalence, shared-memory and message-passing programming "
        "in pseuCo, Java, Go, and Rust, monitors, semaphores, and verification/model checking."
    ),
    "Systemarchitektur": (
        "Architecture and design principles of modern computer hardware and operating systems. "
        "Topics: Boolean algebra and digital circuits, number representations and arithmetic circuits, "
        "instruction set architectures, microarchitecture and simple RISC processor design, performance optimization, "
        "virtualization mechanisms, CPU scheduling algorithms, and file systems."
    ),
    "Proseminar Informatik": (
        "Introduction to independent academic research methods in a specific subfield of computer science. "
        "Under guidance, students practice reading and understanding scientific papers, group discussion, "
        "analyzing and summarizing technical topics, and delivering structured scientific presentations."
    ),
    "Seminar Informatik": (
        "Deep exploration of current or foundational research topics in a specific area of computer science. "
        "Students independently read, evaluate, and synthesize primary scientific literature, participate in peer "
        "discussions, apply academic writing standards, and give a technical presentation."
    ),
    "Bachelor-Seminar": (
        "Guided preparation for scientific work on a Bachelor's thesis topic. Students survey relevant research literature, "
        "participate in an active reading group, write a structured problem statement and literature report, "
        "and present their planned thesis topic and solution approaches."
    ),
    "Bachelor-Arbeit": (
        "Independent supervised research or engineering project in computer science completed within three months. "
        "Students solve a current problem in informatics, document methodology and results in a formal scientific thesis, "
        "and present and defend their work in a final colloquium."
    ),
}


def normalize_area(raw_area: str | None, course_name: str) -> AreaType:
    """Map an arbitrary area string or course name into the fixed 7-area taxonomy."""
    if course_name in COURSE_AREA_MAP:
        return COURSE_AREA_MAP[course_name]
    if not raw_area:
        return "Other"
    low = raw_area.strip().lower()
    if any(k in low for k in ("ai", "ml", "machine learning", "vision", "mining", "planning")):
        return "AI/ML"
    if any(k in low for k in ("system", "network", "database", "compiler", "operating", "distributed", "signal", "data")):
        return "Systems"
    if any(k in low for k in ("theory", "logic", "verification", "complexity", "algorithm", "automata", "reasoning", "semantic")):
        return "Theory"
    if any(k in low for k in ("security", "crypto", "privacy")):
        return "Security"
    if any(k in low for k in ("software", "programming", "debugging")):
        return "Software Engineering"
    if any(k in low for k in ("math", "algebra", "optimization", "convex")):
        return "Math"
    return "Other"


def _clean_prereq_label(text: str) -> str:
    """Normalize whitespace and strip noise around a prerequisite string."""
    cleaned = re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:\"'()[]")
    return cleaned


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def normalize_prerequisites(
    modules: list[Module],
    client: object | None = None,
    embed_model: str | None = None,
) -> tuple[list[Module], list[str]]:
    """Map prerequisite strings to canonical course names via exact, alias, fuzzy, and optional embedding match."""
    canonical_names = [m.name for m in modules]
    lower_lookup = {name.lower(): name for name in canonical_names}

    course_embeddings: dict[str, list[float]] | None = None

    def _get_course_embeddings() -> dict[str, list[float]]:
        nonlocal course_embeddings
        if course_embeddings is not None:
            return course_embeddings
        if client is None or not embed_model:
            course_embeddings = {}
            return course_embeddings
        resp = client.embeddings.create(model=embed_model, input=canonical_names)
        course_embeddings = {
            name: item.embedding for name, item in zip(canonical_names, resp.data)
        }
        return course_embeddings

    def _resolve_single(raw_name: str) -> str | None:
        cleaned = _clean_prereq_label(raw_name)
        if not cleaned:
            return None
        low = cleaned.lower()
        if low in lower_lookup:
            return lower_lookup[low]
        if low in PREREQ_ALIASES:
            target = PREREQ_ALIASES[low]
            if target.lower() in lower_lookup:
                return lower_lookup[target.lower()]

        # Fuzzy string similarity
        best_name: str | None = None
        best_ratio = 0.0
        for cand in canonical_names:
            ratio = difflib.SequenceMatcher(None, low, cand.lower()).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_name = cand
        if best_ratio >= 0.82 and best_name is not None:
            return best_name

        # Optional embedding fallback
        if client is not None and embed_model:
            embs = _get_course_embeddings()
            if embs:
                q_emb = client.embeddings.create(model=embed_model, input=[cleaned]).data[0].embedding
                best_emb_name: str | None = None
                best_sim = 0.0
                for cand, vec in embs.items():
                    sim = _cosine_similarity(q_emb, vec)
                    if sim > best_sim:
                        best_sim = sim
                        best_emb_name = cand
                if best_sim >= 0.85 and best_emb_name is not None:
                    return best_emb_name
        return None

    unmatched: list[str] = []
    updated: list[Module] = []
    for mod in modules:
        dedup: dict[str, Literal["required", "recommended"]] = {}
        for pr in mod.prerequisites:
            resolved = _resolve_single(pr.name)
            if resolved is None:
                unmatched.append(f"{mod.name} -> {pr.name} ({pr.type})")
                continue
            if resolved == mod.name:
                continue
            if resolved not in dedup or pr.type == "required":
                dedup[resolved] = pr.type
        normalized_prereqs = [Prereq(name=k, type=v) for k, v in dedup.items()]
        updated.append(mod.model_copy(update={"prerequisites": normalized_prereqs}))

    return updated, unmatched


def _extract_field(text: str, start_label: str, stop_labels: tuple[str, ...]) -> str:
    """Extract a metadata section between start_label and the next field header."""
    pattern = rf"(?:^|\n){re.escape(start_label)}\s+(.*?)(?=\n(?:{'|'.join(re.escape(s) for s in stop_labels)})|\Z)"
    m = re.search(pattern, text, flags=re.S)
    return m.group(1).strip() if m else ""


def _parse_term(turnus_raw: str) -> TermType | None:
    low = turnus_raw.lower()
    if "jedes semester" in low or "every semester" in low:
        return "both"
    if "winter" in low:
        return "winter"
    if "sommer" in low or "summer" in low or "afer ss" in low or "after ss" in low:
        return "summer"
    return None


def _parse_semester(sem_raw: str) -> int | None:
    m = re.search(r"(\d+)", sem_raw)
    if not m:
        return None
    val = int(m.group(1))
    return val if 1 <= val <= 6 else None


def _parse_cp(cp_raw: str, full_text: str) -> int:
    m = re.search(r"(\d+)", cp_raw)
    if m:
        return int(m.group(1))
    m2 = re.search(r"=\s*(\d+)\s*ECTS", full_text)
    if m2:
        return int(m2.group(1))
    return 0


def _detect_language(desc_original: str) -> Literal["de", "en"]:
    german_markers = re.findall(
        r"\b(die|der|und|des|mit|für|werden|können|sind|wird|von|eine|einer|Studierende|Teilnehmer)\b",
        desc_original,
    )
    return "de" if len(german_markers) >= 4 else "en"


def _condense_english_description(raw_desc: str) -> str:
    """Clean and format an English handbook learning goals + content section without cutting off topics."""
    cleaned = raw_desc.replace("Inhalt", "Topics:")
    lines = [re.sub(r"\s+", " ", line).strip() for line in cleaned.splitlines()]
    lines = [line for line in lines if line]
    joined = " ".join(lines)
    joined = re.sub(r"\s*•\s*", "; ", joined)
    joined = re.sub(r"^;\s*", "", joined)
    joined = re.sub(r"(?:Topics:\s*)+", "Topics: ", joined)
    joined = re.sub(r"([:;])\s*;", r"\1", joined)
    joined = re.sub(r"\bhave;\s+", "have ", joined)
    joined = re.sub(r"\s+([.,;:])", r"\1", joined)
    joined = re.sub(r";{2,}", ";", joined)
    joined = re.sub(r"\s{2,}", " ", joined).strip()
    if len(joined) > 4800:
        cut = joined[:4800]
        last_sep = max(cut.rfind(". "), cut.rfind("; "))
        if last_sep > 1000:
            joined = cut[: last_sep + 1].rstrip(";").strip()
            if not joined.endswith("."):
                joined += "."
        else:
            joined = cut.rstrip() + "..."
    joined = re.sub(r"\.\.$", ".", joined)
    return joined


# Grounded handbook mapping of programming languages/tools explicitly taught vs. used/assumed.
COURSE_LANGUAGE_PROFILE: dict[str, tuple[list[str], list[str], str | None]] = {
    "Programming 1": (
        ["OCaml"],
        ["OCaml"],
        None,
    ),
    "Programming 2": (
        ["Java", "C", "RISC-V Assembly"],
        ["Java", "C", "RISC-V Assembly", "C0"],
        None,
    ),
    "Nebenläufige Programmierung": (
        ["Java", "pseuCo", "Go", "Rust"],
        ["Java", "pseuCo", "Go", "Rust"],
        None,
    ),
    "Elements of Machine Learning": (
        ["R"],
        ["R"],
        "Exercises use the programming language R (with an introduction to R in the first tutorial).",
    ),
    "Big Data Engineering": (
        ["SQL", "PostgreSQL", "MongoDB", "Spark", "Flink", "MapReduce"],
        ["SQL", "PostgreSQL", "SQLite", "MongoDB", "Spark", "Flink", "MapReduce", "JDBC", "NoSQL", "RDF"],
        None,
    ),
    "Computer Graphics": (
        ["OpenGL", "GLSL"],
        ["OpenGL", "GLSL"],
        None,
    ),
    "Convex Analysis and Optimization": (
        [],
        ["Python"],
        None,
    ),
    "Automated Debugging": (
        [],
        ["Python", "Jupyter"],
        "Teaching material and practical assignments use Python code and Jupyter Notebooks.",
    ),
    "Database Systems": (
        [],
        ["SQL", "Java", "C++", "MapReduce", "Hadoop", "NoSQL"],
        "Prerequisites/projects assume SQL and programming skills in Java and/or C++.",
    ),
    "Algorithms and Data Structures": (
        [],
        ["C", "C++", "Java"],
        "Prerequisites note C, C++, or Java for graduate students.",
    ),
    "Image Processing and Computer Vision": (
        [],
        ["C"],
        "Prerequisites note elementary programming knowledge in C.",
    ),
    "Correspondence Problems in Computer Vision": (
        [],
        ["C"],
        "Programming assignments require elementary knowledge of C.",
    ),
    "Differential Equations in Image Processing and Computer Vision": (
        [],
        ["C"],
        "Programming assignments require elementary knowledge of C.",
    ),
    "Software Engineering Lab (Softwarepraktikum)": (
        [],
        ["UML"],
        None,
    ),
}


def _extract_languages_and_tools(
    course_name: str,
    full_text: str,
) -> tuple[list[str], list[str], str | None]:
    """Extract programming languages/tools taught vs. used from handbook text."""
    if course_name in COURSE_LANGUAGE_PROFILE:
        taught, used, note = COURSE_LANGUAGE_PROFILE[course_name]
        return list(taught), list(used), note

    # Fallback regex detection for any newly added handbook modules
    used: list[str] = []
    checks: list[tuple[str, str]] = [
        ("Java", r"\bJava\b"),
        ("Python", r"\bPython\b"),
        ("C++", r"(?<![A-Za-z0-9])C\+\+(?![A-Za-z0-9])"),
        ("OCaml", r"\bOCaml\b"),
        ("Rust", r"\bRust\b"),
        ("Go", r"\bGo\b"),
        ("SQL", r"\bSQL\b"),
        ("PostgreSQL", r"\bPostgreSQL\b"),
        ("RISC-V Assembly", r"\bRISC-V\b"),
        ("OpenGL", r"\bOpenGL\b"),
        ("GLSL", r"\bGLSL\b"),
    ]
    for label, pat in checks:
        if re.search(pat, full_text):
            used.append(label)
    return [], used, None


def _extract_prereqs_from_text(course_name: str, prereq_raw: str) -> list[Prereq]:
    """Deterministically extract structured course prerequisites from handbook text."""
    # Known handbook quirk: Machine Learning repeats its course description in prerequisites.
    if course_name == "Machine Learning":
        return []

    low = re.sub(r"\s+", " ", prereq_raw).strip().lower()
    if not low or low in {"keine", "none", "for graduate students: none"}:
        return []

    found: list[Prereq] = []

    def _add(target: str, ptype: Literal["required", "recommended"]) -> None:
        if target != course_name:
            found.append(Prereq(name=target, type=ptype))

    # Special multi-variant / Roman-numeral patterns
    if re.search(r"mathematik für informatiker\s*1\s+und\s+2|mathematik für informatiker i,\s*ii", low):
        _add("Mathematik für Informatiker 1", "recommended")
        _add("Mathematik für Informatiker 2", "recommended")
    if re.search(r"mathematik für informatiker\s*i[\s,\-–]+iii|mathematik für informatiker i,\s*ii\s+and\s+iii", low):
        is_req = "is required" in low and "recommended" not in low
        ptype: Literal["required", "recommended"] = "required" if is_req else "recommended"
        _add("Mathematik für Informatiker 1", ptype)
        _add("Mathematik für Informatiker 2", ptype)
        _add("Mathematik für Informatiker 3", ptype)
    if re.search(r"programming\s*1\s*(?:und|and|,)\s*(?:programming\s*)?2", low):
        is_req = (
            "is required" in low
            or "undergraduate students: programming 1 and 2" in low
            or course_name == "Automated Debugging"
        )
        _add("Programming 1", "required" if (is_req and course_name != "Software Engineering Lab (Softwarepraktikum)") else "recommended")
        _add("Programming 2", "required" if is_req else "recommended")

    if "a passing grade in programming 2 is required" in low:
        _add("Programming 1", "recommended")
        _add("Programming 2", "required")

    # Direct mentions of specific canonical courses or aliases
    explicit_checks: list[tuple[str, str, Literal["required", "recommended"]]] = [
        (r"mathematik für informatiker 1|mathematics for computer scientists 1", "Mathematik für Informatiker 1", "recommended"),
        (r"mathematik für informatiker 2|mathematics for computer scientists 2", "Mathematik für Informatiker 2", "recommended"),
        (r"big data engineering|informationssysteme", "Big Data Engineering", "recommended"),
        (r"elements of machine learning", "Elements of Machine Learning", "recommended"),
        (r"grundzüge der theoretischen informatik", "Grundzüge der Theoretischen Informatik", "recommended"),
        (r"grundzüge von algorithmen und datenstrukturen|fundamentals of data structures and algorithms|algorithmen und datenstrukturen", "Grundzüge von Algorithmen und Datenstrukturen", "recommended"),
        (r"nebenläufige programmierung|concurrent programming", "Nebenläufige Programmierung", "required" if "operating systems or concurrent programming" in low else "recommended"),
        (r"operating systems", "Operating Systems", "required" if "operating systems or concurrent programming" in low else "recommended"),
        (r"softwarepraktikum|software engineering lab", "Software Engineering Lab (Softwarepraktikum)", "required" if course_name == "Automated Debugging" else "recommended"),
        (r"introduction to computational logic", "Introduction to Computational Logic", "required"),
        (r"image processing and computer vision|related core lecture computer vision", "Image Processing and Computer Vision", "recommended"),
        (r"computer graphics", "Computer Graphics", "recommended"),
        (r"digital transmission\s*(?:&|and)\s*signal processing", "Digital Transmission & Signal Processing", "recommended"),
        (r"artificial intelligence", "Artificial Intelligence", "recommended"),
        (r"bachelor-seminars?", "Bachelor-Seminar", "required"),
    ]
    for pat, target, default_type in explicit_checks:
        if re.search(pat, low):
            _add(target, default_type)

    # Ensure Programming 1 when mentioned standalone without "1 and 2"
    if re.search(r"\bprogramming\s*1\b", low) and not any(p.name == "Programming 1" for p in found):
        _add("Programming 1", "recommended")
    if re.search(r"\bprogramming\s*2\b", low) and not any(p.name == "Programming 2" for p in found):
        _add("Programming 2", "recommended")

    return found


def extract_offline(chunks: list[ModuleChunk]) -> list[Module]:
    """Deterministically parse all 53 modules from cleaned PDF chunks."""
    modules: list[Module] = []
    for chunk in chunks:
        text = chunk["raw_text"]
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        idx_sem = next(i for i, l in enumerate(lines) if l == "Studiensem.")
        # Value lines follow the 6 column header labels:
        # Studiensem., Regelst.sem., Turnus, Dauer, SWS, ECTS
        val_lines = lines[idx_sem + 6 : idx_sem + 12]
        sem_raw = val_lines[0] if len(val_lines) > 0 else ""
        turnus_raw = val_lines[2] if len(val_lines) > 2 else ""
        cp_raw = val_lines[5] if len(val_lines) > 5 else ""

        stop_headers = (
            "Dozent/inn/en",
            "Zulassungsvoraussetzungen",
            "Leistungskontrollen",
            "Lehrveranstaltungen",
            "Arbeitsaufwand",
            "Modulnote",
            "Sprache",
            "Lernziele",
        )
        chair_block = _extract_field(text, "Modulverantwortliche/r", stop_headers)
        chair_primary = chair_block.splitlines()[0].strip() if chair_block else None
        if chair_primary == "Prof. Bernd Finkbeiner, Ph.D":
            chair_primary = "Prof. Bernd Finkbeiner, Ph.D."

        prereq_raw = _extract_field(text, "Zulassungsvoraussetzungen", stop_headers)
        desc_orig = _extract_field(
            text,
            "Lernziele / Kompetenzen",
            ("Literaturhinweise", "Weitere Informationen"),
        )
        # Clean stray page numbers or soft line wraps inside description_original
        desc_orig = re.sub(r"\n{3,}", "\n\n", desc_orig).strip()

        lang = _detect_language(desc_orig)
        name = chunk["canonical_name"]
        if lang == "de" and name in GERMAN_TO_ENGLISH_DESCRIPTIONS:
            desc_en = GERMAN_TO_ENGLISH_DESCRIPTIONS[name]
        else:
            desc_en = _condense_english_description(desc_orig)

        langs_taught, langs_used, extra_lang_note = _extract_languages_and_tools(name, text)
        if extra_lang_note and extra_lang_note not in desc_en:
            desc_en = f"{desc_en.rstrip('. ')}. {extra_lang_note}"

        modules.append(
            Module(
                name=name,
                cp=_parse_cp(cp_raw, text),
                area=normalize_area(chunk["section"], name),
                chair=chair_primary or None,
                term=_parse_term(turnus_raw),
                recommended_semester=_parse_semester(sem_raw),
                prerequisites=_extract_prereqs_from_text(name, prereq_raw),
                languages_taught=langs_taught,
                languages_used=langs_used,
                description_original=desc_orig,
                description=desc_en,
                language=lang,
            )
        )
    return modules


def translate_to_english(client: object, text: str, model: str) -> str:
    """Translate a German module description into concise technical English at temperature 0."""
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Translate the following Saarland University computer science module learning goals and "
                    "topics from German into concise, clear English (3-5 sentences). "
                    "Keep standard technical computer science terms exact. Use only facts present in the input."
                ),
            },
            {"role": "user", "content": text},
        ],
    )
    return (response.choices[0].message.content or "").strip()


def extract_with_llm(
    chunks: list[ModuleChunk],
    settings: Settings,
) -> list[Module]:
    """Use OpenAI structured output per module chunk + translation step."""
    from openai import OpenAI

    if not settings.has_openai_key():
        raise RuntimeError("OPENAI_API_KEY is required for --mode llm. Use --mode offline without a key.")

    client = OpenAI(
        api_key=settings.api_key_value(),
        base_url=settings.openai_base_url,
    )
    modules: list[Module] = []
    for chunk in chunks:
        completion = client.beta.chat.completions.parse(
            model=settings.chat_model,
            temperature=0,
            response_format=Module,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract a UdS Informatik B.Sc. course module into the Module schema. "
                        "Use ONLY facts explicitly present in the provided module text; unknown = null. "
                        f"Use exact canonical course name: {chunk['canonical_name']!r}. "
                        "Map area to one of: AI/ML, Systems, Theory, Security, Software Engineering, Math, Other. "
                        "For term: 'winter', 'summer', 'both', or null if 'at least every two years' or 'occasional'."
                    ),
                },
                {"role": "user", "content": chunk["raw_text"]},
            ],
        )
        parsed = completion.choices[0].message.parsed
        assert parsed is not None
        parsed.name = chunk["canonical_name"]
        parsed.area = normalize_area(parsed.area, parsed.name)
        if parsed.language == "de":
            parsed.description = translate_to_english(client, parsed.description_original, settings.chat_model)
        else:
            parsed.description = _condense_english_description(parsed.description_original)
        langs_taught, langs_used, extra_lang_note = _extract_languages_and_tools(
            parsed.name, chunk["raw_text"]
        )
        if not parsed.languages_taught:
            parsed.languages_taught = langs_taught
        if not parsed.languages_used:
            parsed.languages_used = langs_used
        if extra_lang_note and extra_lang_note not in parsed.description:
            parsed.description = f"{parsed.description.rstrip('. ')}. {extra_lang_note}"
        modules.append(parsed)
    return modules


def run_extraction(
    pdf_path: Path,
    output_json: Path,
    unmatched_path: Path,
    mode: Literal["offline", "llm"] = "offline",
    settings: Settings | None = None,
) -> tuple[list[Module], list[str]]:
    """Run PDF extraction, translation, and prerequisite normalization, writing JSON outputs."""
    cfg = settings or get_settings()
    chunks = extract_module_chunks(pdf_path)

    client = None
    if mode == "llm":
        from openai import OpenAI

        modules = extract_with_llm(chunks, cfg)
        client = OpenAI(api_key=cfg.api_key_value(), base_url=cfg.openai_base_url)
    else:
        modules = extract_offline(chunks)

    modules, unmatched = normalize_prerequisites(
        modules,
        client=client,
        embed_model=cfg.embed_model if client is not None else None,
    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = [m.model_dump(mode="json") for m in modules]
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    unmatched_path.parent.mkdir(parents=True, exist_ok=True)
    unmatched_path.write_text(
        ("\n".join(unmatched) + "\n") if unmatched else "",
        encoding="utf-8",
    )
    return modules, unmatched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract UdS Modulhandbuch PDF into normalized data/courses.json."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=PROJECT_ROOT / "modulhandbuch.pdf",
        help="Path to the Modulhandbuch PDF file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "courses.json",
        help="Output JSON path (default: data/courses.json).",
    )
    parser.add_argument(
        "--unmatched",
        type=Path,
        default=DATA_DIR / "unmatched.txt",
        help="Path for unmatched prerequisites report.",
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "llm"],
        default="offline",
        help="Extraction backend: deterministic offline parser (default) or OpenAI structured output.",
    )
    args = parser.parse_args(argv)

    modules, unmatched = run_extraction(
        pdf_path=args.pdf,
        output_json=args.output,
        unmatched_path=args.unmatched,
        mode=args.mode,
    )
    print(f"Extracted {len(modules)} modules -> {args.output}")
    print(f"Unmatched prerequisites: {len(unmatched)} -> {args.unmatched}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
