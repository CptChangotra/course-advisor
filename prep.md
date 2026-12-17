# Interview Prep Guide: UdS Course Advisor (Neo4j GraphRAG)

> **Goal for tomorrow:** Show not just *that* the app works, but *why* every architectural decision (Neo4j graph modeling, HNSW vector + multi-hop Cypher, PDF CMap repair, LangChain grounding, idempotent caching, Docker healthchecks) solves a real engineering problem.

---

## 1. 30-Second Elevator Pitch & 5-Minute Live Demo Script

### 30-Second Elevator Pitch

> "I built a grounded GraphRAG course advisor for Saarland University's B.Sc. Informatik handbook (`modulhandbuch.pdf`). Because plain vector search misses prerequisite dependencies and semester availability, I modeled all 53 courses, 76 prerequisite links, areas, chairs, and terms in **Neo4j 5** with a 1536-dimensional cosine vector index. A **FastAPI** backend embeds the student's question, runs hybrid vector + 1–3 hop Cypher retrieval to surface prerequisite traps and term fits, synthesizes a grounded answer via **LangChain** (`ChatOpenAI`), and returns both course cards and an interactive **vis-network** subgraph — all packaged into a two-container **Docker Compose** stack with cached embeddings."

### 5-Minute Live Demo Script

1. **System Health (`http://localhost:8000/health`)**:
   - Point out the top-right status pill showing `53 courses (53 embedded)` and `API key ready`. Mention that embeddings are cached in `data/embeddings.json` so restarts cost **$0**.
2. **Neo4j Browser (`http://localhost:7474`)**:
   - Run `MATCH p = (c:Course)-[r:REQUIRES|BELONGS_TO]->(target) RETURN p LIMIT 80;` to show the clean knowledge graph (Course, Area, Chair, Term, `REQUIRES {type: required|recommended}`).
3. **Language-Grounded Query (`Learn Java` chip)**:
   - Ask *"Where can I learn Java?"*. Highlight that `Programming 2` (full OOP/Java syllabus) and `Nebenläufige Programmierung` rank #1 and #2 via rebuilt embeddings + `languages_taught` hybrid signals — without falsely recommending OCaml (`Programming 1`) or Maths.
4. **Broad Query (`AI & Machine Learning` chip) + Prerequisite Path (`Prereqs: Automated Debugging` chip)**:
   - Ask *"I want to take Automated Debugging — what prerequisites do I need first?"* to show the **GraphRAG layer (`via_graph`)** traversing `[:REQUIRES*1..3]` and surfacing `Software Engineering Lab (Softwarepraktikum)` and `Programming 2`.
   - Click **"Study Path"** on a card (`GET /course/{name}`) and toggle **"Hide Area/Chair/Term"** to isolate the clean prerequisite DAG.
5. **Bilingual + Out-of-Catalogue Grounding (`Deutsch` + `Out-of-Catalogue` chips)**:
   - Run *"Ich möchte etwas über Kryptographie und IT-Sicherheit lernen"* to show German-in / German-out grounding over English-indexed nodes.
   - Run *"I want to study organic chemistry synthesis and clinical pharmacology"* to prove the model refuses cleanly (*"not in the catalogue"*) instead of hallucinating.

---

## 2. End-to-End Architecture Walkthrough

```mermaid
flowchart LR
    PDF["modulhandbuch.pdf<br/>(96 pages, 53 modules)"] -->|"scripts/pdf_clean.py<br/>rawdict + PUA/ft fix"| CLEAN["Clean Text Chunks"]
    CLEAN -->|"scripts/extract.py<br/>Pydantic + DE->EN + Normalize"| JSON["data/courses.json<br/>(0 unmatched prereqs)"]
    JSON -->|"scripts/load.py<br/>Batch <=50 + cache"| CACHE["data/embeddings.json"]
    JSON -->|"Two-pass MERGE"| NEO["Neo4j 5<br/>HNSW Vector + Graph"]
    CACHE --> NEO
    UI["frontend/index.html<br/>HTML/JS + vis-network"] -->|"POST /ask"| API["FastAPI (app/main.py)"]
    API -->|"1. Embed query"| OAI["OpenAI Embeddings"]
    API -->|"2. Vector top-12 +<br/>1..3-hop Cypher"| NEO
    API -->|"3. Grounded context"| LLM["LangChain ChatOpenAI<br/>(app/llm.py)"]
```

### Offline Ingestion (`scripts/pdf_clean.py` & `scripts/extract.py`)
- **Input:** `modulhandbuch.pdf` (96 pages, UdS *Modulhandbuch Informatik B.Sc.*, 1. Oktober 2026).
- **PDF Cleaning (`scripts/pdf_clean.py`)**:
  - `extract_module_chunks()` opens the PDF with PyMuPDF (`pymupdf.open`) and extracts text via `page.get_text("rawdict")` instead of plain `get_text("text")`.
  - Why? Plain `get_text("text")` squeezed out spaces on tightly justified LaTeX lines (`Nachweisüberdasinhaltliche...`), while `sort=True` scrambled two-column metadata tables. `_extract_page_rawdict()` reconstructs spaces directly from character bounding boxes (`x0 - prev_x1 > 0.12 * font_size`).
  - `clean_pdf_text()` maps Private Use Area codepoints (`U+E001`–`U+E034` and `U+FB00` ligatures) back to ASCII/Unicode (`PUA_MAP`), repairs dropped `t` in `ft` ligatures (`Sofware` -> `Software`, `afer` -> `after`, `wissenschaflich` -> `wissenschaftlich`, without breaking `of`), and `rejoin_wrapped_hyphens()` joins line-wrapped words while preserving real hyphenated terms (`Cyber-Physical`, `Bachelor-Seminar`).
  - Splits pages 4–96 into **53 module chunks** anchored on `Studiensem.` and `Modulbereich` headers.
- **Extraction, Translation & Normalization (`scripts/extract.py`)**:
  - Defines Pydantic `Prereq` and `Module` schemas (`name`, `cp`, `area`, `chair`, `term`, `recommended_semester`, `prerequisites`, `languages_taught`, `languages_used`, `description_original`, `description`, `language`) without truncating long module syllabi.
  - Supports `--mode offline` (deterministic parser + faithful English descriptions for the 13 German modules) and `--mode llm` (OpenAI structured outputs `client.beta.chat.completions.parse(..., response_format=Module)` + `temperature=0` translation via `translate_to_english()`).
  - `normalize_area()` maps modules into the exact 7-area taxonomy: `AI/ML`, `Systems`, `Theory`, `Security`, `Software Engineering`, `Math`, `Other`.
  - `normalize_prerequisites()` resolves prerequisite strings in 4 stages:
    1. Exact case-insensitive canonical match
    2. UdS bilingual / Roman-numeral / short-code alias table (`PREREQ_ALIASES`, e.g., `Mathematics for Computer Scientists 2` -> `Mathematik für Informatiker 2`, `Concurrent Programming` -> `Nebenläufige Programmierung`, `Sofwarepraktikum` -> `Software Engineering Lab (Softwarepraktikum)`)
    3. Fuzzy string similarity (`difflib.SequenceMatcher >= 0.82`)
    4. Optional embedding cosine similarity (`>= 0.85`)
  - Unmatched strings are written to `data/unmatched.txt` (never silently dropped). Current dataset: **53 modules, 76 prerequisite edges (`17` required, `59` recommended), 0 unmatched**.

### Graph & Vector Loading (`scripts/load.py`)
- `wait_for_neo4j()` polls `driver.verify_connectivity()` up to 30 times (2s delay) so container startup never races Bolt readiness.
- `ensure_schema()` creates 4 uniqueness constraints (`course_name`, `area_name`, `chair_name`, `term_name`) and the Neo4j 5 cosine vector index `course_embedding` (`1536` dimensions).
- `load_or_compute_embeddings()` reads `data/embeddings.json`, computes missing vectors using `build_embedding_text()` (`"{name}. Area: {area}. {description}"`) in batches of `<= 50` (53 modules = 2 API calls), and writes atomically (`tmp` + `replace`). If `OPENAI_API_KEY` is blank, it logs a warning and still loads the graph structure cleanly instead of crashing the container.
- `load_graph()` performs a **two-pass idempotent `MERGE`**:
  - **Pass 1 (`MERGE_NODES_CYPHER`):** `MERGE`s all 53 `Course` nodes, 7 `Area` nodes, 28 `Chair` nodes, 3 `Term` nodes (`winter`, `summer`, `both` — the 36 irregular courses have `term: null` and get no `OFFERED_IN` edge), plus `BELONGS_TO`, `OFFERED_BY`, `OFFERED_IN` edges.
  - **Pass 2 (`MERGE_PREREQS_CYPHER`):** Validates zero dangling prerequisites, then `MATCH`es both endpoints and `MERGE`s all 76 `[:REQUIRES {type}]` edges.
  - Calls `CALL db.awaitIndex('course_embedding', 60)` when embeddings were loaded.

### Online Query Path (`app/main.py`, `app/retrieval.py`, `app/llm.py`, `app/config.py`, `app/models.py`)
- **Configuration (`app/config.py`):** `pydantic-settings` `Settings` loads `.env` (`OPENAI_API_KEY` stored as `SecretStr`, `OPENAI_BASE_URL`, `CHAT_MODEL`, `EMBED_MODEL`, `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`).
- **FastAPI (`app/main.py`):**
  - `lifespan` initializes `GraphRetriever` and `CourseAdvisorLLM` on `app.state` and closes the Neo4j driver on shutdown.
  - `GET /`: serves `frontend/index.html`.
  - `GET /health`: queries Neo4j for `courses_loaded` & `embeddings_loaded`, reports `openai_configured`, returns `200` (`ok`) or `503` (`degraded`).
  - `POST /ask`: validates `AskRequest` (`question` 2–2000 chars, optional `semester` 1–6, optional `language` and `term`), resolves target term (`None` / `"any"` unless `term` or `semester` is provided), embeds query, runs `retrieve_graph()`, guards against empty index (`embedded == 0` -> `503`), synthesizes answer with `CourseAdvisorLLM`, and returns `AskResponse` (`answer`, `courses`, `graph`, `inferred_term`, `latency_ms`).
  - `GET /course/{name}`: returns node metadata, `prerequisites`, `required_by` dependents, and 1–3 hop `study_path` `GraphData` (`404` if missing).
  - `GET /courses`: returns sorted catalogue summary.
- **Hybrid Retrieval (`app/retrieval.py`):**
  - `retrieve_vector_only()`: pure cosine vector top-5 baseline for evaluation comparison.
  - `retrieve_graph()`:
    1. Queries `db.index.vector.queryNodes('course_embedding', 15, $query_embedding)` + `KEYWORD_CANDIDATES_CYPHER` for explicit programming languages/tools (`extract_query_languages`) + `OPTIONAL MATCH` for `Term`, `Area`, `Chair`, and null-safe `REQUIRES` prereqs.
    2. Expands `1..3`-hop prerequisite paths for all seed courses (`MATCH path = (c:Course {name: course_name})-[:REQUIRES*1..3]->(p:Course)`).
    3. Applies language-aware boosts (`+0.30` if taught, `+0.12` if used, `-0.08` if course teaches a disjoint language like OCaml when user asked for Java), gentle title overlap (`+0.04`), and optional term/semester adjustments only when provided.
    4. **Gated Prerequisite-trap promotion:** Only promotes prerequisites (`via_graph=True`) when `semester` is provided or the user explicitly asks about prerequisites/preparation — preventing prerequisite courses from hijacking pure language/topic queries.
    5. Selects top 5 courses, runs BFS (`_bfs_prereq_chain`) for each card's `prereq_chain`, and constructs `GraphData` (`course`, `prereq`, `area`, `chair`, `term` nodes + edges).
- **Answer Synthesis (`app/llm.py`):**
  - Uses **LangChain** (`ChatPromptTemplate` + `ChatOpenAI`, `temperature=0.1`, `timeout=30`, `max_retries=1`).
  - `format_course_context()` formats each retrieved course's CP, recommended semester, term (`irregular (at least every two years)` if null), area, chair, vector score, `[Surfaced via prerequisite graph]` tag, direct prereqs, and 1–3 hop study path.
  - Adds a `LOW RELEVANCE` warning when `max(score) < 0.28` so the LLM triggers rule #3 (*"not in catalogue"*).
  - Enforces 5 strict grounding rules: context-only courses, per-course details (name, CP, term, fit, prereqs), explicit out-of-catalogue refusal, match question language, and mandatory LSF/Modulhandbuch closing note.

### Frontend (`frontend/index.html`)
- Zero-build plain HTML/CSS/JS SPA titled *"Help! What course to take?!"*.
- Escapes all untrusted text via `escapeHtml()` *before* formatting `**bold**` and bullet lists (prevents XSS).
- Renders ranked course cards with CP, term, area, chair, similarity score, `Graph prereq` badge, color-coded `required`/`recommended` pills, and per-card **"Study Path"** buttons (`GET /course/{name}`).
- Renders an interactive `vis-network` graph with node-group colors, solid red (`required`) vs. dashed amber (`recommended`) edges, **"Hide Area/Chair/Term"** toggle, **"Fit View"**, and an offline text fallback if the CDN is unavailable.

### Docker, Evaluation & Tests
- **`Dockerfile` & `entrypoint.sh`:** `python:3.12-slim` + `curl`, installs `requirements.txt` first for layer caching, copies app/data/scripts/eval/frontend, runs `python -m scripts.load` then `exec uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- **`docker-compose.yml`:** Runs `neo4j:5` (ports `7474`/`7687`, `cypher-shell` healthcheck, named volumes `neo4j_data`/`neo4j_logs`) and `api` (port `8000`, `depends_on: neo4j: condition: service_healthy`, `./data:/app/data` bind mount to persist `embeddings.json`, `/health` healthcheck).
- **`eval/questions.yaml` & `eval/run_eval.py`:** 16 evaluation queries (3 vague, 5 specific incl. Java, 3 semester-limited, 3 prereq-trap, 1 German, 1 out-of-catalogue) comparing Vector-only vs. Vector+Graph `hit@5` plus longest-match-first faithfulness checking.
- **`tests/test_pipeline.py`:** 12 automated tests covering real JSON integrity (including `languages_taught`/`languages_used`), real PDF extraction, prerequisite normalization, mocked loader batching/caching/idempotency, exact language/Java hybrid ranking, GraphRAG prereq-trap promotion, LangChain prompt formatting, FastAPI endpoints (`200`/`404`/`422`/`503` + zero secret leakage), and eval checks.

---

## 3. Interviewer Grilling Bank (28 Questions)

### A. GraphRAG & Hybrid Retrieval

#### Q1. Why use Neo4j GraphRAG instead of a dedicated vector database like Pinecone, FAISS, or pgvector?
- **Strong Answer:** Pure vector search only ranks isolated document chunks by semantic similarity. For academic advising, course suitability depends on **structural constraints**: prerequisite DAGs (`REQUIRES*1..3`), semester timing (`recommended_semester`), term availability (`OFFERED_IN`), and departmental grouping (`BELONGS_TO`, `OFFERED_BY`). Putting both the HNSW vector index and the knowledge graph inside Neo4j lets us resolve semantic entry points *and* traverse multi-hop prerequisites in the same database without dual-write synchronization or separate infra.
- **Concept Behind It:** *Hybrid Retrieval (Semantic + Structural).* Embeddings capture topical similarity ("what a course is about"), while explicit graph edges capture relational rules ("what you must take before it" and "what it belongs to") without forcing the LLM to guess structure from unstructured text.

#### Q2. Why `text-embedding-3-small` with 1536 dimensions and cosine similarity?
- **Strong Answer:** `text-embedding-3-small` gives strong semantic recall at very low cost (~$0.02 per million tokens — indexing all 53 courses costs fractions of a cent) and outputs 1536-dim vectors directly compatible with Neo4j 5's HNSW vector index. We use **cosine similarity** instead of Euclidean distance because cosine measures angular alignment (semantic topic overlap) independent of description length, ensuring concise German translations and longer English syllabi score fairly.
- **Concept Behind It:** *Vector Normalization & Distance Metrics.* Cosine similarity $\frac{A \cdot B}{\|A\|\|B\|}$ removes magnitude bias when text lengths vary across documents.

#### Q3. Why retrieve top 12 candidates from the vector index and then re-rank down to top 5?
- **Strong Answer:** Over-fetching (`k=12`) creates a **recall buffer**. A pure `top 5` vector query might be dominated by advanced Semester 5–6 courses whose descriptions match the keywords best, pushing out a foundational Semester 2–3 course or a course offered in the student's current term. Over-fetching lets our graph re-ranker factor in term alignment, semester readiness, and prerequisite promotion before trimming to the 5 best options for the LLM context window.
- **Concept Behind It:** *Two-Stage Retrieval (Recall vs. Precision).* Stage 1 maximizes semantic recall cheaply via ANN search; Stage 2 applies domain constraints and graph signals to optimize precision at small $k$ (`top 5`).

#### Q4. Why use soft term/semester re-ranking (`+0.04` / `-0.06`, keeping `t IS NULL` neutral) instead of a hard `WHERE t.name = $term` filter in Cypher?
- **Strong Answer:** In UdS's Modulhandbuch, **36 out of 53 modules** (all *Stammvorlesungen* and *Vertiefungsvorlesungen*) have `Turnus: "at least every two years"` or `"occasional"`, so their `term` is `null` and they have no `OFFERED_IN` edge. A naive hard filter `WHERE t.name = $term` would wipe out 68% of the CS curriculum! Soft scoring keeps irregular courses neutral (`0.0`), boosts exact term matches (`+0.04`), and gently penalizes wrong-term courses (`-0.06`) without hiding essential prerequisites.
- **Concept Behind It:** *Data-Schema Fidelity & Hard vs. Soft Filtering.* Hard filters fail catastrophically on sparse or null attributes; soft boosting preserves recall while breaking ties in favor of schedule fit.

#### Q5. How does your prerequisite-trap expansion work, and what could go wrong with it?
- **Strong Answer:** When a student queries an advanced course early (e.g., *Automated Debugging* in Semester 2), `retrieve_graph()` checks the top 3 vector hits (if top score `>= 0.35`). If a hit has `recommended_semester > semester + 1` or has `required` prerequisites with `target_sem <= semester + 2`, it promotes up to 2 prerequisite courses (`via_graph=True`) with score `parent_adj * 0.96 + (0.03 if term_fit else 0.0)`. The trade-off is potential **topic drift** if the student didn't actually want the foundational course, which we control by gating on `raw_top_score >= 0.35`, capping promotions at 2, and annotating them `[Surfaced via prerequisite graph]` so the LLM explains *why* they appear.
- **Concept Behind It:** *Controlled Graph Expansion & Precision-Recall Guardrails.* Unbounded graph expansion floods context with noisy neighbors; capped, score-gated expansion fixes multi-hop blind spots safely.

---

### B. Neo4j, Graph Modeling & Cypher

#### Q6. Why model `Area`, `Chair`, and `Term` as separate nodes (`BELONGS_TO`, `OFFERED_BY`, `OFFERED_IN`) instead of flat string properties on `Course`?
- **Strong Answer:** Making them first-class nodes eliminates string duplication, enables $O(1)$ neighborhood traversals (e.g., "all courses offered by Prof. Weickert's chair" or "all `Systems` courses in `summer`"), enforces canonical vocabulary via uniqueness constraints, and powers the visual subgraph returned to the user (`vis-network` and Neo4j Browser). If we ever expand to multiple chairs per course or multi-degree queries, the graph structure scales naturally without schema migrations.
- **Concept Behind It:** *Graph Normalization vs. Denormalized Properties.* Entities you want to group by, traverse across, or visualize as shared hubs belong as nodes; scalar leaf values (`cp`, `semester`, `description`) belong as properties.

#### Q7. What do `CREATE CONSTRAINT ... IS UNIQUE` statements actually do under the hood in Neo4j?
- **Strong Answer:** Beyond rejecting duplicate names, each uniqueness constraint in Neo4j automatically creates and backs an **exact lookup index** on that label+property (`Course.name`, `Area.name`, `Chair.name`, `Term.name`). Every `MERGE (c:Course {name: row.name})` and `MATCH (p:Course {name: row.target})` in `scripts/load.py` therefore runs in $O(\log N)$ index lookup time rather than scanning all nodes (`NodeByLabelScan`).
- **Concept Behind It:** *Index-Backed `MERGE` Performance.* Without uniqueness constraints, `MERGE` degrades into full label scans on every batch row; constraints guarantee both data integrity and fast upserts.

#### Q8. Why did `scripts/load.py` load nodes and `REQUIRES` edges in two separate passes?
- **Strong Answer:** Because courses are ordered by handbook section, not topologically sorted — e.g., `Automated Debugging` (module 45) requires `Software Engineering Lab` (module 13), while `Mathematik für Informatiker 2` could appear in any order relative to a future course or mutual references. If you `MERGE` `(c)-[:REQUIRES]->(p)` in pass 1 before all `Course` nodes exist, either `MATCH (p)` finds nothing (silent drop) or `MERGE (p)` creates an empty stub node lacking `cp` and `description`. Pass 1 materializes all 53 `Course` nodes; Pass 2 safely `MATCH`es both endpoints and `MERGE`s the 76 `REQUIRES` edges.
- **Concept Behind It:** *Two-Pass Graph Loading & Referential Integrity.* Separates node creation from edge linking so load order never produces orphan stubs or dropped edges.

#### Q9. Explain the `OPTIONAL MATCH` + `collect({name: p.name, type: r.type})` bug in Cypher and how you prevented it.
- **Strong Answer:** In Cypher, when a course has zero prerequisites, `OPTIONAL MATCH (c)-[r:REQUIRES]->(p:Course)` binds `p` and `r` to `null`. Calling `collect({name: p.name, type: r.type})` does **not** return `[]` — it constructs a map containing `null` values and collects `[ {name: null, type: null} ]`! That crashes Pydantic validation (`name: str` cannot be `None`). In `VECTOR_CANDIDATES_CYPHER` and `COURSE_DETAIL_CYPHER`, we wrap it with:
  ```cypher
  [x IN collect(DISTINCT CASE WHEN p IS NOT NULL THEN {name: p.name, type: r.type} END) WHERE x IS NOT NULL]
  ```
  so courses without prerequisites cleanly return `[]`.
- **Concept Behind It:** *Cypher Null Semantics in Map Projections & Aggregations.* `collect(null)` ignores `null`, whereas `collect({k: null})` collects a non-null map object with `null` fields.

#### Q10. Why cap prerequisite traversal at `[:REQUIRES*1..3]` instead of unbounded `[:REQUIRES*]`? And how does Neo4j's vector index search work?
- **Strong Answer:** Unbounded variable-length traversals (`*`) have exponential worst-case complexity if a graph contains cycles or dense diamonds — bounding to `*1..3` covers the entire practical B.Sc. prerequisite depth safely in milliseconds, and `WITH DISTINCT startNode(rel), endNode(rel)` deduplicates shared paths. Under the hood, Neo4j 5's vector index uses **HNSW (Hierarchical Navigable Small World)** graphs (via Apache Lucene), giving sub-linear approximate nearest-neighbor search in milliseconds without scanning every embedding vector.
- **Concept Behind It:** *Bounded Graph Traversals & HNSW Indexing.* Bounds protect latency against cyclic/dense subgraphs; HNSW trades exact brute-force $O(N \cdot d)$ dot products for navigable multi-layer graph jumps.

---

### C. Data Pipeline, PDF Parsing & Entity Resolution

#### Q11. What real-world bugs did you hit parsing `modulhandbuch.pdf`, and how did you solve them?
- **Strong Answer:** Three nasty LaTeX/PDF encoding bugs:
  1. **ToUnicode CMap Private Use Area bug:** Capital letters and bold `f` glyphs mapped to `U+E001`–`U+E034` (e.g., `\ue006AKULTÄT` instead of `FAKULTÄT`, `\ue001lgorithms` instead of `Algorithms`). We built an explicit `PUA_MAP` verified against surrounding text.
  2. **Broken `ft` ligatures:** The font mapped `ft` to plain `f`, producing `Sofware`, `afer`, `ofen`, `wissenschaflich`. Targeted word/stem regexes in `FT_REPLACEMENTS` fix these without touching legitimate words like `of`.
  3. **Justified text space loss vs. column scrambling:** PyMuPDF's default `get_text("text")` dropped spaces on tightly justified lines, while `sort=True` scrambled two-column metadata tables. Reading character bounding boxes from `get_text("rawdict")` and inserting spaces whenever `x0 - prev_x1 > 0.12 * font_size` yielded 0 dropped spaces across all 96 pages.
- **Concept Behind It:** *Garbage-In, Garbage-Out in RAG Ingestion.* Embedding `Sofware` or `\ue001rtificial` silently destroys retrieval quality; inspecting raw extracted text before building RAG saved the entire pipeline.

#### Q12. Why commit `data/courses.json` to Git instead of parsing `modulhandbuch.pdf` on container startup?
- **Strong Answer:** PDF extraction and LLM structured parsing are **slow, non-deterministic (in LLM mode), and require upfront human spot-checking**. Once `modulhandbuch.pdf` (dated 1. Oktober 2026) is extracted, translated, and verified (`0` unmatched prerequisites), committing `data/courses.json` makes `docker compose up` fast, reproducible, and free of PDF parsing variance — while `scripts/extract.py` remains in the repo to re-run cleanly whenever a new semester handbook is published.
- **Concept Behind It:** *Decoupling Offline ETL from Online Serving.* Ingestion/curation belongs in a reproducible offline step with versioned artifacts; runtime startup should only load validated data.

#### Q13. Why translate German module descriptions to English at load time instead of relying on multilingual embeddings?
- **Strong Answer:** Out of 53 modules, 13 had German descriptions and 40 were in English. Translating the 13 German modules into English gives **one unified embedding space** (`text-embedding-3-small` is optimized primarily on English, though multilingual) and prevents mixed-language snippets in a single response. Meanwhile, `courses.json` keeps `description_original` intact for auditability, and the prompt still lets a student ask in German and get a German reply.
- **Concept Behind It:** *Cross-Lingual Indexing Normalization.* Normalizing documents into one canonical index language improves vector recall consistency across bilingual corpora.

#### Q14. How did you normalize prerequisites (and handle dirty source data like `Machine Learning`)?
- **Strong Answer:** UdS's handbook mixes German, English, Roman numerals, and informal names (*"Concurrent Programming"* for `Nebenläufige Programmierung`, *"Mathematics for Computer Scientists 2"* for `Mathematik für Informatiker 2`, *"TC I"* for `Digital Transmission & Signal Processing`). `normalize_prerequisites()` resolves them via exact match -> alias map -> fuzzy `SequenceMatcher (>= 0.82)` -> optional embedding similarity (`>= 0.85`), and writes any unresolved strings to `data/unmatched.txt` so nothing fails silently. Plus, on page 69 (`Machine Learning`), the PDF authors accidentally copy-pasted the course summary into `Zulassungsvoraussetzungen` — catching that during spot-checking let us explicitly clean it to `[]`.
- **Concept Behind It:** *Entity Resolution & Human-in-the-Loop Data QA.* A knowledge graph is only reliable if edge endpoints resolve cleanly to canonical node IDs; surfacing `unmatched.txt` enforces zero silent data loss.

---

### D. LLM Engineering, LangChain & Hallucination Control

#### Q15. Why use LangChain only for the `ChatOpenAI` call instead of `GraphCypherQAChain` (Text-to-Cypher)?
- **Strong Answer:** Generating Cypher dynamically from user queries via an LLM is brittle: LLMs frequently invent property names, forget `OPTIONAL MATCH` null handling, struggle with German-to-English title aliases, and risk read/write injection or runaway traversals. Our retrieval queries (`VECTOR_CANDIDATES_CYPHER` and `PREREQ_CHAIN_CYPHER`) are **deterministic, parameterized, bounded (`*1..3`), and unit-tested**, while LangChain (`ChatPromptTemplate` + `ChatOpenAI`) handles prompt templating, retries, timeouts, and OpenAI-compatible routing cleanly.
- **Concept Behind It:** *Deterministic Query Planning vs. Text-to-Cypher.* Use parameterized Cypher templates when query shapes are well-defined; reserve LLM Cypher generation only for open-ended BI analytics where schemas have dozens of arbitrary ad-hoc joins.

#### Q16. How do you prevent hallucinations at the prompt level, and how do you verify it automatically?
- **Strong Answer:** Three layers:
  1. **Grounded context injection:** Only the top-5 retrieved `CourseCard` records (with exact CP, term, prereqs, and `1..3`-hop chains) are passed in `COURSE CONTEXT`.
  2. **Strict system rules (`app/llm.py`):** Instructs the model to recommend *only* courses in `COURSE CONTEXT`, never invent titles, explicitly report *"not in the catalogue"* when nothing fits, and always append the LSF disclaimer.
  3. **Automated faithfulness check (`eval/run_eval.py`):** Scans every answer longest-name-first against the canonical Neo4j `Course` set, flags any course mentioned outside retrieved context, flags suspicious ungrounded bolded course-like titles, and checks that out-of-catalogue questions refuse cleanly.
- **Concept Behind It:** *Defense-in-Depth Grounding (Context Constraining + Prompt Rules + Post-Generation Verification).* Prompting reduces hallucination probability; programmatic verification catches regressions objectively.

#### Q17. Why `temperature=0.1` in `CourseAdvisorLLM`, vs. `temperature=0` in `scripts/extract.py`?
- **Strong Answer:** In `extract.py` (structured JSON parsing and DE->EN translation), determinism and exact fidelity matter most, so `temperature=0` eliminates creative drift. In `app/llm.py`, `temperature=0.1` keeps wording natural and readable across English and German phrasing while remaining tightly concentrated on high-probability tokens so facts, CP counts, and prerequisite names stay faithful.
- **Concept Behind It:** *Temperature Tuning by Task Type.* Use `0.0` for structured extraction/classification/translation; use `0.0–0.2` for factual RAG synthesis; reserve `0.7+` for creative writing.

#### Q18. What happens if someone asks about an unrelated subject like organic chemistry?
- **Strong Answer:** Dense cosine search *always* returns the closest $k$ vectors even when nothing matches! To stop the LLM from rationalizing a weak match, `CourseAdvisorLLM` checks `max_score = max(c.score)`. When `max_score < 0.28`, `relevance_note` injects an explicit `LOW RELEVANCE` warning into the prompt, reinforcing rule #3 to state clearly that the topic is not in the UdS B.Sc. Informatik catalogue.
- **Concept Behind It:** *Thresholding Dense Retrieval (Handling the "Forced Nearest-Neighbor" Problem).* Vector indexes have no built-in "no match" concept; explicit similarity thresholds prevent false-positive RAG answers.

#### Q19. How does BYOK / Ollama compatibility work, and what breaks if a user switches `EMBED_MODEL`?
- **Strong Answer:** Both `openai.OpenAI` (`app/retrieval.py`, `scripts/load.py`) and `langchain_openai.ChatOpenAI` (`app/llm.py`) read `OPENAI_BASE_URL` and `OPENAI_API_KEY` from `Settings`. Pointing `OPENAI_BASE_URL` to `http://host.docker.internal:11434/v1` routes calls to Ollama with zero code changes. **Catch:** Neo4j's `course_embedding` vector index is hardcoded to **1536 dimensions** (`text-embedding-3-small`). Switching to a 768- or 1024-dim model like `nomic-embed-text` requires dropping/recreating the Neo4j vector index with matching dimensions and deleting/recomputing `data/embeddings.json` (never mixing vectors from two embedding models in one index!).
- **Concept Behind It:** *Embedding Space Incompatibility.* Vectors from different models live in completely different coordinate spaces and dimensions; changing `EMBED_MODEL` always requires full re-indexing.

---

### E. FastAPI, Backend Engineering & Security

#### Q20. Explain how you manage Neo4j `Driver` vs. `Session` lifecycles in FastAPI.
- **Strong Answer:** In `app/main.py`, the FastAPI `lifespan` context manager creates one `GraphRetriever` per app instance and closes `retriever.close()` on shutdown. Inside `GraphRetriever`, one `neo4j.GraphDatabase.driver` is shared across requests (it manages an internal thread-safe connection pool), while each query opens and closes a lightweight `with self.driver.session() as session:` block. Creating a new `Driver` per request would exhaust sockets and destroy TCP/Bolt handshake latency.
- **Concept Behind It:** *Connection Pooling & Resource Lifecycle Management.* `Driver` = heavy, app-scoped, pooled; `Session` = cheap, request-scoped unit of work.

#### Q21. Why return `422`, `404`, and `503` instead of generic `400` or `500` errors?
- **Strong Answer:** FastAPI + Pydantic automatically return **`422 Unprocessable Entity`** on schema violations (e.g., `semester=7` or `question="a"`). `GET /course/{name}` returns **`404 Not Found`** when a course doesn't exist in Neo4j. And when an *external dependency* fails (Neo4j unreachable, OpenAI down/unconfigured, or embeddings not yet populated), `UpstreamServiceError` maps cleanly to **`503 Service Unavailable`** rather than `500 Internal Server Error`, signaling a temporary infrastructure/config failure rather than a backend code crash.
- **Concept Behind It:** *Semantic HTTP Status Codes.* Distinguishing client payload errors (`422`), missing resources (`404`), and upstream outages (`503`) makes monitoring, healthchecks, and frontend UX clear.

#### Q22. How do you ensure `OPENAI_API_KEY` is never leaked in responses, logs, or Git?
- **Strong Answer:** Four safeguards:
  1. `.env` is ignored in `.gitignore` (`.env.example` contains only empty placeholder `OPENAI_API_KEY=`).
  2. `Settings.openai_api_key` uses Pydantic's **`SecretStr`**, which masks the value as `**********` in `repr()` and logs.
  3. `_sanitize_detail(exc, secret)` explicitly scrubs the secret string out of any SDK exception message before turning it into `UpstreamServiceError` (`HTTP 503`).
  4. Verified via `test_fastapi_endpoints_and_no_secret_leak` in `tests/test_pipeline.py` that `/health` and `503` error payloads never contain the key.
- **Concept Behind It:** *Defense Against Accidental Secret Exposure.* Even well-meaning error forwarding (`str(exc)`) can leak bearer tokens or headers; wrapping secrets in `SecretStr` + scrubbing exceptions closes that vector.

#### Q23. How did you protect the frontend from XSS, and how would you scale this backend to 1,000 concurrent users?
- **Strong Answer:**
  - **XSS:** In `frontend/index.html`, `renderMarkdown()` calls `escapeHtml()` on the LLM response *before* turning `**...**` into `<strong>` tags, and `renderCourses()` uses `escapeHtml()` on every course field instead of raw `innerHTML` interpolation.
  - **Scaling:** Currently `ask()` is synchronous (`def ask` runs in FastAPI's AnyIO threadpool so it doesn't block the event loop). To scale to high concurrency, I would switch to `AsyncGraphDatabase` + `ainvoke`/`AsyncOpenAI`, add an LRU/Redis cache on `(normalized_question, semester, term)` to eliminate duplicate OpenAI calls, enforce per-IP rate limiting, and stream tokens over SSE (`StreamingResponse`) to cut perceived TTFT (time-to-first-token).
- **Concept Behind It:** *Sanitization Before Formatting & Async I/O Scaling.* FastAPI runs sync `def` routes in worker threads and `async def` routes directly on the event loop; caching + async drivers remove I/O bottlenecks.

---

### F. Docker & DevOps

#### Q24. Why does `docker-compose.yml` use a `cypher-shell` healthcheck and `condition: service_healthy` instead of plain `depends_on: [neo4j]`?
- **Strong Answer:** Plain `depends_on` only waits until the Neo4j *container starts*, not until the JVM boots and Bolt (`7687`) accepts queries — which takes ~15–25 seconds. Without `condition: service_healthy`, `api` starts immediately, fails `scripts.load`, or crashes in a restart loop. Our `cypher-shell ... 'RETURN 1'` healthcheck ensures Neo4j is genuinely serving Cypher before `api` starts (and `wait_for_neo4j()` adds a second layer of resilience).
- **Concept Behind It:** *Container Readiness vs. Process Startup.* Networked databases need functional readiness probes, not just PID startup ordering.

#### Q25. Explain two Docker best practices in your `Dockerfile` and `entrypoint.sh`: layer ordering and `exec`.
- **Strong Answer:**
  1. **Layer caching (`Dockerfile`):** We `COPY requirements.txt` and `RUN pip install` *before* copying `app/`, `scripts/`, and `frontend/`. Editing Python code only invalidates the final layers and rebuilds in ~1 second instead of reinstalling PyMuPDF and LangChain every time.
  2. **Signal handling (`entrypoint.sh`):** Launching `exec uvicorn ...` replaces the `sh` shell process as **PID 1**, so `docker compose down` sends `SIGTERM` directly to Uvicorn for graceful shutdown (triggering FastAPI's `lifespan` cleanup and closing Neo4j driver connections) rather than killing `sh` and waiting for a 10s `SIGKILL` timeout.
- **Concept Behind It:** *Docker Build Cache Optimization & UNIX PID 1 Signal Propagation.*

#### Q26. Why bind-mount `./data:/app/data` and allow `scripts/load.py` to succeed when `OPENAI_API_KEY` is empty?
- **Strong Answer:** Bind-mounting `./data:/app/data` ensures that when `load.py` computes the 53 embeddings on first start, `data/embeddings.json` persists directly on the host rather than disappearing if the container is recreated. Allowing `load.py` to log a warning and still `MERGE` the 53 nodes/edges when no API key is set means Neo4j Browser (`localhost:7474`) and `GET /courses` work immediately out of the box, while `/ask` returns a clear `503` guiding the user to set their key rather than crash-looping Docker.
- **Concept Behind It:** *Graceful Degradation & Persistent Caching.*

---

### G. Evaluation, Limitations & V2 Roadmap

#### Q27. How does `eval/run_eval.py` measure retrieval and grounding quality, and what subtle bug did you catch while testing it?
- **Strong Answer:** `eval/questions.yaml` defines 15 queries across 6 categories (vague, specific, semester-limited, prereq-trap, German, out-of-catalogue). `eval/run_eval.py` compares `hit@5` between `retrieve_vector_only()` and `retrieve_graph()` and checks answer faithfulness against all 53 canonical `Course` names. While testing, our faithfulness check initially failed on 14/15 answers because naive substring matching flagged `"Machine Learning"` inside `"**Elements of Machine Learning**"` as an unretrieved course! Fixing `_find_mentioned_courses()` to sort course names **longest-first** with word boundaries and mask matched spans fixed that immediately.
- **Concept Behind It:** *Substring Collision in Entity Extraction & Regression Testing.* Also note the honest limitation: deterministic regex checks catch invented/unretrieved course names fast and cheaply, whereas semantic faithfulness (e.g., wrong CP or misstated prerequisite reasoning) would use LLM-as-a-judge / RAGAS in v2.

#### Q28. What are the biggest limitations of v1 today, and what would you build in v2?
- **Strong Answer:** Five concrete, honest v1 limits and their v2 solutions:
  1. **No completed-course history:** v1 infers readiness from `semester` alone; v2 would accept `completed_courses: list[str]` and traverse `REQUIRES` in Cypher to filter out courses whose required prereqs aren't done yet (`NOT EXISTS { MATCH (c)-[:REQUIRES {type:'required'}]->(p) WHERE NOT p.name IN $completed }`).
  2. **Dense vector only (no BM25 keyword search):** Exact acronyms like `"OCaml"`, `"SAT"`, `"RISC-V"`, or `"SQL"` benefit from Neo4j full-text Lucene indexes fused with vector search via **Reciprocal Rank Fusion (RRF)**.
  3. **Live timetable/LSF drift:** Handbook terms are static (1. Oktober 2026); v2 would sync live LSF offerings and room/schedule clashes.
  4. **Scope:** Currently B.Sc. Informatik (53 modules); extending to M.Sc. Informatik, Cybersecurity, and Data Science & AI reuses the exact same `extract.py` + `load.py` pipeline.
  5. **Streaming UX:** Adding SSE streaming from LangChain `astream()` for lower perceived latency.
- **Concept Behind It:** *Pragmatic Scoping & Architectural Extensibility.* Recognizing exact trade-offs shows senior engineering judgment.

---

## 4. Last-Minute Cheat Sheet

### Key Project Numbers

| Fact | Value |
| --- | --- |
| Source Handbook | UdS *Modulhandbuch Informatik B.Sc.* (1. Oktober 2026, 96 pages) |
| Modules Loaded | **53** (`40` EN + `13` DE, all stored in English in Neo4j) |
| Areas / Chairs / Terms | **7** Areas · **28** Chairs · **3** Terms (`winter: 7`, `summer: 6`, `both: 4`, `irregular/null: 36`) |
| Prerequisite Edges (`REQUIRES`) | **76** total (`17` `required`, `59` `recommended`) · **0** unmatched (`data/unmatched.txt`) |
| Embedding Model & Dim | `text-embedding-3-small` · **1536** dims · cosine similarity · batch size **50** (`data/embeddings.json`) |
| Hybrid Retrieval Params | Vector top **12** -> `REQUIRES*1..3` -> top **5** · max 2 promoted prereqs · low-relevance warning `< 0.28` |
| Chat LLM & Temp | LangChain `ChatOpenAI` (`gpt-4o-mini`) · `temperature=0.1` (`0` for extraction/translation) |
| Evaluation & Tests | **15** eval queries (`eval/questions.yaml`) · **11** passing unit/API tests (`tests/test_pipeline.py`) |

### Copy-Paste Neo4j Browser Queries (`http://localhost:7474`)

1. **Graph overview (courses, prereqs, areas):**
   ```cypher
   MATCH p = (c:Course)-[r:REQUIRES|BELONGS_TO]->(target)
   RETURN p
   LIMIT 80;
   ```
2. **Multi-hop prerequisite study paths (e.g., *Trusted AI Planning* or *Automated Debugging*):**
   ```cypher
   MATCH p = (c:Course)-[:REQUIRES*1..4]->(prereq:Course)
   WHERE c.name IN ['Trusted AI Planning', 'Automated Debugging', 'Database Systems']
   RETURN p;
   ```
3. **Most-depended-on foundational courses (in-degree ranking):**
   ```cypher
   MATCH (dependent:Course)-[:REQUIRES]->(foundation:Course)
   RETURN foundation.name AS course, count(dependent) AS unlocks_courses
   ORDER BY unlocks_courses DESC
   LIMIT 10;
   ```
