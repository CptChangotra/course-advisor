# UdS Course Advisor

**Don't wanna read the 96-page German module handbook?  
Well, I turned it into a fun interactive graph + advisor!**

![UdS Course Advisor Landing Page](frontend/landing.png)

A grounded **GraphRAG** course advisor for **UdS B.Sc. Informatik** — built with **Neo4j 5** (native vector index + multi-hop Cypher), **OpenAI embeddings** (`text-embedding-3-small`), **LangChain** (`ChatOpenAI`), **FastAPI**, **Docker Compose**, and an interactive **vis-network** subgraph explorer.

Ask what you want to learn in English or German, see matching courses with exact programming-language tags, and explore 1–3 hop prerequisite chains interactively.

> **Unofficial Portfolio Project.** This application is not affiliated with or endorsed by Saarland University (*Universität des Saarlandes*). Course rules, prerequisites, and term offerings change across semesters — always verify against **LSF** and the official **Modulhandbuch** before enrolling.

<table>
  <tr>
    <th width="50%">Grounded Recommendation</th>
    <th width="50%">Matched Courses</th>
  </tr>
  <tr>
    <td width="50%"><img src="frontend/question.png" alt="Grounded Recommendation" width="100%" /></td>
    <td width="50%"><img src="frontend/list.png" alt="Matched Courses" width="100%" /></td>
  </tr>
</table>

![Interactive Knowledge Subgraph](frontend/graph.png)
*Interactive Knowledge Subgraph — maximize, zoom, pan, and trace 1–3 hop prerequisites.*

---

## Setup

Requires **Docker**, **Docker Compose**, and an **OpenAI API key** (or Python 3.12+ for local tests).

### 1. Clone the repository

```bash
git clone https://github.com/CptChangotra/course-advisor.git
cd course-advisor
```

### 2. Configure `.env`

> **Requires an OpenAI API key.** You'll need your own `OPENAI_API_KEY` in `.env` to generate embeddings and chat responses (or point `OPENAI_BASE_URL` at an OpenAI-compatible local server like Ollama).

Copy `.env.example` to `.env` and set your OpenAI key:

```bash
cp .env.example .env
```

```dotenv
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
CHAT_MODEL=gpt-4o-mini
EMBED_MODEL=text-embedding-3-small
NEO4J_URI=bolt://neo4j:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=changeme123
```

> **Local LLM alternative:** Point `OPENAI_BASE_URL` at an OpenAI-compatible server (e.g. Ollama `http://host.docker.internal:11434/v1`) and adjust `CHAT_MODEL` / `EMBED_MODEL`. Note that Neo4j's `course_embedding` index is configured for 1536 dimensions (`text-embedding-3-small`).

### 3. Build & Launch

```bash
docker compose up --build
```

On first start, the `api` container waits for Neo4j to become healthy, creates uniqueness constraints and the vector index, caches all 53 course embeddings into `./data/embeddings.json`, loads the full graph, and starts FastAPI on port `8000`:

- **Web UI**: `http://localhost:8000`
- **Swagger / OpenAPI Docs**: `http://localhost:8000/docs`
- **Neo4j Browser**: `http://localhost:7474` (user `neo4j`, password `changeme123`)

---

## Architecture & Engineering

```mermaid
flowchart LR
    PDF["modulhandbuch.pdf<br/>(53 B.Sc. Informatik Modules)"] -->|"scripts/extract.py<br/>PyMuPDF rawdict + PUA/ft fix"| JSON["data/courses.json<br/>(English + Normalized Prereqs)"]
    JSON -->|"scripts/load.py<br/>Batch <=50 + data/embeddings.json"| NEO["Neo4j 5<br/>Vector Index + Knowledge Graph"]
    UI["frontend/index.html<br/>Plain HTML/JS + vis-network"] -->|"POST /ask"| API["FastAPI Backend<br/>app/main.py"]
    API -->|"1. Embed query"| OAI["OpenAI Embeddings API"]
    API -->|"2. Vector top-15 +<br/>language match + 1..3-hop Cypher"| NEO
    API -->|"3. Grounded prompt<br/>(LangChain ChatOpenAI)"| LLM["OpenAI Chat API<br/>(or Ollama via OPENAI_BASE_URL)"]
```

### Neo4j Graph Model

```mermaid
flowchart LR
    C1["(:Course)<br/>name, cp, semester,<br/>description, embedding"] -->|"[:REQUIRES {type: required|recommended}]"| C2["(:Course)"]
    C1 -->|"[:BELONGS_TO]"| A["(:Area)<br/>AI/ML, Systems, Theory,<br/>Security, Software Eng, Math, Other"]
    C1 -->|"[:OFFERED_BY]"| H["(:Chair)"]
    C1 -->|"[:OFFERED_IN]"| T["(:Term)<br/>winter | summer | both"]
```

```cypher
(:Course {name, cp, semester, description, embedding})
(:Area {name})
(:Chair {name})
(:Term {name})            // winter | summer | both

(:Course)-[:REQUIRES {type}]->(:Course)   // type: required | recommended
(:Course)-[:BELONGS_TO]->(:Area)          // AI/ML, Systems, Theory, ...
(:Course)-[:OFFERED_BY]->(:Chair)
(:Course)-[:OFFERED_IN]->(:Term)

CREATE CONSTRAINT course_name IF NOT EXISTS FOR (c:Course) REQUIRE c.name IS UNIQUE;
CREATE CONSTRAINT area_name IF NOT EXISTS FOR (a:Area) REQUIRE a.name IS UNIQUE;
CREATE CONSTRAINT chair_name IF NOT EXISTS FOR (h:Chair) REQUIRE h.name IS UNIQUE;
CREATE CONSTRAINT term_name IF NOT EXISTS FOR (t:Term) REQUIRE t.name IS UNIQUE;
CREATE VECTOR INDEX course_embedding IF NOT EXISTS FOR (c:Course) ON (c.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}};
```


### Key Technical Decisions

- **Two-pass `MERGE` graph loader (`scripts/load.py`)**: Creates `:Course`, `:Area`, `:Chair`, and `:Term` nodes first, then links `[:REQUIRES]`, `[:BELONGS_TO]`, `[:OFFERED_BY]`, and `[:OFFERED_IN]` edges idempotently.
- **English-normalized graph descriptions (`data/courses.json`)**: Translates German modules to English for uniform vector indexing while preserving `description_original` in JSON.
- **Single-file zero-build frontend (`frontend/index.html`)**: Plain HTML/CSS/JS + `vis-network` served directly by FastAPI (`app/main.py`), requiring no Node/npm build step.


## Features

### Interactive Web UI & Knowledge Subgraph
- **Grounded Recommendations & Course Cards**: Displays a grounded Markdown answer alongside ranked course cards showing CP, term offering, match score, taught/used languages, expandable full syllabi, and required vs. recommended prerequisites.
- **Interactive `vis-network` Subgraph Explorer**: Visualizes recommended courses, prerequisites, areas, chairs, and terms with color-coded nodes and solid/dashed prerequisite edges.
- **Maximize, Zoom & Two-Finger Pan**: Click **Maximize** (`Esc` to restore) for a full-viewport graph view, use `+` / `−` or pinch-to-zoom (`Ctrl`/`Cmd` + wheel), and pan vertically or horizontally with two-finger scroll or click-and-drag.
- **One-Click Study Path**: Click **Study Path** on any course card to inspect its 1–3 hop prerequisite and dependent neighborhood (`GET /course/{name}`).

### Hybrid Vector + Language + Graph Retrieval
- **Cosine Vector Search + Language Boost**: Combines Neo4j 5 vector similarity (`course_embedding`, 1536 dims, top-15) with exact programming-language/tool matching (`languages_taught`, `languages_used`).
- **Term & Bilingual Support**: Infers or overrides target term (`winter` / `summer`) and responds in English or German automatically.
- **1–3 Hop Prerequisite Expansion**: Traverses `[:REQUIRES]` relationships in Cypher so prerequisite courses surface alongside direct semantic matches without truncating module syllabi.

### Real-World PDF Extraction & Idempotent Loader
- **PDF CMap & Ligature Repair (`scripts/pdf_clean.py`)**: Repairs Saarland University's `modulhandbuch.pdf` Private Use Area codepoints (`U+E001`–`U+E034`), restores dropped `ft` ligatures (`Sofware` → `Software`), and reconstructs word boundaries from PyMuPDF `rawdict` bounding boxes across all **53 modules** (96 pages, version date **1. Oktober 2026**).
- **Prerequisite Normalization (`scripts/extract.py`)**: Resolves bilingual and Roman-numeral prerequisite references (`Mathematics for Computer Scientists 2` → `Mathematik für Informatiker 2`, `Concurrent Programming` → `Nebenläufige Programmierung`, `Sofwarepraktikum` → `Software Engineering Lab (Softwarepraktikum)`) with **0 unmatched prerequisites** in `data/unmatched.txt`.
- **Zero-Cost Restart Caching (`scripts/load.py`)**: Computes embeddings in batches of up to 50 texts, persists them in `./data/embeddings.json` (bind-mounted in Docker), and runs a two-pass `MERGE` load so restarts cost **$0** for indexing.

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Single-page HTML/JS UI (*Help! What course to take?!*) |
| `GET` | `/health` | Neo4j connectivity, loaded courses & embeddings count, key status |
| `POST` | `/ask` | Body `{question, language?, term?, semester?}` → grounded answer, ranked courses, subgraph |
| `GET` | `/course/{name}` | Course metadata, direct prereqs, dependent courses, and 1–3 hop study path |
| `GET` | `/courses` | Sorted list of all 53 loaded B.Sc. Informatik modules |

```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "I want to learn systems programming or Rust in winter"}'
```

---

## Project Structure

```text
.
├── app/         # FastAPI backend, Neo4j retrieval, LangChain grounding
├── scripts/     # PDF extraction, PUA/ligature repair, idempotent Neo4j loader
├── frontend/    # Zero-build single-page UI + vis-network subgraph explorer
├── eval/        # 16-question GraphRAG benchmark (questions.yaml, run_eval.py)
├── tests/       # Pipeline, extraction, retrieval, and API tests
└── data/        # Extracted courses.json and cached embeddings.json
```

---

## Build, Test & Evaluation

Run the local test suite (data integrity, PDF cleaning, normalization, loader idempotency, retrieval, LangChain grounding, FastAPI endpoints):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v tests/test_pipeline.py
```

Run the live 16-question GraphRAG evaluation benchmark (`hit@5` + faithfulness check) once the Docker stack is running with an API key:

```bash
docker compose exec api python -m eval.run_eval --output eval/results.md
```

| Metric | Vector-only | Vector + Graph |
| --- | ---: | ---: |
| Overall `hit@5` (15 in-catalogue queries) | 100.0% | 100.0% |
| Faithfulness (16 queries incl. out-of-catalogue) | — | 100.0% |

While vector search alone already hits the target courses in the top 5, graph traversal adds 1–3 hop `required`/`recommended` prerequisite chains, `Study Path` context, and structured metadata (`Area`, `Chair`, `Term`) that pure semantic similarity misses.

### Neo4j Browser Showcase Query

Paste this Cypher query into Neo4j Browser (`http://localhost:7474`) to visualize the prerequisite and area graph:

```cypher
MATCH p = (c:Course)-[r:REQUIRES|BELONGS_TO]->(target)
RETURN p
LIMIT 80;
```

---

## Contributions

This project is open source — feel free to fork the repository, open an issue, or submit a pull request against `main`.

---

## License

MIT — see [LICENSE](LICENSE).
