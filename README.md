# NeuroSearch

[![Verify](https://github.com/Krishnasali/NeuroSearch/actions/workflows/verify.yml/badge.svg)](https://github.com/Krishnasali/NeuroSearch/actions/workflows/verify.yml) · Python 3.12 · FastAPI · React · TypeScript

Compare word overlap and latent similarity on the same query.

![NeuroSearch desktop dashboard](docs/desktop.png)

[Mobile screenshot](docs/mobile.png) · [Sample metrics](preview.svg)

## Try the workflow

Search for courier delivery stops, compare lexical and latent rankings and inspect how reciprocal rank fusion changes the order. Try **python benchmark.py** to measure Recall@3 and mean reciprocal rank on four labeled queries. These hand-built cases check regressions only.

Load a UTF-8 CSV with title and text columns and 3–2,500 documents. Body text is clipped to 2,000 characters per document. The default pipeline builds a fresh per-request index from the supplied corpus. Latent semantic analysis uses truncated SVD. Each positive rank contributes 1 / (60 + rank) to fusion.

The optional dense mode requires **python -m pip install -r dense.txt**. It downloads all-MiniLM-L6-v2 on first use and performs exact inner product search on normalized vectors with FAISS. Large corpora would benefit from persistent indices and batch embedding.

## How it works

```mermaid
flowchart LR
  A["Build TF-IDF index"] --> B["Project vectors"] --> C["Fuse ranked results"]
```

[Analysis engine](engine.py) · [HTTP API](app.py) · [Dashboard](web/src/main.tsx) · [Domain tests](test_engine.py)

## Start with Docker

Run from the project root. Open [the dashboard](http://127.0.0.1:8000) and use the sample input first.

```sh
docker build -t neurosearch .
docker run --rm -p 127.0.0.1:8000:8000 neurosearch
```

The single container uses SQLite for recent activity. For persistent PostgreSQL history, set a local, URL-safe `DB_PASSWORD` in your environment or an untracked `.env` file and run `docker compose up --build`. Remember to stop the standalone container first. The activity table stores mode and timestamp only.

## Native development

 Use Python 3.12 and Node.js 22. Create and activate a virtual environment before installing dependencies.

```sh
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux and macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix web install
npm --prefix web run build
python -m uvicorn app:app --reload
```

Open [interactive API docs](http://127.0.0.1:8000/docs). Try `GET /api/demo`, then submit a multipart request to `POST /api/analyze`. The fields are `mode`, `query` and optional `files`. The allowed modes are **Rank fusion**, **Lexical**, **Latent semantic**, **Transformer + FAISS**. The upload limit is 16 MiB total. Reset restores the sample. Download JSON for analysis or print the report to PDF.

## Verification

Run `python -m unittest -v` from the repository root. GitHub Actions checks the Python suite, compiles the frontend, submits the sample in Chrome at desktop and mobile sizes and tests the JSON export. Download **dashboard-previews** from a successful [workflow run](https://github.com/Krishnasali/NeuroSearch/actions) for browser screenshots. The screenshots show the synthetic example in Chrome.

This is a single-user portfolio project. Run it locally with trusted inputs. It has no user authentication or multi-tenant isolation. The demo is for learning and evaluation.

Maintained by [Krishna Sali](https://github.com/Krishnasali) · Developed with AI assistance.
