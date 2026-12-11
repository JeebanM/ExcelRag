# ExcelRAG — AI-Powered Excel Intelligence & Deterministic Financial RAG

<p align="center">
  <strong>Turn hundreds of daily Excel workbooks into fast, verifiable answers — with zero LLM arithmetic, Google Drive as the source of truth, and real-time Gemini token &amp; budget protection.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/PostgreSQL-17-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="PostgreSQL 17" />
  <img src="https://img.shields.io/badge/React-18.3-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React 18" />
  <img src="https://img.shields.io/badge/Google_Gemini-Interactions_API-4285F4?style=flat-square&logo=google&logoColor=white" alt="Google Gemini" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/Pytest-80_Passed-10B981?style=flat-square" alt="80 Tests Passing" />
</p>

---

## Overview

**ExcelRAG** is a full-stack financial analytics and Retrieval-Augmented Generation (RAG) platform built for daily Excel profit workbooks (`profit_YYYY-MM-DD.xlsx`, `.xlsm`, `.xls`). Instead of stuffing entire spreadsheets into LLM prompts or trusting an LLM to add numbers, ExcelRAG:

1. **Uses Google Drive as the primary source of truth** (with OAuth 2.0, incremental Changes API sync, checksum verification, and safe local-to-Drive migration).
2. **Validates & indexes workbooks in PostgreSQL 17** across structured records (`daily_profits`), source registry (`drive_files`), and chunk embeddings (`document_chunks`).
3. **Routes every query intelligently**: deterministic date/aggregation queries execute in SQL + Python `Decimal` (**0 LLM math calls**), while semantic/explanatory questions use SQL-pre-filtered hybrid RAG + calibrated reranking + Google Gemini.
4. **Tracks real Gemini token consumption** (`usage_metadata`, never fabricating estimates) and enforces configurable **70% / 85% / 95% / 100%** token budget protection.

<p align="center">
  <img src="docs/images/query-workspace.png" alt="ExcelRAG Financial Query Workspace" width="90%" />
</p>

---

## Key Problems Solved

| Challenge | ExcelRAG Solution |
|---|---|
| **LLM arithmetic hallucinations & huge prompts** | Spreadsheets are never sent in bulk to Gemini. Calculations (`SUM`, `AVG`, `MIN`, `MAX`, `COUNT`, extrema, missing-day checks) run deterministically in SQL & Python `Decimal`. |
| **Date-blind vector search** (`"first week January profit"` returning Dec/Jun files) | Clock-injected deterministic temporal parser (`query_understanding/temporal.py`) + low-temp Gemini JSON fallback pushes `WHERE is_active = TRUE AND record_date BETWEEN ...` directly into SQL before vector/BM25 scoring, bypassing top-K caps up to `max_files_cap`. |
| **Reranker noise & uncalibrated filtering** | Skips LLM reranking when an exact date range already matched (`exact_date_range_matched`); uses structured `0–1` Gemini relevance scoring with `score_threshold = 0.3` and original-order fallback on errors. |
| **Missing-day silent errors** | Explicitly reports included dates and flags gaps (e.g., `"no file for Jan 3 (2026-01-03)"` and `"Incomplete date range"`). |
| **Uncontrolled Gemini free-tier usage** | Captures granular `llm_usage_events` per operation (`query_understanding`, `embedding_generation`, `reranking`, `answer_generation`), stores `NULL` (`usage_available=false`) when omitted, and degrades gracefully across **70% / 85% / 95% / 100%** budget thresholds without blocking deterministic SQL. |
| **Google Drive OAuth scope mismatch & local fragility** | Centralized OAuth scope config (`backend/app/config/google_oauth.py`), strict scope-change validation, thread-locked token refresh with `.bak` backups, 7 UI connection states, Changes API delta sync, and checksum-verified local-to-Drive migration. |

---

## Architecture

### Ingestion & Indexing Flow

```text
Google Drive (.xlsx / .xlsm / .xls)  [or Local Directory]
  └─> Drive Changes API / Paginated Listing + Checksum & Revision Check
        └─> 3-Layer Excel Validation (Extension + MIME + OpenPyXL / xlrd)
              ├─> PostgreSQL: drive_files & file_ingestion_logs (Audit Registry)
              ├─> PostgreSQL: daily_profits (Normalized Records, Unique Date Index)
              └─> PostgreSQL: document_chunks (Multi-Sheet Chunks + Embeddings)
                    └─> Bump data_version (Automatic Query Cache Invalidation)
```

### Intelligent Query Router (`backend/app/query_understanding/router.py`)

```text
User Question (+ injected today: date, DB active year coverage)
  └─> 1. Query Cache Check (keyed by query, range, metric, op, data_version, config)
        └─> 2. Temporal & Intent Parser (deterministic rules -> Gemini JSON fallback)
              ├─> Deterministic SQL (SUM, AVG, MIN, MAX, earliest/latest, missing days)
              │     └─> Exact Decimal Result + Optional Gemini Phrasing (budget-aware)
              ├─> RAG + Gemini (explanations, summaries, multi-sheet semantic Q&A)
              │     └─> SQL Date Pre-Filter -> Hybrid RRF -> Calibrated Rerank -> Answer
              └─> Clarification (only when intent/dates genuinely cannot be resolved)
```

---

## Screenshots

| Google Drive & Ingestion | Token Analytics & Budget Guard | Test Query Debug View |
|---|---|---|
| ![Drive & Ingestion](docs/images/drive-ingestion.png) | ![Token Analytics](docs/images/token-analytics.png) | ![Test Query Debug](docs/images/test-query-debug.png) |

---

## Tech Stack

- **Backend**: Python 3.11, FastAPI, SQLAlchemy 2.0, Pydantic v2, `psycopg` 3, Pandas, OpenPyXL, `xlrd`, `google-genai`, `google-api-python-client`, `google-auth-oauthlib`
- **Frontend**: React 18, Vite 7, Tailwind CSS, `lucide-react`, Nginx reverse proxy
- **Database**: PostgreSQL 17 (10 tables + idempotent SQL migrations & backfill scripts)
- **Containerization**: Docker Compose (`excelrag-postgres`, `excelrag-backend`, `excelrag-frontend`)

---

## Project Structure

```text
ExcelRag/
├── .env.example
├── docker-compose.yml
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── migrations/                          # SQL migrations (001..004) & metadata backfill script
│   ├── app/
│   │   ├── main.py                          # FastAPI entrypoint & lifespan initialization
│   │   ├── config/                          # Typed Settings & centralized Google OAuth config
│   │   ├── database/                        # SQLAlchemy ORM models, session, init_db, repository
│   │   ├── ingestion/                       # Drive OAuth, Drive v3 client, Excel parser, sync & migration
│   │   ├── query_understanding/             # Temporal parser & 4-way intelligent query router
│   │   ├── retrieval/                       # Parameterized SQL date-range retriever
│   │   ├── rag/                             # Chunker, embeddings, vector store, retriever, reranker, cache
│   │   ├── calculation/                     # Deterministic Decimal calculator & optional LLM phrasing
│   │   ├── llm/                             # Gemini Interactions adapter, circuit breaker & budget guard
│   │   ├── analytics/                       # Query telemetry & zero-fabrication LLM usage tracking
│   │   ├── pipeline/                        # Versioned PipelineConfig schema & hot-reload service
│   │   └── api/                             # 41 FastAPI REST endpoints
│   └── tests/                               # 80 automated unit & integration tests (pytest)
├── docs/
│   └── images/                              # UI screenshots for documentation
└── frontend/
    ├── Dockerfile
    ├── nginx.conf
    └── src/
        ├── services/api.js                  # Typed backend API client
        └── components/                      # QueryWorkspace, DriveSyncPanel, RecordsExplorer,
            └── PipelineSettings/            # TokenAnalyticsView, TemporalFiltering, TokenBudget, Debug
```

---

## Quick Start

### Option A: Docker Compose (Recommended)

1. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY` in `.env` (kept strictly on the backend; never exposed to React).

2. **Start the full stack**:
   ```bash
   docker compose up -d --build
   ```

3. **Access the services**:
   - **Frontend Dashboard**: `http://localhost:5173`
   - **Backend API & Swagger Docs**: `http://localhost:8000` / `http://localhost:8000/docs`
   - **PostgreSQL 17**: `localhost:5433`

### Option B: Local Host Development

1. Start PostgreSQL via Docker:
   ```bash
   docker compose up -d postgres
   ```
2. Backend setup:
   ```bash
   cd backend
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
3. Frontend setup:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

---

## Google Drive OAuth 2.0 Setup

ExcelRAG uses `GOOGLE_AUTH_MODE=oauth` with centralized scope `https://www.googleapis.com/auth/drive` (required for both reading arbitrary user-selected Drive folders and uploading/verifying local Excel files).

1. In [Google Cloud Console](https://console.cloud.google.com/), enable **Google Drive API**.
2. Configure **OAuth consent screen** (add your Google account under **Test users** while in Testing mode and include `https://www.googleapis.com/auth/drive`).
3. Create an **OAuth 2.0 Client ID** (**Web application**):
   - Authorized JavaScript origins: `http://localhost:5173`
   - Authorized redirect URI: `http://localhost:8000/api/drive/oauth/callback`
4. Save the downloaded JSON as `backend/credentials/oauth-client.json` (gitignored).
5. Open `http://localhost:5173` → **Drive & Ingestion** → **Connect Google Drive**, enter or create a Drive folder, and run **Migrate Local Excel to Drive** or **Sync Now**.

> **Security**: `.env`, `backend/credentials/`, OAuth client secrets, and `*oauth_token*` files are strictly excluded via `.gitignore` and never exposed to the React frontend.

---

## Database Schema & API Summary

### PostgreSQL Tables
`daily_profits` · `drive_files` · `file_ingestion_logs` · `sync_runs` · `document_chunks` · `chunk_index_state` · `pipeline_configs` · `pipeline_traces` · `query_analytics` · `llm_usage_events` · `app_settings`

### Core API Endpoints
- **Health**: `GET /api/health`
- **Drive & OAuth**: `GET /api/drive/oauth/login`, `GET /api/drive/oauth/callback`, `POST /api/drive/oauth/disconnect`, `GET /api/drive/status`, `PUT /api/drive/config`, `POST /api/drive/folder/create`, `POST /api/drive/migrate-local`, `POST /api/drive/cleanup-local`, `GET /api/drive/files`, `POST /api/drive/sync`, `POST /api/drive/retry-failed`
- **Ingestion & Records**: `POST /api/ingestion/generate-sample`, `POST /api/ingestion/sync-local`, `GET /api/ingestion/status`, `GET /api/ingestion/logs`, `GET /api/records`
- **Query & Analytics**: `POST /api/query`, `GET /api/analytics`, `GET /api/llm/usage`
- **Pipeline Settings & Debug**: `GET/PUT /api/pipeline/config`, `POST /api/pipeline/test-retrieval`, `POST /api/pipeline/test-reranking`, `POST /api/pipeline/test-query`, `POST /api/pipeline/reindex`, `GET /api/pipeline/metrics`, `GET /api/pipeline/traces`

---

## Testing & Verification

Run the full backend test suite (with PostgreSQL running):

```bash
backend\.venv\Scripts\python.exe -m pytest backend\tests -v
```

- **80 passed** across 21 test modules covering temporal parsing, SQL date-range filtering, deterministic aggregations, missing-day reporting, calibrated reranking, OAuth scope-change validation & token lifecycle, Drive Changes API incremental sync, checksum-verified migration, `.xlsm` support, LLM usage tracking, and 70/85/95/100% budget protection.

Build the frontend production bundle:

```bash
npm --prefix frontend run build
```
